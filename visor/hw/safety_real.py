"""Real-arm safety layer. EVERY command to a physical (or mock) SO-101 goes through :class:`RealSafety`.

Rules (v1 rules plus hardware rules):
  * joint position limits from the calibration file / twin range, minus a 3 deg margin;
  * joint velocity cap (default 1.5 rad/s, x0.3 in slow mode) and acceleration cap;
  * conservative servo torque-limit registers written at connect time;
  * load / current limit: exceeded for > 150 ms -> controlled HOLD;
  * temperature limit (60 C) -> stop and torque OFF;
  * geofence (forward kinematics of the commanded pose): fingertips >= table + 5 mm (except inside a bin), workspace
    box, keep-out cylinder around the camera mast;
  * watchdog: no valid command for 300 ms -> HOLD; planner exception -> HOLD (``planner_fault``);
  * predicted-collision veto: a chunk whose predicted P(collision) > 0.3 is refused (``veto_chunk``) -> replan;
  * software e-stop (space bar / app button / SIGINT) -> controlled stop, then torque OFF; counted in metrics.
Every refusal produces a :class:`SafetyEvent` (telemetry schema) and a log line.
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from visor.robot_spec import SPEC

log = logging.getLogger("visor.safety")
PLANNED_SPEED = 1.4                               # rad/s, fastest joint of the planner's moves


@dataclass
class SafetyEvent:
    kind: str                 # clamp_limit | clamp_speed | clamp_accel | geofence | load_hold | temperature_stop |
                              # watchdog_hold | planner_fault | collision_veto | estop | torque_off | released
    t: float
    severity: str = "info"    # info | warn | stop
    joint: int = -1
    value: float = 0.0
    limit: float = 0.0
    detail: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SafetyConfig:
    limits_rad: np.ndarray | None = None          # (6,2); default: twin range minus margin
    margin_deg: float = 3.0
    max_speed: float = 1.5                        # rad/s (arm joints)
    max_accel: float = 12.0                       # rad/s^2 (agent-side filter uses 10: this only catches anomalies)
    gripper_speed: float = 4.0                    # rad/s
    slow_factor: float = 0.3
    torque_limit_frac: tuple = (0.6, 0.7, 0.7, 0.6, 0.5, 0.5)   # Torque_Limit registers (fraction of stall)
    load_limit: float = 0.85                      # |present load| fraction
    load_time_s: float = 0.150
    temp_limit_c: float = 60.0
    watchdog_s: float = 0.300
    collision_veto_p: float = 0.3
    min_tip_z: float = 0.005
    bin_half: float = 0.044
    workspace: dict = field(default_factory=lambda: dict(xmin=-0.30, xmax=0.30, ymin=-0.42, ymax=0.12, zmax=0.55))
    mast_xy_base: tuple = (-0.33, 0.11)           # camera mast, robot base frame (world (-0.33, 0.33) - base (0, 0.22))
    mast_radius: float = 0.06


class RealSafety:
    """Wraps a RobotInterface. ``command()`` is the only path to the motors; ``monitor()`` checks every state sample."""

    def __init__(self, robot, ik, cfg: SafetyConfig | None = None, slow: bool = False, clock=None, **overrides):
        self.robot = robot
        self.ik = ik
        self.cfg = cfg or SafetyConfig()
        for k, v in overrides.items():
            setattr(self.cfg, k, v)
        if self.cfg.limits_rad is None:
            from visor.hw.joint_map import JointMap
            jm = JointMap.load()
            jm.margin_rad = math.radians(self.cfg.margin_deg)
            self.cfg.limits_rad = jm.limits_rad
        self.slow = slow
        self.clock = clock or (lambda: float(robot.read_state().t) if robot.source == "mock" else time.time())
        self.events: list[SafetyEvent] = []
        self.counts: dict[str, int] = {}
        self.on_event = None          # callback(SafetyEvent) -> telemetry
        self.info_period_s = 1.0      # info-level events (clamps) are counted always but published <= 1/s per (kind, joint)
        self._last_pub: dict = {}
        self.bins_xy: np.ndarray | None = None
        self.camera_guard = None      # visor.hw.camera_guard.CameraClearance: real arm whose wrist camera hangs down
        self.reset(None)

    # ------------------------------------------------------------------ state
    def reset(self, q_cmd: np.ndarray | None) -> None:
        self.state = "ok"             # ok | hold | estop | stopped
        self.last_cmd = None if q_cmd is None else np.asarray(q_cmd, float).copy()
        self.last_vel = np.zeros(6)
        self.last_cmd_t = self.clock()
        self.load_since: dict[int, float] = {}
        self.hold_target: np.ndarray | None = None

    def connect(self) -> None:
        """Write conservative torque-limit registers and turn torque on (call after the operator's confirmation)."""
        self.robot.set_torque_limits(np.asarray(self.cfg.torque_limit_frac))
        self.robot.torque_on()
        st = self.robot.read_state()
        self.reset(st.q)

    def set_bins(self, bins_xy) -> None:
        self.bins_xy = None if bins_xy is None else np.asarray(bins_xy, float)

    @property
    def speed_scale(self) -> float:
        """How much slower than planned the arm has to move: slow mode AND a speed profile below the planner's own speed.
        The planner stretches its moves by this; otherwise it runs ahead of the arm (a cube was released 8 cm short)."""
        return self._slow * min(1.0, self.cfg.max_speed / PLANNED_SPEED)

    @property
    def _slow(self) -> float:
        return self.cfg.slow_factor if self.slow else 1.0

    def _event(self, kind, severity="info", **kw) -> SafetyEvent:
        e = SafetyEvent(kind=kind, t=self.clock(), severity=severity, **kw)
        self.counts[kind] = self.counts.get(kind, 0) + 1
        if severity == "info":
            key = (kind, e.joint)
            if e.t - self._last_pub.get(key, -1e9) < self.info_period_s:
                return e
            self._last_pub[key] = e.t
        self.events.append(e)
        msg = f"[safety] {kind} {severity} joint={e.joint} value={e.value:.4g} limit={e.limit:.4g} {e.detail}"
        (log.warning if severity != "info" else log.info)(msg)
        if self.on_event:
            self.on_event(e)
        return e

    # ------------------------------------------------------------------ geometry
    def geofence(self, q: np.ndarray) -> str | None:
        """Violation name for a commanded pose (robot base frame), or None."""
        c = self.cfg
        p, R = self.ik.fk(np.asarray(q)[:5])
        tip = p - R[:, 1] * SPEC.tip_below_site
        inside_bin = self.bins_xy is not None and bool(np.any(np.all(np.abs(self.bins_xy - tip[None, :2]) < c.bin_half, axis=1)))
        floor = c.min_tip_z if not inside_bin else -0.002
        if tip[2] < floor - 1e-4:
            return "tip_below_table"
        ws = c.workspace
        if not (ws["xmin"] <= p[0] <= ws["xmax"] and ws["ymin"] <= p[1] <= ws["ymax"] and p[2] <= ws["zmax"]):
            if not (np.hypot(p[0], p[1]) < 0.12 and p[2] > 0.15):   # folded above the base (park) is allowed
                return "outside_workspace"
        if np.hypot(p[0] - c.mast_xy_base[0], p[1] - c.mast_xy_base[1]) < c.mast_radius:
            return "camera_mast_keepout"
        return None

    # ------------------------------------------------------------------ commands
    def command(self, q_target: np.ndarray, state=None) -> tuple[np.ndarray, list[str]]:
        """Filter one control-period target and send it. Returns (target actually sent, event kinds)."""
        evs: list[str] = []
        now = self.clock()
        st = state if state is not None else self.robot.read_state()
        if self.state in ("estop", "stopped"):
            return self._send_hold(st, evs, send=False)
        if self.state == "hold":
            return self._send_hold(st, evs)
        if self.last_cmd is None:
            self.last_cmd = st.q.copy()
        dt = max(1e-3, now - self.last_cmd_t) if now > self.last_cmd_t else 0.05
        dt = min(dt, 0.1)
        q = np.asarray(q_target, float).copy()
        if not np.all(np.isfinite(q)):
            self.planner_fault("non-finite target")
            return self._send_hold(st, evs + ["planner_fault"])
        lim = self.cfg.limits_rad
        qc = np.clip(q, lim[:, 0], lim[:, 1])
        if np.any(np.abs(qc - q) > 1e-6):
            j = int(np.argmax(np.abs(qc - q)))
            self._event("clamp_limit", joint=j, value=float(q[j]), limit=float(qc[j]))
            evs.append("clamp_limit")
        q = qc
        vmax = np.r_[np.full(5, self.cfg.max_speed), self.cfg.gripper_speed] * self._slow
        dq = q - self.last_cmd
        step = vmax * dt
        if np.any(np.abs(dq) > step + 1e-9):
            j = int(np.argmax(np.abs(dq) / step))
            self._event("clamp_speed", joint=j, value=float(abs(dq[j]) / dt), limit=float(vmax[j]))
            evs.append("clamp_speed")
            dq = np.clip(dq, -step, step)
        # acceleration cap on the arm joints
        v_new = dq / dt
        amax = self.cfg.max_accel * self._slow
        dv = v_new[:5] - self.last_vel[:5]
        if np.any(np.abs(dv) > amax * dt + 1e-9):
            v_new[:5] = self.last_vel[:5] + np.clip(dv, -amax * dt, amax * dt)
            dq[:5] = v_new[:5] * dt
            evs.append("clamp_accel")
            self.counts["clamp_accel"] = self.counts.get("clamp_accel", 0) + 1
        q = self.last_cmd + dq
        v = self.geofence(q)
        if v is None and self.camera_guard is not None and self.camera_guard.refuses(self.last_cmd, q):
            v = "wrist camera too close to the arm"
        if v is not None:
            self._event("geofence", severity="warn", detail=v)
            evs.append(f"geofence:{v}")
            return self._send_hold(st, evs, refuse_only=True)
        sent = self.robot.send_joint_targets(q)
        self.last_vel = dq / dt
        self.last_cmd = np.asarray(sent, float).copy()
        self.last_cmd_t = now
        return self.last_cmd.copy(), evs

    def _send_hold(self, st, evs, send: bool = True, refuse_only: bool = False):
        """Keep the last safe command (refusal) or hold the measured pose (hold state)."""
        if refuse_only and self.last_cmd is not None:
            tgt = self.last_cmd.copy()
        else:
            if self.hold_target is None:
                self.hold_target = st.q.copy()
            tgt = self.hold_target
        if send:
            self.robot.send_joint_targets(tgt)
        self.last_vel = np.zeros(6)
        self.last_cmd = tgt.copy()
        self.last_cmd_t = self.clock()
        return tgt.copy(), evs

    # ------------------------------------------------------------------ monitoring
    def monitor(self, st) -> list[str]:
        """Check a state sample: load/current, temperature, watchdog. Returns event kinds."""
        evs: list[str] = []
        now = self.clock()
        if self.state in ("estop", "stopped"):
            return evs
        hot = np.flatnonzero(st.temperature >= self.cfg.temp_limit_c)
        if len(hot):
            j = int(hot[0])
            self._event("temperature_stop", severity="stop", joint=j, value=float(st.temperature[j]),
                        limit=self.cfg.temp_limit_c)
            self.stop(torque_off=True, reason="temperature")
            return ["temperature_stop"]
        over = np.abs(st.load) > self.cfg.load_limit
        for j in range(6):
            if over[j]:
                t0 = self.load_since.setdefault(j, now)
                if now - t0 >= self.cfg.load_time_s - 1e-9 and self.state == "ok":
                    self._event("load_hold", severity="warn", joint=j, value=float(st.load[j]), limit=self.cfg.load_limit,
                                detail=f"over limit for {1000 * (now - t0):.0f} ms")
                    self.enter_hold(st)
                    evs.append("load_hold")
            else:
                self.load_since.pop(j, None)
        if self.state == "ok" and now - self.last_cmd_t > self.cfg.watchdog_s:
            self._event("watchdog_hold", severity="warn", value=now - self.last_cmd_t, limit=self.cfg.watchdog_s)
            self.enter_hold(st)
            evs.append("watchdog_hold")
        return evs

    def check_watchdog(self) -> list[str]:
        """Call periodically from a supervisor thread (real hardware) when no command may be arriving."""
        return self.monitor(self.robot.read_state())

    def enter_hold(self, st=None) -> None:
        st = st or self.robot.read_state()
        self.state = "hold"
        self.hold_target = st.q.copy()
        self.robot.send_joint_targets(self.hold_target)

    def release_hold(self) -> None:
        """Resume after a hold (planner replans from the measured pose)."""
        if self.state == "hold":
            self.state = "ok"
            self.hold_target = None
            self.last_cmd = self.robot.read_state().q.copy()
            self.last_vel = np.zeros(6)
            self.last_cmd_t = self.clock()
            self._event("released")

    def planner_fault(self, detail: str = "") -> None:
        self._event("planner_fault", severity="warn", detail=detail)
        self.enter_hold()

    def veto_chunk(self, p_collision: float) -> bool:
        """Predicted-collision veto for a chosen chunk. True = refused (the planner must replan)."""
        if p_collision > self.cfg.collision_veto_p:
            self._event("collision_veto", severity="warn", value=float(p_collision), limit=self.cfg.collision_veto_p)
            return True
        return False

    def estop(self, source: str = "software") -> None:
        """Software e-stop: controlled stop (hold the measured pose), then torque off."""
        self._event("estop", severity="stop", detail=source)
        self.stop(torque_off=True, reason=f"estop:{source}")

    def stop(self, torque_off: bool, reason: str) -> None:
        st = self.robot.read_state()
        self.hold_target = st.q.copy()
        self.robot.send_joint_targets(self.hold_target)
        self.state = "estop" if reason.startswith("estop") else "stopped"
        if torque_off:
            self.robot.torque_off()
            self._event("torque_off", severity="stop", detail=reason)

    @property
    def n_estops(self) -> int:
        return self.counts.get("estop", 0)
