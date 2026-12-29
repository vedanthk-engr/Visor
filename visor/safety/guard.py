"""SafetyGuard: stop devices + exclusion zone + force supervisor + speed profile around one RealSafety.

Attach to a :class:`visor.hw.backend.HardwareBackend` (``backend.guard = SafetyGuard(...)``): the backend calls
:meth:`tick` after every control step and :meth:`frame` for every overhead picture. Every action goes through the
RealSafety object, which stays the only path to the motors:

=======================  ===================================  ======================
cause                    action                               taxonomy
=======================  ===================================  ======================
stop device pressed      controlled stop, torque off          operator_estop
stop heartbeat lost      controlled stop, torque off          auto_hard_stop
force residual > limit   hold pose                            safety_hold
3 force holds in 30 s    torque off                           auto_hard_stop
hand in the zone         hold pose; resume after 1 s clear    safety_hold
                         + operator confirmation
=======================  ===================================  ======================
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np

from visor.safety import profiles
from visor.safety.force import ForceBaseline, ForceSupervisor
from visor.safety.stop import StopConfig, bridge_for
from visor.safety.zone import ZoneConfig, ZoneMonitor


class SafetyGuard:
    def __init__(self, safety, profile: str = "demo", stop_cfg: StopConfig | None = None, force: ForceBaseline | str | Path | None = None,
                 zone_cam: dict | None = None, base_pose=(0.0, 0.22, 0.0), ik=None, zone_cfg: ZoneConfig | None = None, on_event=None):
        self.safety = safety
        self.on_event = on_event
        self.events: list[dict] = []
        self.profile = profiles.apply(safety, profile)
        self.stop = bridge_for(safety, stop_cfg, log=lambda e: self._log(e.kind, source=e.source, detail=e.detail))
        if isinstance(force, (str, Path)):
            force = ForceBaseline.load(force) if Path(force).exists() else None
        self.force = ForceSupervisor(force) if force is not None else None
        self.zone = ZoneMonitor(zone_cam, base_pose, ik or safety.ik, zone_cfg) if zone_cam is not None else None
        self.relocate = None                 # real arm: measures a moved camera again, () -> "" or why not (run_real.py)
        self._confirm = False                # a confirmation asked for from another thread (app, terminal)
        self.holding: set[str] = set()       # causes of the current hold: "force", "zone"
        self._zone_lock = threading.RLock()  # real arm: the look and the moving arm both bring pictures
        self._seq = None                     # number of the picture checked last
        self.frame_t = 0.0                   # perf_counter of the last check
        self.counts = dict(operator_estop=0, auto_hard_stop=0, safety_hold=0)

    # ------------------------------------------------------------------ bookkeeping
    def _log(self, kind: str, count: bool = True, **kw) -> None:
        """Record a guard event; ``count=False`` for information (confirmations, re-learning) that is not a stop/hold."""
        e = dict(kind=kind, t=float(self.safety.clock()), **kw)
        self.events.append(e)
        if count:
            tax = "operator_estop" if kind == "operator_estop" else "auto_hard_stop" if kind == "auto_hard_stop" else "safety_hold"
            self.counts[tax] += 1
        if self.on_event:
            self.on_event(e)

    def status(self) -> dict:
        z = self.zone
        return dict(can_resume=bool(z and "zone" in self.holding and z.can_resume(self.safety.clock())),
                    zone_picture=dict(scale=z.cfg.scale, w=int(z.est.cam["w"]), h=int(z.est.cam["h"]), clear_s=z.cfg.clear_s) if z else None,
                    profile=self.profile.to_dict(), stop=dict(self.stop.status, latched=self.stop.latched),
                    zone=(self.zone.last if self.zone else None) or ({"state": "clear"} if self.zone else None),
                    force=(dict(state=self.force.state, residual=np.round(self.force.last_residual, 3).tolist()) if self.force else None),
                    holding=sorted(self.holding), counts=dict(self.counts), events=list(self.events[-20:]), safety_state=self.safety.state)

    # ------------------------------------------------------------------ per control step
    def tick(self, st) -> list[str]:
        if self.force is None or self.safety.state in ("estop", "stopped"):
            return []
        r = self.force.update(float(st.t), st.q, st.qd, st.load)
        if r == "force_hold":
            ev = self.force.events[-1]
            self._log("force_hold", joint=ev["joint"], residual=ev["residual"], threshold=ev["threshold"])
            self.holding.add("force")
            self.safety.enter_hold(st)
            return ["force_hold"]
        if r == "auto_hard_stop":
            self._log("auto_hard_stop", source="force", detail=self.force.events[-1]["detail"])
            self.safety.stop(torque_off=True, reason="hard_stop:force")
            return ["auto_hard_stop"]
        if r == "force_clear" and "force" in self.holding:
            self.force.release()
            self.holding.discard("force")
            self._maybe_release()
            return ["force_clear"]
        return []

    # ------------------------------------------------------------------ per overhead frame
    def frame(self, t: float, rgb: np.ndarray, q, seq: int | None = None, moving: bool = False) -> dict | None:
        """``seq``: number of the camera picture. The zone counts consecutive pictures, so the same one never counts twice.
        ``moving``: called from inside a control step; the operator's confirmation then waits for the next look."""
        if self.zone is None or not self._zone_lock.acquire(blocking=not moving):
            return None                          # (moving: the look checks a picture at this very moment)
        try:
            self.frame_t = time.perf_counter()
            if seq is not None and seq == self._seq:
                r = self.zone.last
            else:
                self._seq = seq
                r = self._frame(t, rgb, q)
            if self._confirm and not moving:
                self._confirm = False
                self.confirm_zone(t)
            return r
        finally:
            self._zone_lock.release()

    def _frame(self, t: float, rgb: np.ndarray, q) -> dict:
        r = self.zone.update(t, rgb, q)
        if r["intrusion"] and "zone" not in self.holding and self.safety.state not in ("estop", "stopped"):
            self._log("intrusion", area=r["area"], blobs=len(r["blobs"]), **({"camera_moved": True} if r.get("camera_moved") else {}))
            self.holding.add("zone")
            self.safety.enter_hold()
        return r

    def request_confirm(self) -> bool:
        """The operator says the zone is clear, from another thread (app button, terminal key). The control loop acts on
        it at its next picture, because only that thread may talk to the servos. False: not possible yet."""
        ok = self.zone is not None and "zone" in self.holding and self.zone.can_resume(self.safety.clock())
        # real arm: a moved camera never looks clear again by itself; confirm_zone measures it again
        self._confirm = ok or (self.relocate is not None and self.zone is not None and "zone" in self.holding)
        return self._confirm

    def confirm_zone(self, t: float | None = None) -> bool:
        """Operator confirms the zone is clear (key C / the app's Resume button)."""
        if self.zone is None or "zone" not in self.holding:
            return False
        t = self.safety.clock() if t is None else t
        if self.relocate is not None and not self.zone.can_resume(t):
            why = self.relocate() if self.zone.still(t) else "something still moves in the picture"
            if why:
                self._log("still_holding", count=False, detail=why)
                return False
            self.zone.state, self.zone.free_since = "waiting_confirm", t - self.zone.cfg.clear_s
        if self.zone.confirm(t):
            self.holding.discard("zone")
            self._log("zone_clear_confirmed", count=False)
            self._maybe_release()
            return True
        return False

    def set_base(self, base_pose=None) -> None:
        """The calibrated arm base (None: not calibrated yet) for the expected-arm mask of the exclusion zone."""
        if self.zone is not None:
            self.zone.set_base(base_pose)

    def new_scene(self, rgb, q=None) -> None:
        """A new scene was placed and the operator confirmed the workspace is clear: the exclusion zone re-learns its
        background from this picture (otherwise the new layout itself looks like an intrusion), and a zone hold left
        from the placement (hands in the workspace) is cleared."""
        if self.zone is None:
            return
        self.zone.reset(rgb, q)
        if "zone" in self.holding:                 # hands in the workspace while placing: expected, cleared here
            self.holding.discard("zone")
            self._maybe_release()
        self._log("zone_relearned", count=False)

    def _maybe_release(self) -> None:
        if not self.holding and self.safety.state == "hold":
            self.safety.release_hold()

    def close(self) -> None:
        self.stop.close()


def attach(backend, profile: str = "demo", stop_cfg: StopConfig | None = None, force=None, zone: bool = True,
           zone_cfg: ZoneConfig | None = None, base_pose=None, on_event=None) -> SafetyGuard:
    """Create a guard for ``backend`` (HardwareBackend with RealSafety) and hook it in."""
    cam = backend.camera_params() if zone else None
    base_pose = base_pose or getattr(backend, "fixed_base", None)      # real arm: measured base, known from the first move on
    g = SafetyGuard(backend.safety, profile, stop_cfg, force, cam, base_pose or (0.0, 0.22, 0.0), backend.ik, zone_cfg, on_event)
    backend.guard = g
    return g


def default_force_path(source: str) -> Path:
    from visor.paths import ROOT
    return ROOT / "calib" / ("mock" if source == "mock" else "") / "force_baseline.json"


def now() -> float:
    return time.monotonic()


def from_config(backend, cfg: dict, calib_dir, profile: str | None = None, on_event=None, start_devices: bool = True) -> SafetyGuard:
    """The guard as configured in ``config.yaml -> safety`` (profile, stop devices, zone, force baseline file)."""
    S = cfg.get("safety") or {}
    sc = S.get("stop") or {}
    stop_cfg = StopConfig(hid_keys=list(sc.get("hid_keys", ["f9", "pause", "scroll_lock"])), serial_port=sc.get("serial_port"),
                          serial_baud=int(sc.get("serial_baud", 115200)), heartbeat_s=float(sc.get("heartbeat_s", 0.3)))
    fcfg = S.get("force") or {}
    fpath = Path(calib_dir) / fcfg.get("baseline", "force_baseline.json")
    use_force = bool(fcfg.get("enabled", True)) and fpath.exists()     # v5: disabled by default (see DECISIONS.md)
    g = attach(backend, profile or S.get("profile", "demo"), stop_cfg, fpath if use_force else None,
               zone=bool((S.get("zone") or {}).get("enabled", True)), on_event=on_event)
    if start_devices:
        g.stop.start_hid()
        g.stop.start_serial()
    return g


def start_terminal_keys(guard: SafetyGuard) -> None:
    """Space / Esc in the terminal stop the arm; C confirms a clear zone (Windows console; elsewhere use the app)."""
    import sys
    import threading
    if sys.platform != "win32":
        return

    def loop():
        import msvcrt
        while True:
            if msvcrt.kbhit():
                ch = msvcrt.getwch()
                if ch in (" ", "\x1b"):
                    guard.stop.key("space" if ch == " " else "esc")
                elif ch.lower() == "c":
                    guard.request_confirm()
            time.sleep(0.01)
    threading.Thread(target=loop, daemon=True, name="stop-terminal").start()
