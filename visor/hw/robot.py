"""Robot hardware interface: the agent talks to every arm (twin, mock, real SO-101) through :class:`RobotInterface`.

Joint values are always SIMULATION RADIANS (5 arm joints + gripper); :mod:`visor.hw.joint_map` converts to LeRobot
units at the boundary of :class:`SO101Robot`. Nothing in this module bypasses the safety layer by itself:
:class:`visor.hw.safety_real.RealSafety` wraps a RobotInterface and is the only thing the agent may command.
"""
from __future__ import annotations

import abc
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from visor.hw.joint_map import LEROBOT_MOTORS, JointMap

STALL_TORQUE_NM = 2.94       # STS3215 12 V (1:345) stall torque, ~30 kg*cm
STALL_CURRENT_A = 2.7
IDLE_CURRENT_A = 0.05


@dataclass
class RobotState:
    """One proprioceptive sample. Arrays have 6 entries (5 arm joints + gripper)."""
    t: float                                  # timestamp (s): wall clock for real hardware, world time for mock/sim
    q: np.ndarray                             # measured joint positions (rad)
    qd: np.ndarray                            # measured joint velocities (rad/s)
    q_cmd: np.ndarray                         # last commanded target (rad)
    load: np.ndarray                          # present load, fraction of stall torque (signed, -1..1)
    current: np.ndarray                       # present current (A)
    temperature: np.ndarray                   # servo temperature (deg C)
    voltage: np.ndarray                       # supply voltage seen by each servo (V)
    torque_enabled: bool = True
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return dict(t=self.t, q=self.q.tolist(), qd=self.qd.tolist(), q_cmd=self.q_cmd.tolist(), load=self.load.tolist(),
                    current=self.current.tolist(), temperature=self.temperature.tolist(),
                    voltage=self.voltage.tolist(), torque_enabled=self.torque_enabled)


class RobotInterface(abc.ABC):
    """Minimal arm API shared by the mock and the real SO-101."""
    source = "abstract"

    @abc.abstractmethod
    def connect(self) -> None: ...

    @abc.abstractmethod
    def read_state(self) -> RobotState: ...

    @abc.abstractmethod
    def send_joint_targets(self, q: np.ndarray, max_speed: float | None = None) -> np.ndarray:
        """Command joint targets (rad). Returns what was actually sent (after any clipping)."""

    @abc.abstractmethod
    def torque_on(self) -> None: ...

    @abc.abstractmethod
    def torque_off(self) -> None: ...

    def hold(self) -> np.ndarray:
        """Hold the current measured position. Returns the hold target."""
        q = self.read_state().q
        return self.send_joint_targets(q)

    @abc.abstractmethod
    def wait_tick(self, dt: float) -> None:
        """Let one control period pass (mock: advance the world; real: sleep to the next tick)."""

    @abc.abstractmethod
    def disconnect(self) -> None: ...

    def set_torque_limits(self, frac: np.ndarray) -> None:
        """Conservative per-servo torque limits (fraction of stall torque). Optional for backends."""


class MockRobot(RobotInterface):
    """Lock-step mock of the SO-101 on a :class:`~visor.hw.mock_world.MockWorld` (latency, noise, backlash, offsets).

    Load and current are synthesized from the world's actuator forces; temperature follows a first-order I^2 model.
    """
    source = "mock"

    def __init__(self, world, ambient_c: float = 28.0, supply_v: float = 12.0):
        self.world = world
        self.connected = False
        self.q_cmd = world.scene.ctrl.copy()
        self.temp = np.full(6, ambient_c)
        self.ambient = ambient_c
        self.supply_v = supply_v
        self.torque_frac = np.ones(6)
        self.log: list[tuple[float, np.ndarray]] = []   # (t, command) for latency/sysID analysis
        self.fault_injection: dict = {}                 # tests: {"temperature": 70.0, "load": 0.9, "joint": 2}

    def connect(self) -> None:
        self.connected = True

    def disconnect(self) -> None:
        self.connected = False

    def torque_on(self) -> None:
        self.world.set_torque(True)

    def torque_off(self) -> None:
        self.world.set_torque(False)

    def set_torque_limits(self, frac: np.ndarray) -> None:
        self.torque_frac = np.clip(np.asarray(frac, float), 0.05, 1.0)
        m = self.world.scene.m
        lim = STALL_TORQUE_NM * self.torque_frac
        m.actuator_forcerange[:6, 0] = -np.minimum(lim, np.abs(m.actuator_forcerange[:6, 0]))
        m.actuator_forcerange[:6, 1] = np.minimum(lim, m.actuator_forcerange[:6, 1])

    def send_joint_targets(self, q: np.ndarray, max_speed: float | None = None) -> np.ndarray:
        q = np.asarray(q, float).copy()
        self.q_cmd = q
        self.world.command(q)
        self.log.append((self.world.time, q.copy()))
        return q

    def wait_tick(self, dt: float) -> None:
        self.world.advance(dt)
        # thermal model: dT/dt = (ambient + k*I^2 - T) / tau; tau 10 min, k 6 C/A^2 (holding ~1.5 A -> +13 C at
        # steady state), so a normal episode warms a servo by a few degrees and only a sustained stall trips 60 C
        # (fault injection covers the over-temperature path in tests)
        cur = self._current()
        self.temp += dt * (self.ambient + 6.0 * cur ** 2 - self.temp) / 600.0

    def _load(self) -> np.ndarray:
        f = self.world.scene.d.actuator_force[:6]
        return np.clip(f / STALL_TORQUE_NM, -1.0, 1.0)

    def _current(self) -> np.ndarray:
        return IDLE_CURRENT_A + np.abs(self._load()) * STALL_CURRENT_A

    def read_state(self) -> RobotState:
        w = self.world
        load, cur, temp = self._load(), self._current(), self.temp.copy()
        fi = self.fault_injection
        if fi:
            j = fi.get("joint", 0)
            if "load" in fi:
                load = load.copy(); load[j] = fi["load"]; cur = cur.copy(); cur[j] = abs(fi["load"]) * STALL_CURRENT_A
            if "temperature" in fi:
                temp[j] = fi["temperature"]
        volt = np.full(6, self.supply_v - 0.08 * cur.sum()) + w.rng.normal(0, 0.02, 6)
        return RobotState(t=w.time, q=w.read_q(), qd=w.read_qd(), q_cmd=self.q_cmd.copy(), load=load, current=cur,
                          temperature=temp, voltage=volt, torque_enabled=w.torque_enabled)


class SO101Robot(RobotInterface):
    """Real SO-101 follower through LeRobot 0.7.1 (``SOFollower``, Feetech STS3215 bus via rustypot).

    A dedicated 20 Hz thread reads position/velocity/load/current/temperature/voltage and writes the latest target, so
    the planner never blocks on the serial bus. Every target that reaches this class has already passed
    :class:`visor.hw.safety_real.RealSafety` (the only object scripts are allowed to command).
    """
    source = "real"

    def __init__(self, port: str, robot_id: str = "visor_so101", joint_map: JointMap | None = None, hz: float = 20.0,
                 calibration_dir: str | None = None):
        self.port = port
        self.robot_id = robot_id
        self.jm = joint_map or JointMap.load()
        self.hz = hz
        self.calibration_dir = calibration_dir
        self.robot = None
        self._lock = threading.Lock()
        self._bus = threading.RLock()         # LeRobot's bus is not thread safe: one conversation on the port at a time
        self._target: np.ndarray | None = None
        self._state: RobotState | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._next_tick = time.perf_counter()
        self.latency_s: float | None = None
        self.errors = 0
        self._temp, self._temp_new = None, None      # last believed temperatures, bad readings in a row

    # ------------------------------------------------------------------ lifecycle
    def connect(self) -> None:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        kw = dict(port=self.port, id=self.robot_id, use_degrees=True, disable_torque_on_disconnect=True)
        if self.calibration_dir:
            from pathlib import Path
            kw["calibration_dir"] = Path(self.calibration_dir)
        self.robot = SO101Follower(SO101FollowerConfig(**kw))
        bus = self.robot.bus
        enable, bus.enable_torque = bus.enable_torque, lambda *a, **k: None    # LeRobot's connect() ends with torque ON
        try:
            self.robot.connect(calibrate=False)   # calibration is done once with LeRobot's own tool (HARDWARE_TODO.md)
        finally:
            bus.enable_torque = enable
        self.torque_off()                     # always start limp; RealSafety turns torque on after confirmation
        self._state = self._read_bus()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="so101-bus", daemon=True)
        self._thread.start()

    def disconnect(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        if self.robot is not None:
            self.robot.disconnect()

    # ------------------------------------------------------------------ bus access
    def _read_bus(self) -> RobotState:
        bus = self.robot.bus
        pos = bus.sync_read("Present_Position")
        q = self.jm.from_lerobot(pos)
        raw = {}
        for reg in ("Present_Velocity", "Present_Load", "Present_Current", "Present_Temperature", "Present_Voltage"):
            try:
                raw[reg] = bus.sync_read(reg, normalize=False)
            except Exception:
                raw[reg] = None if reg == "Present_Temperature" else {m: 0 for m in LEROBOT_MOTORS}
        arr = lambda reg: np.array([float(raw[reg].get(m, 0)) for m in LEROBOT_MOTORS])
        vel_deg = arr("Present_Velocity") * 360.0 / 4096.0        # steps/s -> deg/s
        load = np.clip(arr("Present_Load") / 1000.0, -1, 1)       # 0.1 % units, signed
        cur = arr("Present_Current") * 0.0065                      # 6.5 mA per unit
        temp = self._steady_temperature(None if raw["Present_Temperature"] is None else arr("Present_Temperature"))
        volt = arr("Present_Voltage") / 10.0
        with self._lock:
            q_cmd = self._target.copy() if self._target is not None else q.copy()
        return RobotState(t=time.time(), q=q, qd=self.jm.vel_from_lerobot(np.r_[vel_deg[:5], 0.0]), q_cmd=q_cmd,
                          load=load, current=cur, temperature=temp, voltage=volt)

    def _steady_temperature(self, t: np.ndarray | None) -> np.ndarray:
        """A servo cannot heat up by 8 degrees in 50 ms: such a jump is a bad reading (74 C seen on a motor at 33 C). It counts
        only when three readings in a row agree on it, so real overheating still stops the arm, 0.1 s later. ``None``: read failed."""
        if self._temp is None:
            self._temp, self._temp_new = (np.zeros(6) if t is None else t.copy()), np.zeros(6, int)
        if t is None:
            return self._temp.copy()
        jump = np.abs(t - self._temp) > 8
        self._temp_new = np.where(jump, self._temp_new + 1, 0)
        take = ~jump | (self._temp_new >= 3)
        self._temp = np.where(take, t, self._temp)
        self._temp_new[take] = 0
        return self._temp.copy()

    def _loop(self) -> None:
        period = 1.0 / self.hz
        nxt = time.perf_counter()
        while not self._stop.is_set():
            try:
                with self._bus:
                    st = self._read_bus()
                    with self._lock:
                        self._state = st
                        tgt = None if self._target is None else self._target.copy()
                    if tgt is not None:
                        self.robot.send_action(self.jm.to_lerobot(self.jm.clip(tgt)))
            except Exception:
                self.errors += 1
            nxt += period
            time.sleep(max(0.0, nxt - time.perf_counter()))

    # ------------------------------------------------------------------ RobotInterface
    def read_state(self) -> RobotState:
        with self._lock:
            return self._state

    def send_joint_targets(self, q: np.ndarray, max_speed: float | None = None) -> np.ndarray:
        q = self.jm.clip(q)
        with self._lock:
            self._target = q.copy()
        return q

    def torque_on(self) -> None:
        off = np.degrees(np.abs(self.jm.offset_rad))
        if off.max() > 20:                    # part of the twin's range lies beyond the encoder's end: never drive like this
            raise RuntimeError(f"{LEROBOT_MOTORS[int(off.argmax())]} zero is {off.max():.0f} deg off (calib/joint_map.yaml): "
                               "fine for watching, not for moving. Run lerobot-calibrate again from the middle pose.")
        with self._bus:
            self.goal_to_present()
            self.robot.bus.enable_torque()

    def goal_to_present(self) -> None:
        """Motors run to their stored goal the moment torque comes on. After power-up that goal is 0, not the present
        position: the arm would slam into its end stops. So make every motor's goal its own position and read it back."""
        bus = self.robot.bus
        with self._lock:
            self._target = None
        raw = lambda reg: {m: bus.read(reg, m, normalize=False, num_retry=3) for m in LEROBOT_MOTORS}
        for m, v in raw("Present_Position").items():
            bus.write("Goal_Position", m, int(v), normalize=False, num_retry=3)
        goal, pos = raw("Goal_Position"), raw("Present_Position")
        far = [m for m in LEROBOT_MOTORS if abs(goal[m] - pos[m]) > 60]                                  # 5 deg
        if far:
            raise RuntimeError(f"torque stays off: the goal of {', '.join(far)} is not at the present position (arm still moving?)")

    def torque_off(self) -> None:
        with self._lock:
            self._target = None
        with self._bus:
            self.robot.bus.disable_torque(num_retry=5)

    def set_torque_limits(self, frac: np.ndarray) -> None:
        """Write conservative Torque_Limit registers (0..1000 = 0..100 % of stall torque)."""
        for m, f in zip(LEROBOT_MOTORS, np.clip(np.asarray(frac, float), 0.05, 1.0)):
            with self._bus:
                self.robot.bus.write("Torque_Limit", m, int(round(f * 1000)), normalize=False, num_retry=3)

    def wait_tick(self, dt: float) -> None:
        self._next_tick = max(self._next_tick + dt, time.perf_counter())
        time.sleep(max(0.0, self._next_tick - time.perf_counter()))

    def measure_latency(self, joint: int = 4, step_rad: float = 0.05, timeout_s: float = 1.0) -> float:
        """Command a small wrist-roll step and time the first measurable motion (s). Call only after torque_on()."""
        q0 = self.read_state().q.copy()
        tgt = q0.copy()
        tgt[joint] += step_rad
        t0 = time.perf_counter()
        self.send_joint_targets(tgt)
        while time.perf_counter() - t0 < timeout_s:
            if abs(self.read_state().q[joint] - q0[joint]) > 0.004:
                self.latency_s = time.perf_counter() - t0
                break
            time.sleep(0.002)
        self.send_joint_targets(q0)
        return self.latency_s if self.latency_s is not None else float("nan")
