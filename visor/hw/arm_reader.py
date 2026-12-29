"""Watch the physical SO-101 without being able to move it: joint angles and servo readings straight from the bus.

Used by Mission Control's "Real arm" source. LeRobot is not used here on purpose: its ``connect()`` rewrites servo
settings and leaves torque ON for a moment. This reader knows three bus instructions (ping, read, sync read) and
refuses to send any other, so it can neither move the arm nor change a setting or the torque state.

    VISOR_ARM=demo     rehearse without hardware: an emulated servo bus that waves slowly (shown as such in the app)
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from pathlib import Path

import numpy as np

from visor.hw.joint_map import LEROBOT_MOTORS, JointMap
from visor.hw.robot import RobotState

PING, READ, SYNC_READ = 0x01, 0x02, 0x82
READ_ONLY = (PING, READ, SYNC_READ)
IDS = (1, 2, 3, 4, 5, 6)
CAL_REG, CAL_LEN = 9, 24                # 9 min position, 11 max position, 31 homing offset
STATE_REG, STATE_LEN = 40, 31           # 40 torque switch, 56 position, 58 speed, 60 load, 62 volt, 63 temp, 69 current
STALE_S = 0.5


class ArmError(RuntimeError):
    """The arm cannot be read; the text tells the operator what to do."""


def signed(v: int, bit: int) -> int:
    """Feetech sign-magnitude value with the sign in ``bit``."""
    return -(v & ((1 << bit) - 1)) if v & (1 << bit) else v


def packet(i: int, instr: int, params) -> bytes:
    if instr not in READ_ONLY:
        raise PermissionError(f"instruction {instr:#x} could move or change the arm: this bus is read-only")
    body = [i, len(params) + 2, instr, *params]
    return bytes([0xFF, 0xFF, *body, ~sum(body) & 0xFF])


def parse(buf: bytes, n: int) -> dict[int, bytes]:
    """Every valid status packet with ``n`` data bytes in ``buf``: {servo id: data}."""
    out, k = {}, 0
    while k + 6 + n <= len(buf):
        p = buf[k:k + 6 + n]
        if p[0] == p[1] == 0xFF and p[3] == n + 2 and (~sum(p[2:-1]) & 0xFF) == p[-1]:
            out[p[2]] = p[5:-1]
            k += 6 + n
        else:
            k += 1
    return out


def find_port(configured: str | None = None) -> str:
    """The servo board's port: the one chosen in Mission Control, else the only CH34x USB board, else the configured port, else the only
    USB serial port."""
    if os.environ.get("VISOR_ARM") == "demo":
        return "demo"
    from visor.hw.devices import choice
    from serial.tools import list_ports
    ports = [p for p in list_ports.comports() if p.vid is not None]            # USB only: skips Bluetooth COM ports
    boards = [p.device for p in ports if p.vid == 0x1A86]
    names = [p.device for p in ports]
    if want := choice().get("port"):
        if want in names:
            return want
        raise ArmError(f"The arm's port chosen in Mission Control ({want}) is not plugged in (found: {', '.join(names) or 'none'}). "
                       "Plug it in, or change the choice on the Hardware page.")
    if len(boards) == 1:
        return boards[0]
    if configured in names:
        return configured
    if len(names) == 1:
        return names[0]
    if not names:
        raise ArmError("No arm found: plug in the USB cable of the servo board and switch on its power supply.")
    raise ArmError(f"Several USB serial ports ({', '.join(names)}): choose the arm's on the Hardware page of Mission Control.")


def camera_opposite() -> bool:
    """config.yaml hw.wrist_camera_side: is this arm's wrist camera on the other face of the gripper than in the model?"""
    from visor.paths import load_config
    return (load_config(Path(__file__).resolve().parents[2] / "config.yaml").get("hw") or {}).get("wrist_camera_side") == "opposite"


def load_calibration(robot_id: str) -> dict:
    """LeRobot's calibration of this arm: {motor: {id, homing_offset, range_min, range_max, drive_mode}}."""
    home = Path(os.environ.get("HF_LEROBOT_HOME") or Path(os.environ.get("HF_HOME") or Path.home() / ".cache/huggingface") / "lerobot")
    base = Path(os.environ.get("HF_LEROBOT_CALIBRATION") or home / "calibration") / "robots"
    for d in ("so_follower", "so101_follower"):
        p = base / d / f"{robot_id}.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    raise ArmError(f"No LeRobot calibration for '{robot_id}': run lerobot-calibrate --robot.type=so101_follower --robot.id={robot_id}.")


def to_values(ticks, cal: dict) -> dict[str, float]:
    """Raw positions -> LeRobot units (arm joints in degrees from mid-range, gripper 0..100), as LeRobot does it."""
    out = {}
    for m, v in zip(LEROBOT_MOTORS, ticks):
        lo, hi = cal[m]["range_min"], cal[m]["range_max"]
        out[m] = (v - (lo + hi) / 2) * 360 / 4095 if m != "gripper" else 100 * (min(hi, max(lo, v)) - lo) / (hi - lo)
    if cal["gripper"].get("drive_mode"):
        out["gripper"] = 100 - out["gripper"]
    return out


class ArmReader:
    """``read_once()`` for a check, or ``start()`` for a background thread that keeps ``state`` fresh and reconnects."""

    def __init__(self, port: str | None = None, robot_id: str = "visor_so101", hz: float = 50.0, joint_map: JointMap | None = None):
        self.configured, self.robot_id, self.hz = port, robot_id, hz
        self.jm = joint_map or (JointMap() if os.environ.get("VISOR_ARM") == "demo" else JointMap.load())
        self.opposite = camera_opposite()
        self.port, self.s, self.cal = "", None, None
        self.state: RobotState | None = None
        self.seen = 0.0                      # perf_counter of the newest sample
        self.error, self.warning = "", ""
        self.torque = False
        self.rate = 0.0
        self._stop, self._th = threading.Event(), None

    # ------------------------------------------------------------------ bus
    def _ask(self, i: int, instr: int, params, n: int, replies: int = 1) -> dict[int, bytes]:
        self.s.reset_input_buffer()
        self.s.write(packet(i, instr, params))
        return parse(self.s.read(replies * (6 + n)), n)

    def open(self) -> None:
        self.cal = load_calibration(self.robot_id) if os.environ.get("VISOR_ARM") != "demo" else DEMO_CAL
        self.port = find_port(self.configured)
        if self.port == "demo":
            self.s = DemoBus()
        else:
            import serial
            try:
                self.s = serial.Serial(self.port, 1_000_000, timeout=0.03, write_timeout=0.2)
            except serial.SerialException as e:
                raise ArmError(f"{self.port} cannot be opened. Close other programs that use the arm (run_real.py, LeRobot).") from e
        got: dict = {}
        for _ in range(3):
            for i in IDS:
                if i not in got:
                    got |= self._ask(i, READ, [CAL_REG, CAL_LEN], CAL_LEN)
        missing = [f"{i} ({LEROBOT_MOTORS[i - 1]})" for i in IDS if i not in got]
        if missing:
            raise ArmError("No motor answers: is the arm's power supply on?" if len(missing) == 6 else
                           f"Motor {', '.join(missing)} does not answer: check the cable of the first missing one.")
        w = lambda b, reg: int.from_bytes(b[reg - CAL_REG:reg - CAL_REG + 2], "little")
        bad = [m for i, m in zip(IDS, LEROBOT_MOTORS) if (w(got[i], 9), w(got[i], 11), signed(w(got[i], 31), 11))
               != (self.cal[m]["range_min"], self.cal[m]["range_max"], self.cal[m]["homing_offset"])]
        self.warning = f"The calibration stored in {', '.join(bad)} differs from the LeRobot file: the pose shown may be wrong. Run lerobot-calibrate again." if bad else ""

    def close_port(self) -> None:
        s, self.s = self.s, None
        if s is not None:
            try:
                s.close()
            except Exception:
                pass

    def read_once(self) -> RobotState:
        got = self._ask(0xFE, SYNC_READ, [STATE_REG, STATE_LEN, *IDS], STATE_LEN, 6)
        if len(got) < 6:
            raise ArmError(f"Motor {', '.join(str(i) for i in IDS if i not in got)} stopped answering.")
        B = [got[i] for i in IDS]
        w = lambda reg, bit: np.array([signed(int.from_bytes(b[reg - STATE_REG:reg - STATE_REG + 2], "little"), bit) for b in B], float)
        q = self.jm.from_lerobot(to_values(w(56, 15), self.cal))
        speed = w(58, 15) * 360 / 4096
        g = self.cal["gripper"]
        speed[5] *= 4096 / 360 * 100 / (g["range_max"] - g["range_min"]) * (-1 if g.get("drive_mode") else 1)
        self.torque = any(b[0] for b in B)
        return RobotState(t=time.time(), q=q, qd=self.jm.vel_from_lerobot(speed), q_cmd=q.copy(), load=np.clip(w(60, 10) / 1000, -1, 1),
                          current=np.abs(w(69, 15)) * 0.0065, temperature=np.array([float(b[63 - STATE_REG]) for b in B]),
                          voltage=np.array([b[62 - STATE_REG] / 10 for b in B]), torque_enabled=self.torque)

    # ------------------------------------------------------------------ background thread
    def start(self) -> "ArmReader":
        self._th = threading.Thread(target=self._loop, name="arm-reader", daemon=True)
        self._th.start()
        return self

    def _loop(self) -> None:
        misses, n, t0 = 0, 0, time.perf_counter()
        nxt = t0
        while not self._stop.is_set():
            try:
                if self.s is None:
                    self.open()
                self.state = self.read_once()
                self.seen, self.error, misses = time.perf_counter(), "", 0
                n += 1
            except Exception as e:                      # one lost packet is normal; a series means cable or power
                misses += 1
                if self.s is None or misses >= 5:
                    self.error = str(e) if isinstance(e, ArmError) else "The USB connection to the arm was lost."
                    self.close_port()
                    self._stop.wait(1.0)
                elif not isinstance(e, ArmError):
                    self.close_port()
            now = time.perf_counter()
            if now - t0 >= 1:
                self.rate, n, t0 = n / (now - t0), 0, now
            nxt = max(nxt + 1 / self.hz, now)
            self._stop.wait(nxt - now)
        self.close_port()

    def close(self) -> None:
        self._stop.set()
        if self._th is not None:
            self._th.join(2.0)
        self.close_port()

    @property
    def fresh(self) -> bool:
        return self.state is not None and time.perf_counter() - self.seen < STALE_S

    def info(self) -> dict:
        """What the app shows about the connection."""
        return dict(ok=self.fresh, port=self.port, demo=self.port == "demo", torque=bool(self.torque), hz=round(self.rate, 1), camera_opposite=self.opposite,
                    error="" if self.fresh else self.error or "Waiting for the arm.", warning=self.warning)


def probe(port: str | None, robot_id: str) -> dict:
    """Open, read one state, close. Raises :class:`ArmError` with a fix-it text."""
    r = ArmReader(port, robot_id)
    try:
        r.open()
        for k in range(3):
            try:
                r.state, r.seen = r.read_once(), time.perf_counter()
                break
            except ArmError:
                if k == 2:
                    raise
        return r.info()
    finally:
        r.close_port()


# ---------------------------------------------------------------------- rehearsal without hardware
DEMO_CAL = {m: dict(id=i, drive_mode=0, homing_offset=0, range_min=800, range_max=3200) for i, m in enumerate(LEROBOT_MOTORS, 1)}


class DemoBus:
    """Emulates the servo bus on byte level (same packets as the real one) with a slow wave around a work pose."""
    MID = (0, -20, 30, 60, 0, 700)               # degrees; gripper: ticks from the middle
    AMP = (35, 12, 12, 8, 25, 400)

    def __init__(self):
        self.out, self.t0, self.dead, self.sent = b"", time.perf_counter(), False, []

    def reset_input_buffer(self) -> None:
        self.out = b""

    def close(self) -> None:
        self.out = b""

    def regs(self, i: int) -> bytearray:
        r, c, t = bytearray(96), DEMO_CAL[LEROBOT_MOTORS[i - 1]], time.perf_counter() - self.t0
        put = lambda a, v: r.__setitem__(slice(a, a + 2), int(v).to_bytes(2, "little"))
        put(9, c["range_min"]), put(11, c["range_max"])
        k = 4095 / 360 if i < 6 else 1
        w = 0.5 + 0.07 * i
        put(56, 2000 + k * (self.MID[i - 1] + self.AMP[i - 1] * math.sin(w * t)))
        v = k * self.AMP[i - 1] * w * math.cos(w * t)
        put(58, abs(int(v)) | (0x8000 if v < 0 else 0))
        r[62], r[63] = 121, 31
        return r

    def write(self, p: bytes) -> int:
        self.sent.append(p)
        if self.dead:
            return len(p)
        reg, n = p[5], p[6]
        for i in (p[7:-1] if p[4] == SYNC_READ else [p[2]]):
            body = bytes([i, n + 2, 0]) + bytes(self.regs(i)[reg:reg + n])
            self.out += b"\xff\xff" + body + bytes([~sum(body) & 0xFF])
        return len(p)

    def read(self, n: int) -> bytes:
        o, self.out = self.out[:n], self.out[n:]
        return o
