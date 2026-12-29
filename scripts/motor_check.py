"""Quick check of the six SO-101 servos (Feetech STS3215): each one moves a few degrees and back, one at a time.

    python scripts/motor_check.py --scan     # read only, nothing moves
    python scripts/motor_check.py            # scan, then type MOVE to start
    python scripts/motor_check.py --only 6   # one motor

Needs only pyserial: no LeRobot calibration, no cameras. It does NOT go through RealSafety (that needs a calibrated arm);
instead moves are small, slow, limited in torque, relative to where each joint already is, and torque ends off.
Rest the arm in a stable folded pose first, clear of its end stops, with nobody's hands near it.
"""
from __future__ import annotations

import argparse
import sys
import time

import serial
from serial.tools import list_ports

NAMES = {1: "shoulder_pan", 2: "shoulder_lift", 3: "elbow_flex", 4: "wrist_flex", 5: "wrist_roll", 6: "gripper"}
# STS3215 registers: (address, bytes)
MIN_POS, MAX_POS, MODE = (9, 2), (11, 2), (33, 1)
TORQUE, ACCEL, GOAL, SPEED, TORQUE_LIMIT = (40, 1), (41, 1), (42, 2), (46, 2), (48, 2)
POS, LOAD, VOLT, TEMP = (56, 2), (60, 2), (62, 1), (63, 1)
FAULTS = {0: "voltage", 1: "encoder", 2: "overheat", 3: "overcurrent", 5: "overload"}
TICKS_PER_DEG = 4096 / 360
MAX_TEMP_C = 55


class BusError(Exception):
    pass


class Bus:
    def __init__(self, port: str):
        self.s = serial.Serial(port, 1_000_000, timeout=0.05, write_timeout=0.5)
        self.faults: dict[int, int] = {}

    def _txrx(self, i: int, instr: int, params: list[int], n_reply: int) -> bytes:
        body = [i, len(params) + 2, instr, *params]
        packet = bytes([0xFF, 0xFF, *body, ~sum(body) & 0xFF])
        for _ in range(3):
            self.s.reset_input_buffer()
            self.s.write(packet)
            r = self.s.read(6 + n_reply)
            if (len(r) == 6 + n_reply and r[:4] == bytes([0xFF, 0xFF, i, n_reply + 2])
                    and (~sum(r[2:-1]) & 0xFF) == r[-1]):
                self.faults[i] = r[4]
                return r[5:-1]
        raise BusError(f"motor {i}: no valid reply")

    def ping(self, i: int) -> bool:
        try:
            self._txrx(i, 1, [], 0)
            return True
        except BusError:
            return False

    def read(self, i: int, reg: tuple[int, int]) -> int:
        return int.from_bytes(self._txrx(i, 2, list(reg), reg[1]), "little")

    def write(self, i: int, reg: tuple[int, int], v: int) -> None:
        self._txrx(i, 3, [reg[0], *int(v).to_bytes(reg[1], "little")], 0)

    def pos(self, i: int) -> int:
        v = self.read(i, POS)
        return -(v & 0x7FFF) if v & 0x8000 else v

    def fault_text(self, i: int) -> str:
        f = self.faults.get(i, 0)
        return ", ".join(t for b, t in FAULTS.items() if f & (1 << b))


def find_port() -> str:
    ports = [p for p in list_ports.comports() if p.vid is not None]      # USB only: skips Bluetooth COM ports
    ports = [p for p in ports if p.vid == 0x1A86] or ports               # CH34x: the usual servo boards
    if len(ports) == 1:
        return ports[0].device
    if not ports:
        sys.exit("No USB serial port found. Plug in the servo board (and its USB data cable), or pass --port COMx.")
    sys.exit("Several USB serial ports, choose one with --port: " + ", ".join(f"{p.device} ({p.description})" for p in ports))


def go(bus: Bus, i: int, target: int) -> tuple[int, int]:
    """Move, wait until there (or 2 s). Returns (final position, peak load in 0.1 % of stall)."""
    bus.write(i, GOAL, target)
    peak, end = 0, time.monotonic() + 2.0
    while True:
        p = bus.pos(i)
        peak = max(peak, bus.read(i, LOAD) & 0x3FF)
        if abs(p - target) <= 12 or time.monotonic() > end:
            return p, peak
        time.sleep(0.02)


def check(bus: Bus, i: int, deg: float) -> tuple[bool, str]:
    if bus.read(i, MODE) != 0:
        return False, "not in position mode, skipped"
    if (t := bus.read(i, TEMP)) > MAX_TEMP_C:
        return False, f"too hot ({t} C), skipped"
    lo, hi = bus.read(i, MIN_POS), bus.read(i, MAX_POS)
    if hi <= lo:
        lo, hi = 0, 4095
    start = bus.pos(i)
    if not lo <= start <= hi:
        return False, f"position {start} is outside its limits {lo}..{hi}, skipped: move the joint by hand and retry"
    step = round(deg * TICKS_PER_DEG)
    targets = [t for t in (start + step, start - step) if lo <= t <= hi]
    saved = {r: bus.read(i, r) for r in (ACCEL, SPEED, TORQUE_LIMIT)}
    moved, peak = [], 0
    try:
        bus.write(i, ACCEL, 20)
        bus.write(i, SPEED, 250)                              # about 22 deg/s
        bus.write(i, TORQUE_LIMIT, 300 if i == 6 else 500)    # 30 % / 50 % of stall
        bus.write(i, GOAL, start)                             # hold here first: a stale goal would make it jump
        bus.write(i, TORQUE, 1)
        time.sleep(0.2)
        for t in targets:
            before = bus.pos(i)
            p, load = go(bus, i, t)
            moved.append((p - before) * (1 if t > start else -1) / TICKS_PER_DEG)
            peak = max(peak, load)
            _, load = go(bus, i, start)
            peak = max(peak, load)
    finally:
        bus.write(i, TORQUE, 0)
        for r, v in saved.items():
            bus.write(i, r, v)
    good = [m >= deg * 0.6 for m in moved]
    text = f"moved {' / '.join(f'{m:.1f}' for m in moved) or '0'} of {deg:g} deg, peak load {peak / 10:.0f} %"
    if (f := bus.fault_text(i)):
        return False, f"{text}, FAULT: {f}"
    if any(good) and not all(good):
        text += " (one direction blocked: end stop or something in the way?)"
    return any(good), text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="e.g. COM3 (default: the USB serial board that is plugged in)")
    ap.add_argument("--deg", type=float, default=8.0, help="size of the move, 3 to 15 (default 8)")
    ap.add_argument("--only", type=int, choices=sorted(NAMES), help="test one motor id")
    ap.add_argument("--scan", action="store_true", help="read only, nothing moves")
    a = ap.parse_args()
    if not 3 <= a.deg <= 15:
        ap.error("--deg must be 3 to 15")
    port = a.port or find_port()
    try:
        bus = Bus(port)
    except serial.SerialException as e:
        sys.exit(f"Cannot open {port}: {e}\nClose anything else that uses the arm.")

    ids = [a.only] if a.only else sorted(NAMES)
    print(f"Port {port}\n")
    found = []
    for i in ids:
        try:
            if not bus.ping(i):
                raise BusError("NO REPLY")
            print(f"  {i} {NAMES[i]:<14} found   {bus.read(i, VOLT) / 10:.1f} V  {bus.read(i, TEMP)} C  position {bus.pos(i)}"
                  + (f"  FAULT: {bus.fault_text(i)}" if bus.fault_text(i) else ""))
            found.append(i)
        except BusError as e:
            print(f"  {i} {NAMES[i]:<14} {e}")
    if not found:
        print("\nNo motor replies. Check the 12 V / 7.4 V supply, the 3-pin cables and the board's USB jumper.")
    elif len(found) < len(ids):
        print("\nMissing motors: check the cable from the motor before it, and that each id was set (lerobot-setup-motors).")
    if a.scan or not found:
        return 0 if len(found) == len(ids) else 1

    print(f"\nEach motor found moves about {a.deg:g} deg both ways, one at a time. The arm goes limp between and after moves."
          "\nRest it in a stable folded pose, hands clear, power switch within reach. Ctrl-C stops.")
    if input("Type MOVE to start: ").strip() != "MOVE":
        print("Nothing moved.")
        return 1

    results = {}
    try:
        for i in reversed(found):                             # gripper first: lightest load
            print(f"  {i} {NAMES[i]:<14} ", end="", flush=True)
            try:
                results[i] = check(bus, i, a.deg)
            except BusError as e:
                results[i] = (False, f"{e} (cable or power?)")
            print(("PASS  " if results[i][0] else "FAIL  ") + results[i][1], flush=True)
            time.sleep(0.3)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        for i in found:
            try:
                bus.write(i, TORQUE, 0)
            except (BusError, serial.SerialException):
                print(f"  WARNING: could not confirm torque off on motor {i}: switch the power off.")
    n = sum(ok for ok, _ in results.values())
    print(f"\n{n} of {len(ids)} motors passed.")
    return 0 if n == len(ids) else 1


if __name__ == "__main__":
    sys.exit(main())
