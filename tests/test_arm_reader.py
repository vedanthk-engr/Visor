"""The app's read-only link to the physical arm: it can never send anything that moves or changes the arm."""
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visor.hw import arm_reader as A  # noqa: E402
from visor.hw.joint_map import LEROBOT_MOTORS  # noqa: E402


@pytest.fixture
def arm(monkeypatch):
    monkeypatch.setenv("VISOR_ARM", "demo")
    r = A.ArmReader()
    yield r
    r.close()


@pytest.mark.parametrize("instr", [0x03, 0x04, 0x05, 0x06, 0x0B, 0x83])     # write, reg write, action, reset, offset, sync write
def test_refuses_everything_but_reading(instr):
    with pytest.raises(PermissionError):
        A.packet(1, instr, [40, 1])


def test_only_reads_go_over_the_wire(arm):
    arm.open()
    sent = arm.s.sent
    for _ in range(5):
        st = arm.read_once()
    assert len(sent) >= 6 and all(p[4] in A.READ_ONLY for p in sent)
    assert st.q.shape == (6,) and np.isfinite(st.q).all() and not st.torque_enabled
    assert np.allclose(st.voltage, 12.1) and np.allclose(st.temperature, 31)


def test_units_match_lerobot():
    """Same numbers as LeRobot's own conversion for the same ticks and calibration."""
    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.motors_bus import MotorCalibration, SerialMotorsBus
    cal = {m: dict(id=i, drive_mode=0, homing_offset=-1000, range_min=700 + 40 * i, range_max=3100 + 10 * i) for i, m in enumerate(LEROBOT_MOTORS, 1)}
    mode = lambda m: MotorNormMode.RANGE_0_100 if m == "gripper" else MotorNormMode.DEGREES

    class Bus:
        calibration = {m: MotorCalibration(**c) for m, c in cal.items()}
        motors = {m: Motor(c["id"], "sts3215", mode(m)) for m, c in cal.items()}
        _id_to_name = lambda s, i: LEROBOT_MOTORS[i - 1]
        _id_to_model = lambda s, i: "sts3215"
        _inverts_in_software = lambda s, m: True
        resolution = lambda s, m: 4096
    ticks = [900, 1500, 2048, 2600, 3000, 2222]
    want = SerialMotorsBus._normalize(Bus(), dict(zip(range(1, 7), ticks)))
    got = A.to_values(ticks, cal)
    assert np.allclose([got[m] for m in LEROBOT_MOTORS], [want[i] for i in range(1, 7)])


def test_parse_skips_noise_and_bad_checksums():
    good = b"\xff\xff\x03\x04\x00\x10\x20"
    good += bytes([~sum(good[2:]) & 0xFF])
    assert A.parse(b"\xff\x00" + good + good[:-1] + b"\x00", 2) == {3: b"\x10\x20"}
    assert A.signed(0x8005, 15) == -5 and A.signed(0x0405, 10) == -5 and A.signed(5, 15) == 5


def test_lost_cable_is_reported_and_recovers(arm):
    arm.start()
    end = time.time() + 3
    while not arm.fresh and time.time() < end:
        time.sleep(0.02)
    assert arm.info()["ok"]
    arm.s.dead = True
    time.sleep(0.8)
    i = arm.info()
    assert not i["ok"] and i["error"]
    end = time.time() + 4                       # the reader opens the port again by itself
    while not arm.fresh and time.time() < end:
        time.sleep(0.02)
    assert arm.info()["ok"]


def test_no_arm_says_what_to_do(monkeypatch):
    monkeypatch.delenv("VISOR_ARM", raising=False)
    from serial.tools import list_ports
    monkeypatch.setattr(list_ports, "comports", lambda: [])
    with pytest.raises(A.ArmError, match="plug in"):
        A.find_port("COM3")
