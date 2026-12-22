"""Every stop path, driven through Mock hardware: controlled stop -> torque off, logged with the right taxonomy."""
import time

import numpy as np
import pytest

from visor.safety.stop import StopConfig, bridge_for


@pytest.fixture(scope="module")
def mock():
    from visor.hw.factory import make_mock_backend
    return make_mock_backend(seed=3, cam_params="nominal", with_depth=False)


@pytest.fixture()
def be(mock):
    mock.safety.connect()                     # torque on, state ok
    mock.safety.reset(mock.joints())
    mock.safety.state = "ok"
    return mock


def _moving(be, n=4):
    q = be.joints()
    for k in range(n):
        be.step(q + np.r_[0.02 * (k + 1), 0, 0, 0, 0, 0])


def _stopped(be):
    return be.safety.state == "estop" or be.safety.state == "stopped"


def test_keyboard_space_and_esc(be):
    br = bridge_for(be.safety)
    _moving(be)
    assert not br.key("x")
    assert br.key("space")
    assert _stopped(be) and not be.world.torque_enabled
    assert br.counts() == {"operator_estop": 1, "auto_hard_stop": 0}
    assert be.safety.counts["estop"] == 1
    br.key("esc")                              # latched: a held key does not count twice
    assert br.counts()["operator_estop"] == 1
    be.safety.connect(); be.safety.state = "ok"; br.reset()
    assert br.key("esc") and _stopped(be)


def test_app_button(be):
    br = bridge_for(be.safety)
    br.app_button()
    assert _stopped(be) and not be.world.torque_enabled and br.events[-1].source == "app"


def test_hid_pedal_global_key(be):
    br = bridge_for(be.safety, StopConfig(hid_keys=["f13", "pause"]))
    assert not br.hid_poll_once(lambda vk: False)
    assert br.hid_poll_once(lambda vk: vk == 0x13)          # Pause, as a foot pedal sends it
    assert _stopped(be) and br.events[-1].source == "hid"
    # through the polling thread
    be.safety.connect(); be.safety.state = "ok"; br.reset()
    hits = {"n": 0}

    def pressed(vk):
        hits["n"] += 1
        return hits["n"] > 5 and vk == 0x7C                  # F13 after ~50 ms
    br.start_hid(pressed)
    t0 = time.time()
    while not br.latched and time.time() - t0 < 2:
        time.sleep(0.01)
    br.close()
    assert br.latched and _stopped(be)


class FakePort:
    def __init__(self, script):
        self.script = list(script)

    def read(self, n):
        time.sleep(0.02)
        return self.script.pop(0) if self.script else b""


def test_serial_button_and_heartbeat(be):
    t = [0.0]
    br = bridge_for(be.safety)
    br.clock = lambda: t[0]
    br._last_hb = 0.0
    for k in range(5):
        t[0] = 0.1 * k
        br.serial_feed("OK")
        assert not br.serial_check()
    br.serial_feed("STOP")
    assert _stopped(be) and br.events[-1].kind == "operator_estop" and br.events[-1].source == "serial"
    # missing heartbeat = automatic hard stop
    be.safety.connect(); be.safety.state = "ok"; br.reset()
    br.status["serial"] = "alive"
    br.serial_feed("OK")
    t[0] += 0.2
    assert not br.serial_check()
    t[0] += 0.2
    assert br.serial_check()
    assert _stopped(be) and not be.world.torque_enabled
    assert br.counts() == {"operator_estop": 1, "auto_hard_stop": 1}
    assert be.safety.counts.get("auto_hard_stop") == 1


def test_serial_cable_pulled_in_thread(be):
    br = bridge_for(be.safety, StopConfig(heartbeat_s=0.25))
    br.start_serial(FakePort([b"OK\n"] * 6))                  # ~120 ms of heartbeats, then nothing
    t0 = time.time()
    while not br.latched and time.time() - t0 < 3:
        time.sleep(0.01)
    br.close()
    assert br.latched and br.events[-1].kind == "auto_hard_stop" and _stopped(be)
    assert time.time() - t0 < 1.0


def test_stopped_arm_ignores_commands(be):
    br = bridge_for(be.safety)
    br.app_button()
    q = be.joints()
    be.step(q + 0.2)
    assert np.allclose(be.ctrl, be.safety.hold_target)
