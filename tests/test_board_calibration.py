"""Board calibration (visor/hw/board_view.py) on the Mock arm, and the torque-on protection of the real arm's driver."""
import numpy as np
import pytest

from visor.hw import board_view as B
from visor.hw.joint_map import LEROBOT_MOTORS


@pytest.mark.parametrize("seed", [1, 2])
def test_finds_base_zeros_and_camera(seed):
    r = B.simulate(seed)
    assert r["ok"], r["error"]
    t = r["truth_check"]
    assert t["base_err_mm"] < 2 and t["yaw_err_deg"] < 0.5 and t["zero_err_deg"] < 1.5 and t["grasp_point_err_mm"] < 3
    m = B.wrist_mount_result(r)
    assert (m["w"], m["h"]) == (320, 240) and abs(m["cx"] - 159.5) < 15


def test_a_board_that_moves_is_noticed(monkeypatch):
    real, n = B.board_points, [0]

    def moved(rgb):
        n[0] += 1
        P, uv = real(rgb)
        return P + ([0.012, 0.0] if n[0] > 14 else [0.0, 0.0]), uv
    monkeypatch.setattr(B, "board_points", moved)
    assert not B.simulate(1)["ok"]


def test_a_key_stops_the_arm_where_it_is(monkeypatch):
    n, seen = [0], {}
    real = B.drive

    def drive(robot, safety, goal, stop=None, **k):
        seen["s"] = safety
        real(robot, safety, goal, lambda: n.__setitem__(0, n[0] + 1) or n[0] > 25, **k)
    drive.errors0 = 0
    monkeypatch.setattr(B, "drive", drive)
    real.errors0 = 0
    with pytest.raises(B.Stopped, match="key"):
        B.simulate(1)
    assert seen["s"].state == "hold"


class FakeBus:
    """Six servos after power-up: goal register 0, the joints somewhere else."""

    def __init__(self, stuck=()):
        self.pos = {m: 1000 + 300 * k for k, m in enumerate(LEROBOT_MOTORS)}
        self.goal, self.on, self.log, self.stuck = dict.fromkeys(LEROBOT_MOTORS, 0), False, [], stuck

    def enable_torque(self, *a, **k):
        self.on = True
        self.log.append(max(abs(self.goal[m] - self.pos[m]) for m in LEROBOT_MOTORS))       # how far the arm would jump

    def disable_torque(self, *a, **k):
        self.on = False

    def read(self, reg, m, **k):
        return (self.goal if reg == "Goal_Position" else self.pos)[m]

    def write(self, reg, m, v, **k):
        if reg == "Goal_Position" and m not in self.stuck:
            self.goal[m] = v

    def sync_read(self, reg, **k):
        return dict.fromkeys(LEROBOT_MOTORS, 0.0)


def arm(monkeypatch, bus):
    import lerobot.robots.so_follower as so

    from visor.hw.robot import SO101Robot

    class Follower:
        def __init__(self, cfg):
            self.bus = bus

        def connect(self, calibrate):
            self.bus.disable_torque()
            self.bus.enable_torque()          # what LeRobot's configure() does at its end

        def disconnect(self):
            pass
    monkeypatch.setattr(so, "SO101Follower", Follower)
    from visor.hw.joint_map import JointMap
    return SO101Robot("none", joint_map=JointMap())


def test_the_arm_does_not_jump_when_torque_comes_on(monkeypatch):
    bus = FakeBus()
    r = arm(monkeypatch, bus)
    r.connect()
    assert not bus.on and bus.log == []              # connecting never powers the motors
    r.torque_on()
    assert bus.on and bus.log == [0]
    r.torque_off()
    r.disconnect()


def test_torque_stays_off_if_a_goal_cannot_be_set(monkeypatch):
    bus = FakeBus(stuck=("elbow_flex",))
    r = arm(monkeypatch, bus)
    r.connect()
    with pytest.raises(RuntimeError, match="elbow_flex"):
        r.torque_on()
    assert not bus.on
    r.disconnect()


def test_one_false_temperature_is_ignored_but_real_heat_is_not(monkeypatch):
    r = arm(monkeypatch, FakeBus())
    cool, false = np.full(6, 33.0), np.array([33, 33, 33, 33, 74.0, 33])
    assert r._steady_temperature(cool).max() == 33
    assert r._steady_temperature(false).max() == 33 and r._steady_temperature(cool).max() == 33
    assert r._steady_temperature(None).max() == 33                           # one failed read keeps the last value
    assert [r._steady_temperature(false).max() for _ in range(3)] == [33, 33, 74]
    r = arm(monkeypatch, FakeBus())
    assert max(r._steady_temperature(np.full(6, float(t))).max() for t in range(33, 63)) == 62      # slow heating passes at once
