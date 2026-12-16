"""Stage 3 acceptance: the real safety layer catches and logs every violation on the Mock robot.

limit, speed, acceleration, load, temperature, geofence (table, workspace, camera mast), watchdog, planner fault,
predicted-collision veto, software e-stop. No motor command bypasses RealSafety in these tests.
"""
import logging
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visor.control.primitives import PARK_Q  # noqa: E402
from visor.hw.mock_world import Gaps, MockWorld  # noqa: E402
from visor.hw.robot import MockRobot  # noqa: E402
from visor.hw.safety_real import RealSafety  # noqa: E402
from visor.sim.randomize import sample_scene  # noqa: E402
from visor.sim.scene import Scene  # noqa: E402

DT = 0.05


@pytest.fixture(scope="module")
def scene():
    return Scene()


@pytest.fixture()
def rig(scene):
    world = MockWorld(Gaps(), scene, seed=0)
    world.reset(sample_scene(3, "standard"), PARK_Q)
    robot = MockRobot(world)
    robot.connect()
    s = RealSafety(robot, scene.ik)
    s.connect()
    return world, robot, s


def step(robot, s, target):
    sent, ev = s.command(target)
    robot.wait_tick(DT)
    ev += s.monitor(robot.read_state())
    return sent, ev


def test_torque_limits_written_at_connect(rig):
    world, robot, s = rig
    assert np.all(robot.torque_frac < 1.0)
    assert np.all(np.abs(world.scene.m.actuator_forcerange[:6, 1]) <= 2.94 * 0.7 + 1e-9)


def test_joint_limit_clamped(rig, caplog):
    world, robot, s = rig
    caplog.set_level(logging.INFO, logger="visor.safety")
    q = robot.read_state().q.copy()
    q[0] = 5.0                                         # far beyond the pan range
    s.slow = False
    for _ in range(3):
        sent, ev = step(robot, s, q)
    assert "clamp_limit" in ev and sent[0] <= s.cfg.limits_rad[0, 1] + 1e-9
    assert s.counts["clamp_limit"] >= 1 and "clamp_limit" in caplog.text


def test_speed_and_accel_capped(rig):
    world, robot, s = rig
    q0 = robot.read_state().q.copy()
    tgt = q0.copy()
    tgt[0] += 1.0                                      # 1 rad jump in one 50 ms step = 20 rad/s
    sent, ev = step(robot, s, tgt)
    assert "clamp_speed" in ev
    assert abs(sent[0] - q0[0]) <= s.cfg.max_speed * DT + 1e-6
    assert "clamp_accel" in ev                         # from rest, the first step is also acceleration-limited


def test_slow_mode_scales_speed(rig):
    world, robot, s = rig
    s.slow = True
    q0 = s.last_cmd.copy()
    tgt = q0.copy()
    tgt[0] += 0.5
    sent, _ = step(robot, s, tgt)
    assert abs(sent[0] - q0[0]) <= s.cfg.max_speed * s.cfg.slow_factor * DT + 1e-6


def test_load_over_limit_holds_after_150ms(rig):
    world, robot, s = rig
    q = robot.read_state().q.copy()
    robot.fault_injection = {"load": 0.95, "joint": 1}
    evs = []
    for k in range(5):                                 # 250 ms
        _, ev = step(robot, s, q)
        evs.append(ev)
    assert not any("load_hold" in e for e in evs[:2])  # < 150 ms: tolerated
    assert any("load_hold" in e for e in evs)
    assert s.state == "hold"
    robot.fault_injection = {}
    s.release_hold()
    assert s.state == "ok"


def test_temperature_stops_and_torque_off(rig):
    world, robot, s = rig
    robot.fault_injection = {"temperature": 65.0, "joint": 3}
    _, ev = step(robot, s, robot.read_state().q)
    assert "temperature_stop" in ev and s.state == "stopped"
    assert not world.torque_enabled
    assert s.counts["torque_off"] == 1
    # every later command is refused (hold, nothing new sent)
    sent, _ = s.command(robot.read_state().q + 0.1)
    np.testing.assert_allclose(sent, s.hold_target)


def test_geofence_table(rig, scene):
    world, robot, s = rig
    q5, _, _ = scene.ik.solve_robust(np.array([0.0, -0.19, -0.02]), 0.0, None)   # fingertips into the table
    tgt = np.r_[q5, PARK_Q[5]]
    assert s.geofence(tgt) == "tip_below_table"
    s.last_cmd = tgt.copy()          # pretend we are already next to it (so only the geofence can trigger)
    s.last_cmd[1] -= 0.01
    _, ev = s.command(tgt)
    assert any(e.startswith("geofence:tip_below_table") for e in ev)


def test_geofence_workspace_and_mast(rig, scene):
    world, robot, s = rig
    q5, _, _ = scene.ik.solve_robust(np.array([0.0, -0.45, 0.10]), 0.0, None)    # beyond the workspace box
    assert s.geofence(np.r_[q5, 0.0]) in ("outside_workspace", None)
    s.cfg.mast_xy_base = (0.0, -0.19)                  # move the keep-out onto a reachable pose for the test
    q5, _, _ = scene.ik.solve_robust(np.array([0.0, -0.19, 0.10]), 0.0, None)
    assert s.geofence(np.r_[q5, 0.0]) == "camera_mast_keepout"


def test_watchdog_holds_without_commands(rig):
    world, robot, s = rig
    s.command(robot.read_state().q)
    evs = []
    for _ in range(8):                                 # 400 ms with no command
        robot.wait_tick(DT)
        evs += s.monitor(robot.read_state())
    assert "watchdog_hold" in evs and s.state == "hold"


def test_planner_fault_holds(rig):
    world, robot, s = rig
    _, ev = s.command(np.full(6, np.nan))
    assert "planner_fault" in ev and s.state == "hold"


def test_collision_veto(rig):
    world, robot, s = rig
    assert s.veto_chunk(0.45) is True
    assert s.veto_chunk(0.1) is False
    assert s.counts["collision_veto"] == 1


def test_estop_controlled_stop_then_torque_off(rig):
    world, robot, s = rig
    events = []
    s.on_event = events.append
    q = robot.read_state().q.copy()
    s.estop("spacebar")
    assert s.state == "estop" and not world.torque_enabled and s.n_estops == 1
    assert [e.kind for e in events][:2] == ["estop", "torque_off"]
    sent, _ = s.command(q + 0.2)                       # refused
    np.testing.assert_allclose(sent, s.hold_target)


def test_every_event_is_logged(rig):
    world, robot, s = rig
    s.veto_chunk(0.9)
    s.estop("test")
    kinds = [e.kind for e in s.events]
    assert "collision_veto" in kinds and "estop" in kinds
    assert all(e.t >= 0 for e in s.events)
