"""v5.1: the parts that make the physical arm and its window keep pace (nothing physical is opened)."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from visor.hw.arm_reader import DEMO_CAL, DemoBus, STATE_LEN, STATE_REG
from visor.hw.joint_map import LEROBOT_MOTORS, JointMap


# ---------------------------------------------------------------- servo bus
class Raw:
    """rustypot's raw read on the emulated servos of the arm reader."""

    def __init__(self):
        self.regs, self.dead, self.shift = [bytes(DemoBus().regs(i)) for i in range(1, 7)], False, 0

    def sync_read_raw_with_error(self, ids, addr, length, retries=0):
        if self.dead:
            raise TimeoutError("no answer")
        assert (addr, length) == (STATE_REG, STATE_LEN)
        return [(self.regs[i - 1][addr + self.shift:addr + self.shift + length], 0) for i in ids]


class LeBus:
    """LeRobot's bus as far as the robot class uses it, on the same registers."""

    def __init__(self):
        self.raw = self._connected_bus = Raw()
        self.motors = {m: SimpleNamespace(id=i) for i, m in enumerate(LEROBOT_MOTORS, 1)}
        self.sent, self.singles = [], 0

    def _normalize(self, v):
        from visor.hw.arm_reader import to_values
        d = to_values([v[i] for i in range(1, 7)], DEMO_CAL)
        return {i: d[m] for i, m in enumerate(LEROBOT_MOTORS, 1)}

    def sync_read(self, reg, normalize=True, **k):
        self.singles += 1
        a, n, sign = dict(Present_Position=(56, 2, 15), Present_Velocity=(58, 2, 15), Present_Load=(60, 2, 10), Present_Voltage=(62, 1, 8),
                          Present_Temperature=(63, 1, 8), Present_Current=(69, 2, 15))[reg]
        from visor.hw.arm_reader import signed
        v = {i: signed(int.from_bytes(self.raw.regs[i - 1][a:a + n], "little"), sign) for i in range(1, 7)}
        v = self._normalize(v) if normalize else v
        return {m: v[i] for i, m in enumerate(LEROBOT_MOTORS, 1)}

    def enable_torque(self, *a, **k): ...
    def disable_torque(self, *a, **k): ...


@pytest.fixture
def arm(monkeypatch):
    import lerobot.robots.so_follower as so
    from visor.hw.robot import SO101Robot
    bus = LeBus()

    class Follower:
        def __init__(self, cfg): self.bus = bus
        def connect(self, calibrate): ...
        def disconnect(self): ...
        def send_action(self, a): bus.sent.append(a)
    monkeypatch.setattr(so, "SO101Follower", Follower)
    r = SO101Robot("none", joint_map=JointMap())
    yield r, bus
    r.disconnect()


def test_one_read_says_the_same_as_six(arm):
    r, bus = arm
    r.connect()
    assert r.block
    a, b = r._read_bus(), r._read_block()
    for k in ("q", "qd", "load", "current", "temperature", "voltage"):
        assert np.allclose(getattr(a, k), getattr(b, k)), k
    n, t0 = bus.singles, r.read_state().t
    time.sleep(0.3)
    assert bus.singles == n and r.read_state().t > t0          # the loop runs on the block alone


def test_a_block_that_disagrees_is_not_used(arm):
    r, bus = arm
    bus.raw.shift = 2                                          # another register layout
    r.connect()
    assert not r.block and r.read_state() is not None


def test_a_block_that_stops_coming_falls_back(arm):
    r, bus = arm
    r.connect()
    bus.raw.dead = True
    time.sleep(0.6)
    t0 = r.read_state().t
    time.sleep(0.2)
    assert not r.block and r.read_state().t > t0


def test_a_hot_reading_must_last(arm):
    r, bus = arm
    r.connect()
    r._stop.set()
    r._thread.join()
    hot = np.full(6, 75.0)
    assert r._steady_temperature(hot).max() < 40
    for _ in range(7):
        t = r._steady_temperature(hot)
    assert t.min() == 75


# ---------------------------------------------------------------- live feed
def test_the_window_hears_from_the_arm_while_the_planner_thinks():
    from visor.telemetry import schema as S
    from visor.telemetry.bus import Bus
    from visor.telemetry.live import LiveFeed

    class Dev:
        n = 0

        def read_state(self):
            z = np.zeros(6)
            return SimpleNamespace(t=time.time(), q=z, qd=z, q_cmd=z, load=z, current=z, temperature=z, voltage=z, torque_enabled=True)

        def read(self):
            Dev.n += 1
            return SimpleNamespace(rgb=np.zeros((540, 960, 3), np.uint8), t=time.time(), seq=Dev.n // 2)     # every picture is offered twice
    be, bus, got = SimpleNamespace(robot=Dev(), camera=Dev(), wrist=None, ctrl=np.ones(6)), Bus(), []
    bus.subscribe(got.append)
    f = LiveFeed(be, bus).start()
    time.sleep(0.4)
    assert not [m for m in got if isinstance(m, S.Frame)]       # while placing the station shows its own picture
    f.pictures, f.step = True, 7
    time.sleep(0.6)                                             # nobody calls anything: the feed runs on its own
    f.close()
    J, F = [m for m in got if isinstance(m, S.JointState)], [m for m in got if isinstance(m, S.Frame)]
    assert len(J) > 20 and J[-1].step == 7 and J[-1].q_cmd == [1.0] * 6
    assert 4 <= len(F) <= 16 and F[0].w == 640 and len({m.wall for m in F}) == len(F)
    n = len(got)
    time.sleep(0.1)
    assert len(got) == n


# ---------------------------------------------------------------- exclusion zone in motion
def guard():
    from visor.safety.guard import SafetyGuard
    g = SafetyGuard.__new__(SafetyGuard)
    seen = []

    class Zone:
        last = {}

        def update(self, t, rgb, q):
            seen.append(t)
            self.last = dict(state="intrusion", intrusion=True, area=9, blobs=[1])
            return self.last
    st = SimpleNamespace(state="ok", clock=time.time)
    st.enter_hold = lambda *a: setattr(st, "state", "hold")
    g.zone, g.safety, g.holding, g.counts, g.events, g.on_event = Zone(), st, set(), dict(operator_estop=0, auto_hard_stop=0, safety_hold=0), [], None
    g._confirm, g._zone_lock, g._seq, g.frame_t = False, threading.RLock(), None, 0.0
    return g, seen


def test_the_same_picture_never_counts_twice():
    g, seen = guard()
    for s in (1, 1, 2, 2, 2, 3):
        g.frame(float(s), None, None, s, moving=True)
    assert len(seen) == 3 and g.holding == {"zone"} and g.safety.state == "hold"


def test_a_confirmation_waits_for_the_look():
    g, _ = guard()
    done = []
    g.confirm_zone = lambda t: done.append(t)
    g._confirm = True
    g.frame(1.0, None, None, 1, moving=True)
    assert not done and g._confirm
    g.frame(1.0, None, None, 1)
    assert done and not g._confirm


def test_the_zone_is_checked_while_the_arm_moves():
    from visor.hw.backend import HardwareBackend
    z = np.zeros(6)
    n = [0]

    class Rob:
        source = "real"
        def read_state(self): return SimpleNamespace(t=time.time(), q=z, load=z, temperature=z)
        def send_joint_targets(self, q): ...
        def wait_tick(self, dt): time.sleep(dt)

    class Cam:
        def read(self):
            n[0] += 1
            return SimpleNamespace(rgb=None, depth=None, t=time.time(), seq=n[0])
    be = HardwareBackend(Rob(), Cam(), None, {})
    calls = []
    be.guard = SimpleNamespace(zone=1, frame_t=0.0, tick=lambda st: [])

    def frame(t, rgb, q, seq, moving):
        calls.append(seq)
        be.guard.frame_t = time.perf_counter()
    be.guard.frame = frame
    for _ in range(20):
        be.step(z)
    assert 8 <= len(calls) <= 11                                # one second of motion: ten checks, as before v5.1


# ---------------------------------------------------------------- perception and planner
def test_fast_labels_are_the_plain_ones():
    from visor.perception.rgb_estimator import RGBEstimator
    e = RGBEstimator.__new__(RGBEstimator)
    e.surface = dict(margin=[0.04, 0.035, 0.155])
    rng = np.random.default_rng(0)
    img = np.clip(np.array([150, 110, 80]) + rng.normal(0, 12, (540, 960, 3)), 0, 255)
    for k, c in enumerate(((190, 50, 40), (60, 150, 80), (60, 90, 200), (150, 230, 225), (20, 20, 20))):
        img[100:180, 100 + 150 * k:180 + 150 * k] = np.clip(np.array(c) + rng.normal(0, 15, (80, 80, 3)), 0, 255)
    img = img.astype(np.uint8)
    roi = np.zeros((540, 960), bool)
    roi[20:500, 30:900] = True
    for r in (None, roi):
        e.roi_mask = lambda h, w, r=r: r
        a = [e._labels_on_surface(img), e.pale_green, e.pale_blue, e.bin_red, e.true_red]
        b = [e._labels_on_surface_plain(img), e.pale_green, e.pale_blue, e.bin_red, e.true_red]
        assert all((x == y).all() for x, y in zip(a, b)) and a[0].any()


def test_the_real_gripper_is_aimed_where_it_holds():
    """hw.grasp_aim: the gripper goes to the middle of the span in which the real fingers held a cube."""
    from visor.control.ik import IKSolver
    from visor.control.primitives import ChunkBuilder
    from visor.perception.state_estimator import Observation
    from visor.planning.candidates import Candidate, CandidateGenerator
    ik = IKSolver()
    b, up = ChunkBuilder(ik), np.array([0.0, 1.0])
    obs = Observation(joints=np.zeros(6), cube_pos=np.array([[0.05, -0.2, 0.0125], [0.2, -0.1, 0.0125], [-0.2, -0.1, 0.0125]]), cube_yaw=np.zeros(3),
                      cube_visible=np.ones(3, bool), held=np.zeros(3, bool), in_bin=np.zeros((3, 3), bool), bin_xy=np.array([[0.0, -0.33], [0.1, -0.33], [-0.1, -0.33]]))
    q0 = np.r_[b.pose([0.05, -0.2, 0.07], 0.0, None), 0.45]

    def across(gen, dx):
        c = gen.build(Candidate("descend", 0, -1, dict(dx=dx, dy=dx, dz=0.0, speed=1.0)), q0, obs)
        p, R = ik.fk(np.asarray(c.chunk[-1])[:5])
        u = np.array([-R[1, 0], R[0, 0]])
        return 1000 * float(u @ (obs.cube_pos[0][:2] - p[:2])) / np.linalg.norm(u), np.asarray(c.chunk[-1])
    plain, real = CandidateGenerator(b), CandidateGenerator(b)
    real.aim, real.spread, real.gate = 0.0035, 0.004, 0.006
    a0, _ = across(plain, 0.0)
    a1, q1 = across(real, 0.0)
    assert abs(a0) < 1.0 and abs(a1 + 3.5) < 1.0
    assert abs(across(real, 0.015)[0] + 3.5) <= 5.0 < abs(across(plain, 0.015)[0]) + 5
    assert real.on_target(obs, q1) and plain.on_target(obs, q1)
    side = obs.cube_pos.copy()
    side[0, :2] += 0.010 * up                                   # it lies 6 mm on the side where closings came up empty
    from dataclasses import replace
    p, R = ik.fk(q1[:5])
    u = np.array([-R[1, 0], R[0, 0]]) / np.linalg.norm([R[1, 0], R[0, 0]])
    side[0, :2] = p[:2] + 0.006 * u
    assert not real.on_target(replace(obs, cube_pos=side), q1) and plain.on_target(replace(obs, cube_pos=side), q1)


def test_the_medium_profile_lies_between_the_others():
    from visor.app.station import SPEEDS
    from visor.safety import profiles as P
    assert SPEEDS["medium"][2] == "medium" and SPEEDS["slow"][1]
    assert P.get("demo").max_speed < P.get("medium").max_speed < P.get("trial").max_speed
    assert P.get("medium").load_limit == P.get("demo").load_limit


def test_label_says_the_version_of_the_folder():
    from pathlib import Path

    from visor.modes import _label
    assert _label(Path("x/checkpoints/frozen/v5/overhead_only")) == "v5 frozen "
    assert _label(Path("x/checkpoints/v4/overhead_only")) == "v4 "


def test_window_can_ask_for_lighter_pictures():
    from types import SimpleNamespace as N

    from visor.app.external import ExternalGateway
    gw = N(station=N(COMMANDS=(), feed=N(fps=25.0, q=70)))
    assert ExternalGateway.command(gw, dict(cmd="display", fps=15, quality=60))["ok"]
    assert (gw.station.feed.fps, gw.station.feed.q) == (15.0, 60)
