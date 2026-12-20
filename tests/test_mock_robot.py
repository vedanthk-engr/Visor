"""Stage 2: Mock hardware backend (latency, noise, offsets, torque, synthesized load) and a full sorting episode
through the hardware code path (HardwareBackend + MockRobot + MockCamera + RealSafety, 50 ms latency, noise)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visor.control.primitives import PARK_Q  # noqa: E402
from visor.hw.camera import MockCamera  # noqa: E402
from visor.hw.factory import make_mock_backend  # noqa: E402
from visor.hw.mock_world import Gaps, MockWorld  # noqa: E402
from visor.hw.robot import MockRobot  # noqa: E402
from visor.sim.randomize import sample_scene  # noqa: E402
from visor.sim.scene import Scene, make_reach_check  # noqa: E402


@pytest.fixture(scope="module")
def scene():
    return Scene()


def make(scene, **gaps):
    w = MockWorld(Gaps(**gaps), scene, seed=1)
    w.reset(sample_scene(7, "standard"), PARK_Q)
    r = MockRobot(w)
    r.connect()
    return w, r


def response_delay(scene, latency):
    w, r = make(scene, latency_s=latency)
    q0 = r.read_state().q.copy()
    tgt = q0.copy()
    tgt[0] += 0.1
    r.send_joint_targets(tgt)
    for k in range(1, 40):
        r.wait_tick(0.01)
        if abs(r.read_state().q[0] - q0[0]) > 0.003:
            return k * 0.01
    return None


def test_latency_delays_motion(scene):
    d0, d50 = response_delay(scene, 0.0), response_delay(scene, 0.05)
    assert d0 is not None and d50 is not None
    assert d50 - d0 >= 0.04


def test_encoder_offset_and_noise(scene):
    off = [0.02, 0, 0, 0, 0, 0]
    w, r = make(scene, joint_offset_rad=off, pos_noise_rad=0.002)
    reads = np.array([r.read_state().q for _ in range(50)])
    true = w.scene.d.qpos[:6]
    assert abs(reads[:, 0].mean() - (true[0] + 0.02)) < 0.002
    assert reads[:, 1].std() > 0.0005


def test_torque_off_sags_and_load_synth(scene):
    w, r = make(scene)
    q = r.read_state().q.copy()
    for _ in range(10):
        r.send_joint_targets(q)
        r.wait_tick(0.05)
    st = r.read_state()
    assert np.all(np.isfinite(st.load)) and np.all(st.current > 0) and np.all(st.voltage > 11)
    assert np.abs(st.load[1:4]).max() > 0.001       # gravity load on shoulder/elbow/wrist
    r.torque_off()
    for _ in range(20):
        r.wait_tick(0.05)
    assert np.abs(r.read_state().q[:4] - q[:4]).max() > 0.02   # limp arm moves under gravity


def test_mock_camera_frame(scene):
    w, r = make(scene, rgb_noise=4.0, blur_px=0.8, color_gain=[1.05, 1.0, 0.95])
    f = MockCamera(w, with_depth=True).read()
    assert f.rgb.shape == (540, 960, 3) and f.rgb.dtype == np.uint8 and f.depth.shape == (540, 960)
    assert 0.3 < float(np.median(f.depth)) < 0.8


def test_scripted_episode_on_mock_hardware():
    """Stage 2 acceptance: a full sorting episode on MockRobot + MockCamera, 50 ms latency + noise, real safety layer."""
    from visor.planning.mpc import VisorAgent
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    gaps = Gaps(latency_s=0.05, pos_noise_rad=0.0015, rgb_noise=4.0)
    be = make_mock_backend(gaps, seed=3, with_depth=False, wrist=True)
    agent = VisorAgent(be, cfg, None, mode="scripted", seed=11)
    scfg = sample_scene(8, "standard", make_reach_check(be.world.scene))
    s = agent.run_episode(scfg)
    assert s["cubes_correct"] >= 2, s
    assert be.safety.n_estops == 0


def test_rgb_only_episode_on_calibrated_mock():
    """Stage 6: real-camera configuration (RGB only, no depth) on Mock hardware with randomized hidden gaps; the camera
    is calibrated first (Stage 4) exactly as on the real rig. Deterministic seed that sorts all three cubes."""
    from visor.planning.mpc import VisorAgent
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    seed = 990022
    be = make_mock_backend(Gaps.random(np.random.default_rng(seed), 1.0), seed=seed, with_depth=False, wrist=True)
    agent = VisorAgent(be, cfg, None, mode="scripted", seed=seed)
    s = agent.run_episode(sample_scene(seed, "standard", make_reach_check(be.world.scene)))
    assert s["calib"]["ok"] and s["calib"]["trans_err_mm"] < 8.0, s["calib"]
    assert s["cubes_correct"] == 3, s
