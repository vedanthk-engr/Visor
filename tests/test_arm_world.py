"""Source "arm": the measured joints move the twin, virtual cubes react to it, planner targets go nowhere."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visor.control.primitives import PARK_Q  # noqa: E402
from visor.hw.robot import RobotState  # noqa: E402
from visor.paths import load_config  # noqa: E402
from visor.runtime.world_proc import World  # noqa: E402
from visor.sim.randomize import sample_scene  # noqa: E402
from visor.sim.scene import Scene, make_reach_check  # noqa: E402


def arm_world(scfg):
    w = World(lambda m: None)
    w.reader = SimpleNamespace(state=None, close=lambda: None)       # stands in for the bus reader
    w.configure("arm", 0, None)
    w.reset(scfg, PARK_Q)
    return w


def put(w, q):
    q = np.asarray(q, float)
    z = np.zeros(6)
    w.reader.state = RobotState(t=0, q=q.copy(), qd=z, q_cmd=q.copy(), load=z, current=z, temperature=z + 30, voltage=z + 12)


def test_targets_are_dropped_and_the_measured_pose_is_followed():
    w = arm_world(sample_scene(1300000, "standard"))
    q = np.asarray(PARK_Q, float) + [0.4, 0.2, -0.2, 0.1, 0.3, 0]
    put(w, q)
    w.advance(50)
    assert np.abs(w.scene.joints()[:5] - PARK_Q[:5]).max() < 0.05        # parked until the first decision
    w.command(np.asarray(PARK_Q) - 0.5)                                  # any target: starts following, is not executed
    w.advance(500)
    assert np.abs(w.scene.joints()[:5] - q[:5]).max() < 0.005
    np.testing.assert_array_equal(w.robot_state().q, q)
    assert not hasattr(w.reader, "send_joint_targets")


def test_moving_the_real_arm_can_sort_virtual_cubes():
    """Replays the joint angles of a sorting episode as if a person had moved the arm that way."""
    from visor.planning.mpc import VisorAgent
    sc = Scene()
    scfg = sample_scene(1300000, "standard", make_reach_check(sc))
    agent, path = VisorAgent(sc, load_config("config.yaml"), None, mode="scripted", gt_state=True), []
    agent.on_control_step = lambda a: path.append(np.r_[a.sc.joints()[:5], a.sc.ctrl[5]])   # a real jaw closes on air
    s = agent.run_episode(scfg)
    assert s["cubes_correct"] == 3
    w = arm_world(scfg)
    w.command(PARK_Q)
    held = 0
    P, t = np.array(path), np.arange(0, len(path) - 1, 0.4)              # 20 Hz recording -> 50 Hz bus reader
    for x in t:
        put(w, [np.interp(x, np.arange(len(P)), P[:, j]) for j in range(6)])
        w.advance(10)
        held += bool(w.scene.held().any())
    assert np.isfinite(w.scene.d.qpos).all()
    print("held periods", held, "sorted", w.scene.sorted_mask())
    assert held > 20 and w.scene.sorted_mask().sum() >= 2


def test_camera_on_the_other_face_and_back():
    import mujoco
    sc = Scene()
    keep = {k: np.array(getattr(sc.m, k)) for k in ("mesh_vert", "mesh_normal", "mesh_face", "body_pos", "body_quat", "geom_aabb", "mesh_polyvert")}

    def look():
        sc.d.qpos[:6] = np.radians([0, 0, 0, 0, 0, 50])             # zero pose: moving jaw on top, gripper straight ahead
        mujoco.mj_forward(sc.m, sc.d)
        c, g = sc.m.camera("wrist_cam").id, sc.d.site_xpos[sc.site_grasp]
        j = sc.m.joint("wrist_roll").id
        tool = g - sc.d.xanchor[j]
        right = np.cross(tool / np.linalg.norm(tool), [0, 0, 1])
        assert sc.d.xipos[sc.moving_jaw_bid][2] > g[2] - 0.02       # the jaws never change sides
        view = -sc.d.cam_xmat[c].reshape(3, 3)[:, 2]
        assert np.linalg.det(sc.d.cam_xmat[c].reshape(3, 3)) > 0.99
        return (sc.d.cam_xpos[c] - g) @ right, view @ right, view @ tool, sc.observe_wrist().astype(float)
    x0, v0, f0, p0 = look()
    sc.set_camera_side(True)
    x1, v1, f1, p1 = look()
    assert x0 > 0.04 and x1 < -0.04 and abs(x0 + x1) < 0.002 and abs(v0 + v1) < 0.02 and f1 > 0 and abs(f0 - f1) < 0.02
    assert np.abs(p0 - p1).mean() > 1                                # another point of view
    sc.set_camera_side(False)
    for k, v in keep.items():
        np.testing.assert_allclose(getattr(sc.m, k), v, atol=1e-6, err_msg=k)
