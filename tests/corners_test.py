"""Stage 2 acceptance: reach 4 workspace corners (hover height) and return home, no limit violations."""
import sys, math, numpy as np
sys.path.insert(0, ".")
from visor.sim.scene import Scene
from visor.sim.randomize import sample_scene
from visor.control.primitives import ChunkBuilder, PARK_Q, HOVER_Z, JAW_OPEN
from visor.control.safety import SafetyFilter

sc = Scene(); sc.reset(sample_scene(1, "standard"))
sc.d.qpos[:6] = PARK_Q; sc.ctrl = PARK_Q.copy(); sc.d.ctrl[:] = PARK_Q
import mujoco; mujoco.mj_forward(sc.m, sc.d)
cb = ChunkBuilder(sc.ik); sf = SafetyFilter(sc.ik)
corners = [(0.15, -70), (0.25, -70), (0.25, 70), (0.15, 70)]
ok_all = True
def run_to(goal_fn, label, tol=0.004, max_chunks=12):
    for _ in range(max_chunks):
        q = sc.joints(); chunk = goal_fn(q)
        for t in chunk:
            safe, ev = sf.filter(sc.ctrl, t); sc.step(safe)
    return sc.joints()
for r, ph in corners:
    phr = math.radians(ph); tgt = np.array([r * math.sin(phr), -r * math.cos(phr), HOVER_Z])
    yaw = sc.ik.natural_yaw(tgt[:2])
    run_to(lambda q: cb.goto(q, tgt, yaw, JAW_OPEN), f"corner {r},{ph}")
    p_b = sc.world_to_base(sc.grasp_pos())
    err = np.linalg.norm(p_b - tgt)
    print(f"corner r={r} phi={ph}: reached err={err*1000:.1f} mm")
    ok_all &= err < 0.01
run_to(lambda q: cb.home(q), "home")
herr = np.max(np.abs(sc.joints()[:5] - PARK_Q[:5]))
print(f"home joint err {herr:.3f} rad; safety counts {sf.counts}; collisions {sc.events['collision']}")
lim_ok = sf.counts["estop"] == 0
print("PASS" if ok_all and herr < 0.05 and lim_ok else "FAIL")
