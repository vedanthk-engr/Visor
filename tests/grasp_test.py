"""Stage 1 acceptance: scripted grasp lifts a cube >= 8 cm (cube bottom) and holds it 2 s (>= 9/10).

v1 (SO-ARM100) used 10 cm; the SO-101 top-down lift is joint-limited around 9-10 cm near the inner ring, and sorting
needs 7.5 cm carry height (cube bottom 6.25 cm, bin walls 3 cm) - see DECISIONS.md."""
import sys, numpy as np
sys.path.insert(0, ".")
from visor.sim.scene import Scene, JAW_OPEN, JAW_CLOSED
from visor.sim.randomize import sample_scene

def move(sc, q_to, n, jaw):
    q0 = sc.ctrl.copy()
    for k in range(1, n + 1):
        t = k / n; s = t * t * (3 - 2 * t)
        tgt = q0 + s * (np.r_[q_to[:5], jaw] - q0)
        sc.step(tgt)

def trial(sc, seed, simplified):
    cfg = sample_scene(seed, "standard"); sc.reset(cfg)
    i = seed % 3
    p = sc.world_to_base(sc.cube_pos()[i])  # IK works in the base frame
    others = [sc.world_to_base(sc.cube_pos()[j])[:2] for j in range(3) if j != i]
    bins = sc.world_to_base(np.c_[sc.bin_xy(), np.zeros(3)])[:, :2]
    yaw = sc.ik.clear_yaw(p[:2], sc.cube_yaw()[i] - cfg.base[2], bins, others)  # obstacle-aware grasp yaw (as the planner)
    q = sc.joints()
    qa, e1, _ = sc.ik.solve_robust(p + [0, 0, 0.05], yaw, q); move(sc, qa, 30, JAW_OPEN)
    qd, e2, _ = sc.ik.solve_robust(p + [0, 0, 0.0075], yaw, qa); move(sc, qd, 20, JAW_OPEN)
    move(sc, qd, 10, JAW_CLOSED)
    for _ in range(5): sc.step(np.r_[qd[:5], JAW_CLOSED])
    ql, e3, _ = sc.ik.solve_robust(p + [0, 0, 0.112], yaw, qd); move(sc, ql, 25, JAW_CLOSED)
    z0 = sc.cube_pos()[i][2]
    for _ in range(40): sc.step(np.r_[ql[:5], JAW_CLOSED])
    z1 = sc.cube_pos()[i][2]
    ok = z0 - 0.0125 > 0.08 and z1 - 0.0125 > 0.08 and abs(z1 - z0) < 0.005
    print(f"seed {seed} cube {i} ik_err {e1*1000:.1f}/{e2*1000:.1f}/{e3*1000:.1f}mm  z_after_lift {z0:.3f} z_after_2s {z1:.3f} held={sc.held()[i]} -> {'OK' if ok else 'FAIL'}")
    return ok

if __name__ == "__main__":
    simplified = "--simplified" in sys.argv
    sc = Scene(simplified_grasp=simplified)
    n = sum(trial(sc, s, simplified) for s in range(10))
    print(f"GRASP SUCCESS {n}/10 (simplified={simplified})")
