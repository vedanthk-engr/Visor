"""Stage 7 acceptance: wiggle calibration median translation error < 5 mm, yaw < 2 deg."""
import sys, math, numpy as np, mujoco
sys.path.insert(0, ".")
from visor.sim.scene import Scene, make_reach_check
from visor.sim.randomize import sample_scene, NOMINAL_BASE
from visor.control.primitives import ChunkBuilder, PARK_Q
from visor.control.safety import SafetyFilter
from visor.perception.state_estimator import StateEstimator
from visor.perception.wiggle_calib import run_wiggle

sc = Scene(); sc.want_depth = True; chk = make_reach_check(sc); cb = ChunkBuilder(sc.ik); sf = SafetyFilter(sc.ik)
te, ye = [], []
for k in range(10):
    cond = "base_relocation" if k < 6 else "combined"
    cfg = sample_scene(700000 + k, cond, chk); sc.reset(cfg)
    sc.d.qpos[:6] = PARK_Q; sc.ctrl = PARK_Q.copy(); sc.d.ctrl[:] = PARK_Q; mujoco.mj_forward(sc.m, sc.d)
    se = StateEstimator(sc.camera_params(), NOMINAL_BASE)
    r = run_wiggle(sc, se, sf, cb)
    t = np.hypot(r["base"][0] - cfg.base[0], r["base"][1] - cfg.base[1]); y = abs(math.degrees(r["base"][2] - cfg.base[2]))
    te.append(t); ye.append(y)
    print(f"{cond:16s} true {np.round(cfg.base,4)} est {np.round(r['base'],4)} err {t*1000:.2f} mm {y:.2f} deg  n={r['n']} rms {r['rms']*1000:.2f}mm estops {sf.counts['estop']}")
print(f"median trans {np.median(te)*1000:.2f} mm, median yaw {np.median(ye):.2f} deg ->", "PASS" if np.median(te) < 0.005 and np.median(ye) < 2 else "FAIL")
