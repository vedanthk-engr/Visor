"""Stage 5: system identification.

    python scripts/sysid.py                 # Mock hardware with hidden randomized gaps: excite, fit, check recovery
    python scripts/sysid.py --real          # real arm (typed confirmation, slow, through the safety layer)

Writes calib/[mock/]sysid.yaml (the fitted actuator scales, latency, backlash: the twin/training randomization
centre) and results/v2/sysid_<backend>.json (tracking error before/after on HELD-OUT excitation, and on Mock the
recovered vs hidden parameters).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visor.paths import load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--mock_seed", type=int, default=3)
    ap.add_argument("--joints", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--iters", type=int, default=160)
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    from visor.control.ik import IKSolver
    from visor.hw.mock_world import Gaps, MockWorld
    from visor.robot_spec import SPEC
    from visor.sim.randomize import sample_scene
    from visor.sim.scene import Scene, make_reach_check
    from visor.sysid.fit import _params_to_gaps, excitation, fit_joint, run_on_backend, simulate, tracking_rms

    if a.real:
        from scripts.run_real import confirm
        confirm("MOVE", "System identification: each arm joint makes small steps and a slow chirp (+/- 0.1 rad) "
                "around the work pose, slow speed, through the safety layer. Clear the workspace.")
        from visor.hw.calibrate import load_camera
        from visor.hw.factory import make_real_backend
        be = make_real_backend(cfg, load_camera(Path(cfg["hw"]["calib_dir"])) or {}, slow=True)
        be.safety.connect()
        hidden, out_dir, tag = None, Path(cfg["hw"]["calib_dir"]), "real"
    else:
        from visor.hw.factory import make_mock_backend
        hidden = Gaps.random(np.random.default_rng(a.mock_seed), level=1.0)
        be = make_mock_backend(hidden, seed=a.mock_seed, with_depth=False, cam_params="nominal")
        scfg0 = sample_scene(a.mock_seed, "standard", make_reach_check(be.world.scene))
        be.reset_episode(scfg0, SPEC.park_q)
        out_dir, tag = Path(cfg["hw"]["calib_dir"]) / "mock", "mock"
    ik = IKSolver()
    q0 = np.r_[ik.solve_robust(np.array([0.0, -0.19, 0.10]), 0.0, None)[0], SPEC.jaw_open]
    t0 = time.time()
    try:
        qs = be.joints()
        for k in range(1, 61):                         # move to the work pose and settle
            be.step(qs + (q0 - qs) * min(1.0, k / 40))
        logs, held_out = {}, {}
        for j in a.joints:
            logs[j] = run_on_backend(be, excitation(q0, j, seed=0))
            held_out[j] = run_on_backend(be, excitation(q0, j, amp=None, seed=1))
    finally:
        if a.real:
            be.safety.stop(True, "sysid done")
    twin = MockWorld(Gaps(), Scene(), seed=0)
    scfg = sample_scene(0, "standard", make_reach_check(twin.scene))
    fitted = Gaps()
    fitted.pos_noise_rad = fitted.rgb_noise = fitted.blur_px = 0.0
    per_joint, lat, bl = {}, [], []
    for j in a.joints:
        g, before, after = fit_joint(twin, scfg, logs[j], logs[j]["meas"][0], j, a.iters, base=fitted)
        for name in ("kp_scale", "damping_scale", "friction_scale", "armature_scale"):
            v = list(getattr(fitted, name))
            v[j] = getattr(g, name)[j]
            setattr(fitted, name, v)
        lat.append(g.latency_s)
        bl.append(g.backlash_rad)
        per_joint[j] = dict(fit_rms_before_mrad=1000 * before, fit_rms_after_mrad=1000 * after)
        print(f"joint {j}: fit RMS {1000 * before:.2f} -> {1000 * after:.2f} mrad", flush=True)
    fitted.latency_s, fitted.backlash_rad = float(np.median(lat)), float(np.median(bl))
    nominal = Gaps()
    nominal.pos_noise_rad = nominal.rgb_noise = nominal.blur_px = 0.0
    tot_b, tot_a = [], []
    for j in a.joints:
        L = held_out[j]
        q_start = L["meas"][0]
        b = tracking_rms(simulate(twin, scfg, nominal, q_start, L["sent"]), L["meas"], j)
        f = tracking_rms(simulate(twin, scfg, fitted, q_start, L["sent"]), L["meas"], j)
        per_joint[j].update(heldout_rms_nominal_mrad=1000 * b, heldout_rms_fitted_mrad=1000 * f)
        tot_b.append(b)
        tot_a.append(f)
    red = 1 - np.mean(tot_a) / np.mean(tot_b)
    res = dict(backend=tag, seconds=round(time.time() - t0, 1), joints=a.joints, per_joint=per_joint,
               heldout_rms_nominal_mrad=1000 * float(np.mean(tot_b)), heldout_rms_fitted_mrad=1000 * float(np.mean(tot_a)),
               tracking_error_reduction=float(red), acceptance_50pct=bool(red >= 0.5),
               fitted=dict(kp_scale=fitted.kp_scale, damping_scale=fitted.damping_scale,
                           friction_scale=fitted.friction_scale, armature_scale=fitted.armature_scale,
                           latency_s=fitted.latency_s, backlash_rad=fitted.backlash_rad))
    if hidden is not None:
        res["hidden"] = dict(kp_scale=hidden.kp_scale, damping_scale=hidden.damping_scale,
                             friction_scale=hidden.friction_scale, armature_scale=hidden.armature_scale,
                             latency_s=hidden.latency_s, backlash_rad=hidden.backlash_rad)
        res["recovery_abs_err"] = {k: [round(abs(f - h), 3) for f, h in zip(res["fitted"][k], res["hidden"][k])]
                                   for k in ("kp_scale", "damping_scale", "friction_scale", "armature_scale")}
        res["recovery_abs_err"].update(latency_ms=1000 * abs(fitted.latency_s - hidden.latency_s),
                                       backlash_mrad=1000 * abs(fitted.backlash_rad - hidden.backlash_rad))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sysid.yaml").write_text(yaml.safe_dump(dict(res["fitted"], backend=tag, time=time.strftime("%F %T"))))
    Path("results/v2").mkdir(parents=True, exist_ok=True)
    Path(f"results/v2/sysid_{tag}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "per_joint"}, indent=1))


if __name__ == "__main__":
    main()
