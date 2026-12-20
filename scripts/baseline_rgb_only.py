"""Stage 0: the frozen v3 system on the 60-scene validation set, once with camera depth (as v3 was tested) and once with
colour pictures only (what the real webcam delivers). -> results/v4/baseline_rgb_only.json"""
import json
import os
import sys
import time
from pathlib import Path

os.environ["VISOR_PROFILE"] = "v3"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from validate_v3 import CONDS, agg, jobs_for  # noqa: E402
from visor.eval.run_eval import run_jobs  # noqa: E402

if __name__ == "__main__":
    os.environ["VISOR_QUIET"] = "1"
    out = dict(system="checkpoints/frozen/v3 (oc96_r0)", scenes="990000+ (60)")
    for name, depth in (("depth", True), ("rgb_only", False)):
        for mode in ("full", "scripted"):
            cfg = yaml.safe_load(open("checkpoints/frozen/v3/config.yaml", encoding="utf-8"))
            cfg["camera_mode"] = "overhead_only"
            cfg["upgrades"]["touch_ckpt"] = "checkpoints/frozen/v3/touch.pt"
            cfg["perception"] = dict(depth=depth)
            run = time.strftime("%Y%m%d_%H%M%S") + f"_v4base_{name}_{mode}"
            J = [dict(j, mode=mode, wm="default", run_id=run, tag=name, episode_id=k) for k, j in enumerate(jobs_for("val60"))]
            R = run_jobs(J, cfg, dict(default="checkpoints/frozen/v3/visor_wm.pt"), 10)
            e = [x for r in R for x in (r.get("end") or {}).get("perceived_err_mm", [])]
            out[f"{name}_{mode}"] = dict(agg(R), per_condition={c: agg([r for r in R if r["condition"] == c])["success"] for c in CONDS},
                                         final_position_error_mm=dict(mean=float(np.mean(e)), median=float(np.median(e)), p95=float(np.percentile(e, 95))),
                                         errors=[r["error"] for r in R if r.get("error")], run_id=run)
            print(name, mode, {k: out[f"{name}_{mode}"][k] for k in ("success", "cubes", "time_s", "stalls", "per_condition", "final_position_error_mm", "errors")}, flush=True)
            Path("results/v4/baseline_rgb_only.json").write_text(json.dumps(out, indent=1))
