"""Collect the Stage 0 baseline (v4 frozen, both camera modes, v5 validation protocols) into results/v5/baseline.json.

    python scripts/validate_v5.py --tag baseline_v4_<mode> --camera-mode <mode> --pack v4 --sets official mixed --modes full scripted
    python scripts/make_baseline_v5.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
out = dict(note="v4 frozen packs + frozen v4 config on the v5 validation scenes (seed base 1050000). Latency here comes from "
                "10 parallel workers and is NOT planning latency; see results/v5/perf for single-process numbers.", modes={})
for m in ("overhead_wrist", "overhead_only"):
    d = json.loads((ROOT / f"results/v5/val/baseline_v4_{m}.json").read_text())
    out["modes"][m] = dict(ckpt_sha=d["ckpt_sha"], run_id=d["run_id"], tables=d["tables"])
(ROOT / "results/v5/baseline.json").write_text(json.dumps(out, indent=1))
print("results/v5/baseline.json")
