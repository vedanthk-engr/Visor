"""What each use of the wrist camera is worth: switch one off at a time on the validation scenes.

    python scripts/wrist_features.py          # -> results/v4/wrist_features.csv, results/v4/val/feat_<name>.json

Uses the current model set of overhead_wrist (the last row: overhead_only with its own models).
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from round_v4 import SETS, score  # noqa: E402
from validate_v4 import validate  # noqa: E402
from visor.modes import apply_mode  # noqa: E402
from visor.paths import load_config  # noqa: E402

RUNS = [("all_on", "overhead_wrist", []), ("no_fusion", "overhead_wrist", ["wrist.fusion=false"]), ("no_refine", "overhead_wrist", ["wrist.refine=false"]),
        ("no_release_gate", "overhead_wrist", ["wrist.release_gate=false"]), ("no_verify_grasp", "overhead_wrist", ["wrist.verify_grasp=false"]), ("overhead_only", "overhead_only", [])]

def kept(name: str, on: dict, off: dict) -> str:
    """A wrist use stays on if switching it off loses scenes, or at equal scenes costs more contact or time."""
    if name in ("all_on", "overhead_only"):
        return "-"
    if off["success"] != on["success"]:
        return "yes" if off["success"] < on["success"] else "no"
    return "yes" if off["contact"] > on["contact"] or off["time_s"] > on["time_s"] else "no"


if __name__ == "__main__":
    rows, base = [], None
    for name, mode, sets in RUNS:
        s = score(validate(f"feat_{name}", SETS, ["full"], apply_mode(load_config(), mode), "working", None, 10, kvs=sets))
        base = base or s
        k = s["sets"]
        rows.append(dict(run=name, scenes=f"{s['success']}/{s['n']}", general=k["val60"] + k["std14"], disturbance=k["dist"] + k["dist2"], wrist_critical=k["wrist"] + k["wrist2"],
                         cubes=s["cubes"], time_s=s["time_s"], contact=s["contact"], retries=s["retries"], **{c: s["cats"].get(c, 0) for c in ("rim", "cube_on_rim", "misaligned", "near_edge", "cubes_touching", "hand_over", "corner_wrong_bin")},
                         kept=kept(name, base, s)))
        with open("results/v4/wrist_features.csv", "w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        print(json.dumps(rows[-1]), flush=True)
