"""Per-condition planning latency of the frozen v4 test, DERIVED from its stored per-decision logs (results/v4/eval_raw.json).

    python scripts/derive_v4_latency.py   ->  results/v5/derived/v4_latency_per_condition.{json,md}

results/v4/ is read, never changed. Caveat printed into the output: v4's test ran in a 10-worker pool, so these times are
inflated against single-process planning (v4's own single-process figure: 42 / 43 ms mean, results/v4/perf/MODES.md).
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
d = json.loads((ROOT / "results/v4/eval_raw.json").read_text())
G = defaultdict(list)
for r in d["results"]:
    if r.get("mode") != "full":
        continue
    lat = [h["latency_ms"] for h in r.get("history", []) if h.get("latency_ms")]
    G[(r["suite"], r["variant"], r["condition"])] += lat
    G[(r["suite"], r["variant"], "all")] += lat
out = {}
for (s, v, c), L in sorted(G.items()):
    a = np.asarray(L)
    out.setdefault(s, {}).setdefault(v, {})[c] = dict(mean=round(float(a.mean()), 1), p95=round(float(np.percentile(a, 95)), 1),
                                                     max=round(float(a.max()), 1), n=len(a))
note = ("DERIVED from results/v4/eval_raw.json (per-decision latency_ms in each episode history). The v4 test ran in a 10-worker "
        "pool: these are pool times, not single-process planning latency (v4 single-process: 42/43 ms mean, results/v4/perf/MODES.md).")
dst = ROOT / "results/v5/derived"
dst.mkdir(parents=True, exist_ok=True)
(dst / "v4_latency_per_condition.json").write_text(json.dumps(dict(note=note, source="results/v4/eval_raw.json", table=out), indent=1))
L = ["# v4 test: planning latency per condition (derived)", "", note, "", "| Suite | System | Condition | Mean | p95 | Max | Decisions |", "|---|---|---|---|---|---|---|"]
for s, V in out.items():
    for v, C in V.items():
        for c, x in C.items():
            L.append(f"| {s} | {v} | {c} | {x['mean']} ms | {x['p95']} ms | {x['max']} ms | {x['n']} |")
(dst / "v4_latency_per_condition.md").write_text("\n".join(L) + "\n")
print(dst / "v4_latency_per_condition.md")
