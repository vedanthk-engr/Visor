"""Where do failed episodes end? python scripts/failures.py results/v3/val/TAG.json [mode]"""
import json
import sys
from collections import Counter

d = json.load(open(sys.argv[1]))
mode = sys.argv[2] if len(sys.argv) > 2 else "full"
tot = Counter()
for r in d["results"]:
    if r["mode"] != mode or r["success"]:
        continue
    e = r.get("end") or {}
    out = []
    for i, ok in enumerate(e.get("gt_sorted", [])):
        if ok:
            continue
        x, y, z = e["cube_rel_bin_mm"][i]
        wrong = any(e["gt_in_bin"][i])
        far = max(abs(x), abs(y))
        c = "in wrong bin" if wrong else "believed sorted" if e["perceived_sorted"][i] else \
            "on/over own rim" if far < 60 and z > 20 else "beside own bin" if far < 62 else \
            "raised (rim/stack)" if z > 18 else "on table"
        tot[c] += 1
        out.append(f"c{i}:{c} d=({x:.0f},{y:.0f},{z:.0f}) err {e['perceived_err_mm'][i]}")
    k = Counter(h["kind"] for h in r["history"])
    print(f"{r['set']} {r['seed']} {r['condition'][:9]:9s} {r.get('disturb') or '':15s} steps {r['plan_steps']} t {r['sim_time_s']:.0f} "
          f"{'ERR ' + r['error'][:80] if r.get('error') else ''}{out} {dict(k.most_common(6))}")
print(tot)
