"""Where do the arm's contacts come from? (v5 Stage 3) Reads validation runs (rows with ``contact_kind``) and tables
contact steps by kind (arm part - object), by condition and by the decision kind that was executing.

    python scripts/contact_analysis.py results/v5/val/s2_on_overhead_wrist.json results/v5/val/s2_on_overhead_only.json
Writes results/v5/perf/contacts.md (+ .json).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="results/v5/perf/contacts")
    a = ap.parse_args()
    res, md = {}, ["# Contacts on validation (v5 Stage 3)", "",
                   "One count = one control step (50 ms) in which an arm part touched something it should not "
                   "(any non-finger link, or a finger on a bin wall). Collision = >= 10 N or a non-finger link (taxonomy).", ""]
    for p in a.runs:
        d = json.loads(Path(p).read_text())
        rows = [r for r in d["rows"] if r.get("arm", r.get("mode")) == "full"]
        if not any("contact_kind" in r for r in rows):
            md.append(f"`{p}`: no contact_kind recorded (run older than Stage 3)")
            continue
        kind, kind_coll, cond, force = Counter(), Counter(), defaultdict(Counter), defaultdict(list)
        eps = Counter()
        for r in rows:
            seen = set()
            for k, f, ln in zip(r.get("contact_kind", []), r.get("contact_forces", []), r.get("contact_link", [])):
                kind[k] += 1
                force[k].append(f)
                if f >= 10 or ln:
                    kind_coll[k] += 1
                cond[r["condition"]][k] += 1
                seen.add(k)
            for k in seen:
                eps[k] += 1
        n = len(rows)
        res[d.get("tag", p)] = dict(episodes=n, steps=dict(kind), collision_steps=dict(kind_coll), episodes_with=dict(eps),
                                    per_condition={c: dict(v) for c, v in cond.items()})
        md += [f"## {d.get('tag', p)} ({d.get('camera_mode')}, {n} episodes)", "",
               "| Contact (arm part - object) | Steps | Of them collisions | Episodes | Median force |", "|---|---|---|---|---|"]
        for k, v in kind.most_common():
            fs = sorted(force[k])
            md.append(f"| {k} | {v} | {kind_coll[k]} | {eps[k]} | {fs[len(fs) // 2]:.1f} N |")
        md += ["", "| Condition | " + " | ".join(k for k, _ in kind.most_common(6)) + " |", "|---" * (1 + min(6, len(kind))) + "|"]
        for c, v in sorted(cond.items()):
            md.append(f"| {c} | " + " | ".join(str(v.get(k, 0)) for k, _ in kind.most_common(6)) + " |")
        md.append("")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".json").write_text(json.dumps(res, indent=1))
    Path(a.out + ".md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
