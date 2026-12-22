"""Collisions and sorts per validation run (results/v5/val/<tag>.json), side by side.

    python scripts/collision_compare.py s2_on_overhead_only s3_veto0.3_overhead_only ...
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

VAL = Path(__file__).resolve().parents[1] / "results" / "v5" / "val"


def summary(tag: str) -> dict:
    d = json.loads((VAL / f"{tag}.json").read_text())
    out = dict(tag=tag, mode=d.get("camera_mode"), blocks={})
    for proto, t in d["tables"].items():
        for name, b in t["full"]["blocks"].items():
            out["blocks"][f"{proto}/{name}"] = dict(n=b["n"], success=b["success"], cubes=b["cubes"], collision=b["collision"],
                                                    light=b["contact_light"], errors=b.get("errors", 0))
    bl = out["blocks"].values()
    out["total"] = dict(n=sum(b["n"] for b in bl), success=sum(b["success"] for b in bl), cubes=sum(b["cubes"] for b in bl),
                        collision=sum(b["collision"] for b in bl), light=sum(b["light"] for b in bl))
    return out


def main(tags: list[str]) -> None:
    rows = [summary(t) for t in tags]
    keys = sorted({k for r in rows for k in r["blocks"]})
    print(f"{'block':22s}" + "".join(f"{r['tag'][:26]:>28s}" for r in rows))
    for k in keys + ["TOTAL"]:
        cells = []
        for r in rows:
            b = r["total"] if k == "TOTAL" else r["blocks"].get(k)
            cells.append("-" if not b else f"{b['success']}/{b['n']} sorted, {b['collision']} coll")
        print(f"{k:22s}" + "".join(f"{c:>28s}" for c in cells))


if __name__ == "__main__":
    main(sys.argv[1:])
