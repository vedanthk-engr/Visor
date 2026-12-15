"""results/v3/upgrades_v3.csv from the on/off validation runs (84 validation scenes each: val60 + dist, same seeds).

    python scripts/upgrades_table_v3.py

Every row changes one switch against the base run (results/v3/val/up_base.json). "value" switches something on; all the
others switch something off. p_value: exact McNemar test on the scenes where only one of the two runs fully sorted.
"""
from __future__ import annotations

import csv
import json
from math import comb
from pathlib import Path

V = Path("results/v3/val")
ROWS = [("no_expert", "P1 expert-prior proposals"), ("no_prior", "P1 score prior for the expert (0.5 -> 0)"),
        ("no_touch", "A touch classifier"), ("no_conformal", "E per-phase conformal surprise limits"),
        ("no_stall", "C stall detector + penalty"), ("no_switch", "stalled cube put aside / contact relaxation"),
        ("no_unjam", "un-jam reflex"), ("no_early", "early look"), ("value", "P5 value head (switched ON)")]


def load(tag: str) -> dict:
    d = json.loads((V / f"up_{tag}.json").read_text())
    rs = d["results"]
    tot = lambda k: sum(s["full"][k] for s in d["summary"].values())  # noqa: E731
    n = tot("n")
    return dict(ok=[bool(r["success"]) for r in rs], n=n, success=tot("success"), cubes=tot("cubes"),
                collisions=tot("collisions"), stalls=tot("stalls"), estops=tot("estops"),
                dist=d["summary"]["dist"]["full"]["success"], over=d["overrides"],
                time=sum(s["full"]["time_s"] * s["full"]["n"] for s in d["summary"].values()) / n)


def row(tag: str, what: str, x: dict, b: dict) -> dict:
    up, down = (sum(p and not q for p, q in zip(s, t)) for s, t in ((x["ok"], b["ok"]), (b["ok"], x["ok"])))
    m = up + down
    p = min(1.0, 2 * sum(comb(m, i) for i in range(min(up, down) + 1)) / 2 ** m) if m else 1.0
    return dict(run=tag, upgrade=what, change=" ".join(x["over"]), scenes=f"{x['success']}/{x['n']}",
                disturbance_scenes=f"{x['dist']}/24", cubes=f"{x['cubes']}/{3 * x['n']}", collision_steps=x["collisions"],
                mean_time_s=round(x["time"], 1), stalls=x["stalls"], estops=x["estops"],
                only_this_run_sorted=up, only_base_sorted=down, p_value=round(p, 3))


def main() -> None:
    b = load("base")
    rows = [row("base", "v3 configuration", b, b)] + [row(t, w, load(t), b) for t, w in ROWS]
    with open("results/v3/upgrades_v3.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(" | ".join(str(v) for k, v in r.items() if k != "upgrade"))


if __name__ == "__main__":
    main()
