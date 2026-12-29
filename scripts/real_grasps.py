"""Where did the real arm close its jaw relative to the cube, and did it hold? Reads the recordings of real runs (logs/*_real_*).

    python scripts/real_grasps.py                 prints the table, writes results/v5/real_grasps.json

"across": from the middle of the fingers to the cube, at right angles to the closing direction, as the arm believed it at that
moment. The span of ``across`` over the grasps that held gives hw.grasp_aim in config.yaml. Repeated closings at the same place
are left out. Run it again after a new calibration or a change at the gripper; ``--since`` leaves out older runs."""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]


def grasps(since: str = "") -> list[dict]:
    from visor.control.ik import IKSolver
    ik, out = IKSolver(), []
    for p in sorted(glob.glob(str(ROOT / "logs" / "*_real_*" / "telemetry.jsonl"))):
        run = Path(p).parent.name
        if run < since:
            continue
        js = P = None
        prev, wait = "", None
        for line in open(p, encoding="utf-8"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            k = r.get("type")
            if k == "joint_state":
                js = r
                continue
            if k in ("perception", "decision", "marker") and wait is not None and js is not None and js["q_cmd"][5] < 0:
                out.append(row(ik, run, wait, js))       # newer recordings: a decision comes before its move, so the jaw is shut
                wait = None                              # when the next message of the planner arrives
            if k == "perception":
                P = r
            elif k == "decision":
                if r["phase"].startswith("grasp") and P is not None and js is not None and not prev.startswith("release"):
                    wait = dict(P=P, step=r.get("step", 0))
                    if js["q_cmd"][5] < 0:               # older recordings: a decision comes after its move
                        out.append(row(ik, run, wait, js))
                        wait = None
                prev = r["phase"]
    return out


def row(ik, run, w, js) -> dict:
    g, R = ik.fk(np.array(js["q"][:5]))
    c = min((np.array(x["pos"][:2]) for x in w["P"]["cubes"]), key=lambda c: np.linalg.norm(c - g[:2]))
    up = np.array([-R[1, 0], R[0, 0]])
    d = 1000 * (c - g[:2])
    return dict(run=run, step=w["step"], held=bool(js["q"][5] > -0.05), across_mm=round(float(up @ d / np.linalg.norm(up)), 1),
                along_mm=round(float(R[:2, 0] @ d / np.linalg.norm(R[:2, 0])), 1), jaw=round(js["q"][5], 3))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", default="", help="first run to use, e.g. 20261229_04")
    a = ap.parse_args()
    G = grasps(a.since)
    if not G:
        raise SystemExit("No real grasps found.")
    v, h = np.array([g["across_mm"] for g in G]), np.array([g["held"] for g in G])
    s = dict(n=len(G), held=int(h.sum()), held_across_mm=[float(v[h].min()), float(np.median(v[h])), float(v[h].max())] if h.any() else None,
             empty_across_mm=[float(v[~h].min()), float(np.median(v[~h])), float(v[~h].max())] if (~h).any() else None)
    if h.any() and (~h).any():
        s["auc_across"] = round(float(np.mean([(x < y) + 0.5 * (x == y) for x in v[h] for y in v[~h]])), 3)
    for g in sorted(G, key=lambda g: g["across_mm"]):
        print(f"{g['across_mm']:6.1f} mm across  {g['along_mm']:6.1f} along  {'HELD ' if g['held'] else 'empty'}  {g['run']} step {g['step']}")
    print(json.dumps(s))
    (ROOT / "results" / "v5" / "real_grasps.json").write_text(json.dumps(dict(summary=s, grasps=G), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
