"""Counterfactual training data with the webcam perception of one camera mode (v4).

    python scripts/collect_v4.py --camera-mode overhead_wrist --round 0 --n 600 [--pack working]

Seeds 500000 + 10000 * round: both modes see the same scenes. Besides the executed action, every decision tries ``k``
candidates of the planner and ``bump`` candidates bent towards walls, cubes and the table (collision examples).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visor.data.branch import collect  # noqa: E402
from visor.modes import add_mode_arg, apply_mode, find_pack  # noqa: E402
from visor.paths import load_config  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    add_mode_arg(ap)
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--bump", type=int, default=3)
    ap.add_argument("--full", type=float, default=0.5)
    ap.add_argument("--eps", type=float, default=0.15)
    ap.add_argument("--pack", default="working")
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    cfg = apply_mode(load_config(), a.camera_mode)
    p = find_pack(cfg, None, a.pack)
    collect(p.config(cfg), a.n, f"data/v4/{p.mode}/r{a.round}", 500000 + 10000 * a.round, p.wm, a.full, a.k, a.eps, a.workers, a.bump)
