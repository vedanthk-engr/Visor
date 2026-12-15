"""Counterfactual branching data: python scripts/collect_v3.py --round 0 --n 700 [--ckpt ...] (seeds 300000 + 10000 r)"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visor.data.branch import collect  # noqa: E402
from visor.paths import load_config, paths  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--n", type=int, default=700)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--full", type=float, default=0.5)
    ap.add_argument("--eps", type=float, default=0.15)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    cfg = load_config()
    P = paths(cfg)
    collect(cfg, a.n, str(P["data"] / f"branch_r{a.round}"), 300000 + 10000 * a.round,
            a.ckpt or str(P["checkpoints"] / "default.pt"), a.full, a.k, a.eps, a.workers)
