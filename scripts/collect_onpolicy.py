"""DAgger-style on-policy data: python scripts/collect_onpolicy.py --n 120 [--round 1] [--config config.yaml]"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visor.data.onpolicy import collect_on_policy
from visor.paths import load_config, paths

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=100); ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--ckpt", default=None); ap.add_argument("--eps", type=float, default=0.2)
    ap.add_argument("--config", default="config.yaml"); ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config); P = paths(cfg)
    ckpt = a.ckpt or str(P["checkpoints"] / "default.pt")
    out = a.out or str(P["data"] / ("episodes_onpolicy" if a.round == 1 else f"episodes_onpolicy_r{a.round}"))
    # training-range seeds (< 300000): round k uses 200000 + 10000 * (k - 1)
    m = collect_on_policy(cfg, ckpt, a.n, out_dir=out, seed0=200000 + 10000 * (a.round - 1), eps=a.eps, workers=a.workers)
    ok = sum(1 for x in m if x.get("success"))
    print(f"on-policy episodes: {len(m)} -> {out}, planner success {ok}/{len(m)}")
