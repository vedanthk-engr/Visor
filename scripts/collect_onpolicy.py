"""DAgger-style on-policy data: python scripts/collect_onpolicy.py --n 100"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import yaml
from visor.data.onpolicy import collect_on_policy

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=100); ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--ckpt", default="checkpoints/default.pt"); ap.add_argument("--eps", type=float, default=0.2)
    a = ap.parse_args()
    cfg = yaml.safe_load(open("config.yaml"))
    m = collect_on_policy(cfg, a.ckpt, a.n, eps=a.eps, workers=a.workers)
    ok = sum(1 for x in m if x.get("success"))
    print(f"on-policy episodes: {len(m)}, planner success {ok}/{len(m)}")
