"""Collect scripted-expert demonstrations: python scripts/collect_data.py [--n 300] [--out data/episodes]"""
import argparse, json, sys, time
from collections import Counter, defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import yaml
from visor.data.collect import collect
from visor.paths import load_config, paths

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    a.out = a.out or str(paths(cfg)["data"] / "episodes")
    n = a.n or cfg["data"]["n_episodes"]
    t0 = time.time()
    metas = collect(cfg, n, a.out, a.workers, seed0=a.seed0)
    metas = [m for m in metas if not m.get("error")]
    metas.sort(key=lambda m: m["file"] if "file" in m else str(m["seed"]))
    by = defaultdict(list)
    for m in metas: by[m["condition"]].append(m)
    print(f"\n{len(metas)} episodes in {time.time()-t0:.0f}s")
    inj = Counter(); att = 0; expl = 0
    for m in metas:
        inj.update(m["expert_stats"]["injected"]); att += m["expert_stats"]["grasp_attempts"]; expl += m["expert_stats"]["explore"]
    for c, ms in by.items():
        print(f"  {c:16s} n={len(ms):3d} expert success {sum(x['success'] for x in ms)}/{len(ms)}  mean steps {sum(x['steps'] for x in ms)/len(ms):.0f}")
    tot = sum(m["success"] for m in metas)
    print(f"  expert full-sort success {tot}/{len(metas)} = {tot/len(metas):.1%}; grasp attempts {att}; injected failures {dict(inj)} "
          f"({sum(inj.values())/max(att,1):.1%} of attempts); exploration chunks {expl}")
    json.dump(metas, open(Path(a.out) / "collection_summary.json", "w"), indent=1)

if __name__ == "__main__":
    main()
