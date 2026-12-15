"""Train / evaluate v3 world models on identical data (run with .venv_gpu for CUDA).

    .venv_gpu/Scripts/python scripts/train_v3.py --dirs data/v3/branch_r0 --kinds flat256 flat512 oc96 oc128 --tag r0
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import yaml  # noqa: E402

from visor.models.ensemble import WorldModelEnsemble  # noqa: E402
from visor.train.train_v3 import evaluate, load_branch, surprise_weights, train  # noqa: E402

KINDS = {"flat256": ("flat_mlp", dict(flat_hidden=256)), "flat512": ("flat_mlp", dict(flat_hidden=512)),
         "oc96": ("object_centric", dict(oc_dim=96, oc_layers=2)), "oc128": ("object_centric", dict(oc_dim=128, oc_layers=3))}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", default=["data/v3/branch_r0"])
    ap.add_argument("--kinds", nargs="+", default=list(KINDS))
    ap.add_argument("--tag", default="r0")
    ap.add_argument("--minutes", type=float, default=3.0, help="wall-clock budget per member")
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--replay_from", default=None, help="checkpoint whose errors weight the samples (upgrade H)")
    ap.add_argument("--no_perc", action="store_true", help="without observation age / visibility inputs (upgrade G off)")
    ap.add_argument("--eval", nargs="*", default=[], help="only evaluate these checkpoints")
    a = ap.parse_args()
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    t = time.time()
    D = load_branch(a.dirs)
    print({s: len(d["X"]) for s, d in D.items()}, "decisions", {s: len(set(d["g"])) for s, d in D.items()},
          f"event rates {D['train']['E'].mean(0).round(3)} ({time.time() - t:.0f}s)", flush=True)
    out = Path("results/v3/wm_eval")
    out.mkdir(parents=True, exist_ok=True)

    def report(name, ens, extra=None):
        r = dict(name=name, data=a.dirs, checkpoint_id=ens.checkpoint_id, val=evaluate(ens, D["val"], {}),
                 test=evaluate(ens, D["test"], {}), **(extra or {}))
        (out / f"{name}.json").write_text(json.dumps(r, indent=1))
        v = r["val"]
        print(f"{name}: H8 {v['H8']['moving_mm']:.1f} H16 {v['H16']['moving_mm']:.1f} mm (median {v['H16']['moving_median_mm']:.1f}) "
              f"auroc {({k: round(x, 3) if x else x for k, x in v['auroc'].items()})} rho {v['rho_uncertainty_error']:.2f} "
              f"rank best {v['ranking']['picks_best']:.2f} regret {v['ranking']['regret']:.3f} (random {v['ranking']['random_regret']:.3f})",
              flush=True)
    for c in a.eval:
        report(f"{Path(c).stem}_on_{a.tag}", WorldModelEnsemble.load(c))
    if a.eval:
        sys.exit()
    w = surprise_weights(WorldModelEnsemble.load(a.replay_from), D["train"]) if a.replay_from else None
    for k in a.kinds:
        kind, over = KINDS[k]
        mcfg = dict(cfg["model"], **over, perc_feats=not a.no_perc, input_noise=0.002)
        ens = train(kind, mcfg, D, a.members, a.minutes, weights=w)
        name = f"{k}_{a.tag}"
        ens.save(f"checkpoints/v3/{name}.pt")
        report(name, WorldModelEnsemble.load(f"checkpoints/v3/{name}.pt"),
               dict(train_seconds=ens.info["train_seconds"], best_epochs=[m["best_epoch"] for m in ens.info["members"]]))
