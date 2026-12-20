"""Train the world models of one camera mode on its own webcam data (run with .venv_gpu for CUDA).

    .venv_gpu/Scripts/python scripts/train_v4.py --camera-mode overhead_wrist --name r0w --dirs data/v4/overhead_wrist/r0
        [--no-wrist] [--replay-from CKPT] [--minutes 3] [--eval CKPT ...]

overhead_wrist models take 57 values (36 state, observation age and visibility, and per cube: seen by the wrist camera,
held according to the picture, offset from the jaw axis, uncertainty of the fused position); overhead_only models take the
first 42. Writes checkpoints/v4/cand/<mode>_<name>.pt and results/v4/wm_eval/<mode>_<name>.json. Candidates become part of
a mode's model set only through scripts/round_v4.py, i.e. after validation.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import yaml  # noqa: E402

from visor.data.dataset import STATE_DIM, extra_feats  # noqa: E402
from visor.models.ensemble import WorldModelEnsemble, build_model  # noqa: E402,F401
from visor.train.train_v3 import evaluate, load_branch, surprise_weights, train  # noqa: E402

KINDS = {"flat256": ("flat_mlp", dict(flat_hidden=256)), "oc64": ("object_centric", dict(oc_dim=64, oc_layers=2)),
         "oc96": ("object_centric", dict(oc_dim=96, oc_layers=2)), "oc128": ("object_centric", dict(oc_dim=128, oc_layers=3))}


def line(name: str, v: dict) -> str:
    au = {k: round(x, 3) if x else x for k, x in v["auroc"].items()}
    return (f"{name}: H8 {v['H8']['moving_mm']:.1f} H16 {v['H16']['moving_mm']:.1f} mm (median {v['H16']['moving_median_mm']:.1f}) auroc {au} "
            f"rho {v['rho_uncertainty_error']:.2f} best {v['ranking']['picks_best']:.3f} regret {v['ranking']['regret']:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera-mode", choices=["overhead_wrist", "overhead_only"], default="overhead_wrist")
    ap.add_argument("--name", default="r0")
    ap.add_argument("--kind", default="oc96", choices=list(KINDS))
    ap.add_argument("--dirs", nargs="+", required=True, help="the first one is also the validation and test data")
    ap.add_argument("--extra", nargs="*", default=[], help="more training episodes (e.g. data/v3/branch_r0); not used for evaluation")
    ap.add_argument("--no-wrist", action="store_true", help="overhead_wrist data, but only the 42 inputs both modes have")
    ap.add_argument("--minutes", type=float, default=3.0)
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--replay-from", default=None)
    ap.add_argument("--init", default=None, help="continue from this checkpoint")
    ap.add_argument("--eval", nargs="*", default=[])
    ap.add_argument("--lr", type=float, default=2e-3, help="lower when continuing from --init (fine-tuning)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    kind, over = KINDS[a.kind]
    mcfg = dict(cfg["model"], **over, perc_feats=True, wrist_feats=a.camera_mode == "overhead_wrist" and not a.no_wrist, input_noise=0.002)
    dim = STATE_DIM + 3 * (7 if a.camera_mode == "overhead_wrist" else 2)
    t = time.time()
    D = load_branch(a.dirs, dim=dim)
    if a.extra:
        import numpy as np
        E = load_branch(a.extra, ("train",), dim=dim)["train"]
        E["g"] = E["g"] + int(D["train"]["g"].max()) + 1
        D["train"] = {k: np.concatenate([D["train"][k], E[k]]) for k in D["train"]}
    print({s: len(d["X"]) for s, d in D.items()}, f"event rates {D['train']['E'].mean(0).round(3)} inputs {STATE_DIM + 3 * extra_feats(mcfg)} "
          f"({time.time() - t:.0f}s)", flush=True)
    out = Path("results/v4/wm_eval")
    out.mkdir(parents=True, exist_ok=True)

    def report(name, ens, extra=None):
        r = dict(name=name, camera_mode=a.camera_mode, data=a.dirs + a.extra, checkpoint_id=ens.checkpoint_id, inputs=ens.dim, val=evaluate(ens, D["val"], {}),
                 test=evaluate(ens, D["test"], {}), **(extra or {}))
        (out / f"{name}.json").write_text(json.dumps(r, indent=1))
        print(line(name + " val ", r["val"]), line("\n" + name + " test", r["test"]), flush=True)
    for c in a.eval:
        report(f"{a.camera_mode}_{Path(c).stem}_on_{a.name}", WorldModelEnsemble.load(c))
    if a.eval:
        sys.exit()
    w = surprise_weights(WorldModelEnsemble.load(a.replay_from), D["train"]) if a.replay_from else None
    ens = train(kind, mcfg, D, a.members, a.minutes, weights=w, init=WorldModelEnsemble.load(a.init) if a.init else None, lr=a.lr)
    p = Path("checkpoints/v4/cand") / f"{a.camera_mode}_{a.name}.pt"
    p.parent.mkdir(parents=True, exist_ok=True)
    ens.save(str(p))
    report(p.stem, WorldModelEnsemble.load(str(p)), dict(train_seconds=ens.info["train_seconds"], best_epochs=[m["best_epoch"] for m in ens.info["members"]]))
