"""Train both world-model types (flat MLP, object-centric), pick the better one on VALIDATION,
evaluate on held-out TEST episodes. python scripts/train.py [--kinds flat_mlp object_centric]"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from visor.control.ik import IKSolver
from visor.data.dataset import Normalizer, build_index, load_split
from visor.eval.wm_eval import collect_test_windows, evaluate, score_for_selection
from visor.models.ensemble import WorldModelEnsemble
from visor.train.train_wm import train_ensemble
from visor.paths import load_config, paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", nargs="+", default=["flat_mlp", "object_centric"])
    ap.add_argument("--skip_train", action="store_true", help="re-evaluate existing checkpoints")
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    P = paths(cfg)
    mcfg = dict(cfg["model"])
    torch.set_num_threads(max(1, torch.get_num_threads()))

    sources = [d for d in cfg["data"].get("sources", ["data/episodes"]) if Path(d).exists() and any(Path(d).glob("ep_*.npz"))]
    print("data sources:", sources)
    index = build_index(sources, tuple(cfg["data"]["split"]), seed=cfg["seed"])
    json.dump(index, open(P["data"] / "index.json", "w"), indent=1)
    print("split counts (episodes):", index["counts"], index["counts_by_source"])
    t0 = time.time()
    tr = load_split(index, "train")
    va = load_split(index, "val")
    print(f"samples: train {len(tr['X'])}, val {len(va['X'])}  (loaded in {time.time()-t0:.0f}s)")
    norm = Normalizer().fit(tr)
    print("event rates (train):", dict(zip(["grasp", "place", "collision", "drop"], tr["E"].mean(0).round(4).tolist())))

    ik = IKSolver()
    fk = lambda q5: ik.fk(q5)[0]
    Wva = collect_test_windows(index, "val")
    Wte = collect_test_windows(index, "test")
    srcs = sorted({e.get("source", "expert") for e in index["episodes"]})
    Wte_src = {s: collect_test_windows(index, "test", source=s) for s in srcs} if len(srcs) > 1 else {}
    results, val_results = {}, {}
    for kind in a.kinds:
        path = str(P["checkpoints"] / f"{kind}.pt")
        if not a.skip_train:
            print(f"\n=== training {kind} ensemble ({mcfg['ensemble']} members) ===")
            ens = train_ensemble(kind, mcfg, tr, va, norm)
            ens.save(path)
        ens = WorldModelEnsemble.load(path)
        print(f"{kind}: {ens.n_params} params/member, checkpoint {ens.checkpoint_id}")
        val_results[kind] = evaluate(ens, Wva, fk)
        results[kind] = evaluate(ens, Wte, fk)
        results[kind]["by_source"] = {s: {kk: vv for kk, vv in evaluate(ens, W, fk).items() if kk != "_scatter"}
                                      for s, W in Wte_src.items()}
        for s, rr in results[kind]["by_source"].items():
            print(f"  TEST[{s}] moving-cube H16 err {rr['pos_error_mm']['H16']['moving']['model']:.1f} mm")
        results[kind]["train_seconds"] = ens.info.get("train_seconds")
        results[kind]["checkpoint_id"] = ens.checkpoint_id
        results[kind]["best_epochs"] = [m["best_epoch"] for m in ens.info.get("members", [])]
        r = results[kind]
        print(f"  TEST pos err moving cubes (mm): H8 {r['pos_error_mm']['H8']['moving']['model']:.1f} "
              f"H16 {r['pos_error_mm']['H16']['moving']['model']:.1f} H32 {r['pos_error_mm']['H32']['moving']['model']:.1f} "
              f"| nothing-moves H16 {r['pos_error_mm']['H16']['moving']['nothing_moves']:.1f} "
              f"| held-follows-FK H16 {r['pos_error_mm']['H16']['moving']['held_follows_fk']:.1f}")
        print("  events AUROC:", {k: (round(v['auroc'], 3) if v['auroc'] else None) for k, v in r["events"].items()},
              " calib rho", round(r["calibration"]["spearman_uncertainty_vs_error"], 3))

    sel = {k: score_for_selection(v) for k, v in val_results.items()}
    chosen = min(sel, key=sel.get)
    reason = (f"lower validation score (moving-cube H16 error mm - 20*mean event AUROC): "
              + ", ".join(f"{k}={v:.2f}" for k, v in sel.items()))
    print(f"\nchosen model for planning: {chosen} ({reason})")
    import shutil
    shutil.copy(P["checkpoints"] / f"{chosen}.pt", P["checkpoints"] / "default.pt")
    out = dict(chosen=chosen, selection_reason=reason, split=index["counts"], n_train_samples=len(tr["X"]),
               n_val_samples=len(va["X"]), test=results, val={k: {kk: vv for kk, vv in v.items() if kk != "_scatter"}
                                                            for k, v in val_results.items()},
               objective="MSE(normalised robot+cube deltas @+8,+16) + 0.5*BCE(held, in-correct-bin @+8,+16) + "
                         f"{mcfg['event_weight']}*BCE(events, pos-weighted)",
               action_representation="16 future joint-position targets (5 arm joints + jaw) as deltas from current joints, "
                                     "standardised per joint (dataset mean/std)",
               normalization="state: per-feature standardisation (cube/bin stats shared across objects; flags raw); "
                             "targets: deltas divided by dataset delta std",
               horizon=dict(chunk=16, mid=8, chained=32))
    scat = {k: v.pop("_scatter") for k, v in results.items()}
    json.dump(out, open(P["results"] / "world_model_eval.json", "w"), indent=1)
    make_plots(results, scat, P["results"] / "plots")


def make_plots(results, scat, out_dir="results/plots"):
    fig, ax = plt.subplots(figsize=(7, 4))
    hs = [8, 16, 32]
    w = 0.2
    series = [("nothing moves", lambda r, h: r["pos_error_mm"][f"H{h}"]["moving"]["nothing_moves"]),
              ("held follows FK", lambda r, h: r["pos_error_mm"][f"H{h}"]["moving"]["held_follows_fk"])]
    first = next(iter(results.values()))
    for k in results:
        series.append((k, (lambda kk: (lambda r, h: results[kk]["pos_error_mm"][f"H{h}"]["moving"]["model"]))(k)))
    for i, (name, f) in enumerate(series):
        vals = [f(first, h) for h in hs]
        ax.bar(np.arange(3) + (i - len(series) / 2 + 0.5) * w, vals, w, label=name)
    ax.set_xticks(range(3), [f"H={h}" for h in hs])
    ax.set_ylabel("cube position error (mm), moving cubes")
    ax.set_title("Held-out prediction error vs horizon (test episodes)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/prediction_error_vs_horizon.png", dpi=130)
    plt.close(fig)
    fig, axs = plt.subplots(1, len(scat), figsize=(5 * len(scat), 4), squeeze=False)
    for ax, (k, s) in zip(axs[0], scat.items()):
        u, e = np.array(s["unc"]) * 1000, np.array(s["err"]) * 1000
        ax.scatter(u, e, s=4, alpha=0.3)
        ax.set_xscale("symlog", linthresh=0.5)
        ax.set_yscale("symlog", linthresh=1)
        ax.set_xlabel("ensemble std of predicted cube position (mm)")
        ax.set_ylabel("actual error at H=16 (mm)")
        ax.set_title(f"{k}: rho={results[k]['calibration']['spearman_uncertainty_vs_error']:.2f}")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/uncertainty_vs_error.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
