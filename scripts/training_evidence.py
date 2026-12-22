"""Training evidence for every model set (PS: objective, action representation, normalization, prediction horizon,
parameter count, data and splits, held-out future-prediction evaluation, training curves).

    python scripts/training_evidence.py [--packs checkpoints/frozen/v4 checkpoints/v5 ...]

Everything is read from the checkpoints and from stored evaluations (no numbers are typed in):
  checkpoint info (members, histories, train time, n_train/n_val), normalizer stats (stored with the checkpoint),
  results/v3/world_model_eval.json (held-out test split of the training data), results/v4/wm_eval/*.json (v4 camera data),
  results/v4/calibration_<mode>.json (event calibration), data/v3/branch_r0 (dataset counts by split / condition / outcome).
Writes results/v5/training_evidence.json and docs/images/v5/training_curves.png.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OBJECTIVE = dict(
    summary="Huber (smooth L1, beta 0.5) on the normalised state change at +8 and +16 control steps, binary cross-entropy on "
            "'held' and 'sorted' per cube at +8 and +16, and weighted binary cross-entropy on 4 events within the chunk.",
    terms=[
        dict(term="robot state change (joints, gripper xyz) at +8 and +16", loss="Huber beta 0.5 on delta / std", weight=1.0),
        dict(term="cube position change (3 cubes x xyz) at +8 and +16", loss="Huber beta 0.5 on delta / std", weight=2.0),
        dict(term="held flag per cube at +8 and +16", loss="BCE with logits", weight=0.5),
        dict(term="sorted (in correct bin) flag per cube at +8 and +16", loss="BCE with logits", weight=0.5),
        dict(term="events in the chunk: grasp, place, collision, drop", loss="BCE with logits, pos_weight = min((1-p)/p, 10)",
             weight="event_weight (0.5)"),
    ],
    source="visor/train/train_v3.py: loss_fn, targets",
    optimiser="AdamW (weight decay 1e-4), cosine learning rate, gradient clip 1.0, EMA of weights (0.005), early stop on "
              "validation loss (8 epochs without improvement) or the wall-clock budget per member",
    ensemble="5 members, each on a different bootstrap resample of the decisions (disagreement = uncertainty)",
    inputs="half of the batches use the PERCEIVED state (real perception error, staleness, occlusion), half the true state + "
           "Gaussian noise (2 mm), so the model is trained on what the planner actually sees",
)
ACTION = dict(
    representation="action chunk of 16 control steps at 20 Hz (0.8 s): joint-target changes of the 5 arm joints + the gripper "
                   "channel, relative to the current commanded joints (shape 16 x 6)",
    executed="the planner executes the first 8 steps (0.4 s) of the chosen chunk, then looks and re-plans (receding horizon)",
    candidates="48 per decision from motion primitives (reach, descend, grasp, lift, carry, place, release, look) with sampled "
               "parameters + CEM refinement (2 iterations, 8 elites) + the scripted controller's proposal and 2 perturbations",
)
NORMALIZATION = dict(
    method="per-feature mean / std computed on the TRAINING split only and stored inside the checkpoint (Normalizer.stats)",
    stats={"s_mean/s_std": "36 state features (6 joints, gripper xyz, 3 cubes x (xyz, held, sorted, bin offset xy), 3 bins xy)",
           "a_mean/a_std": "6 action channels (5 joints + gripper)",
           "d_robot_std": "9 robot delta features", "d_cube_std": "3 cube delta axes"},
)
HORIZONS = dict(direct=["+8 (0.4 s)", "+16 (0.8 s)"], chained="+32 (1.6 s): two +16 predictions chained, evaluated on held-out data",
                used_by_planner="+16 for scoring, +8 for the surprise check after execution")


def pack_models(roots: list[str]) -> list[dict]:
    from visor.models.ensemble import WorldModelEnsemble, file_hash
    out, seen = [], set()
    for r in roots:
        for man in sorted((ROOT / r).glob("*/manifest.json")):
            m = json.loads(man.read_text())
            wm = man.parent / "visor_wm.pt"
            e = WorldModelEnsemble.load(str(wm))
            per = [int(sum(p.numel() for p in x.parameters())) for x in e.members]
            info = e.info
            out.append(dict(pack=str(man.parent.relative_to(ROOT)).replace("\\", "/"), mode=m["mode"], checkpoint_id=e.checkpoint_id,
                            file_sha=file_hash(str(wm)), kind=e.kind, params_per_member=per[0], members=len(per), params_total=sum(per),
                            inputs=e.dim, n_train=info.get("n_train"), n_val=info.get("n_val"),
                            train_seconds=round(info.get("train_seconds", 0), 1), device=info.get("device"),
                            best_epochs=[x.get("best_epoch") for x in info.get("members", [])],
                            histories=[x.get("history", []) for x in info.get("members", [])],
                            norm_shapes={k: list(np.asarray(v).shape) for k, v in e.norm.stats.items()},
                            mcfg={k: e.mcfg.get(k) for k in ("oc_dim", "oc_heads", "oc_layers", "input_noise", "event_weight", "horizon", "mid")}))
            seen.add(e.checkpoint_id)
    return out


def dataset_counts(d: str = "data/v3/branch_r0") -> dict:
    from visor.train.train_v3 import split_of
    files = sorted((ROOT / d).glob("ep_*.npz"))
    C = collections.defaultdict(lambda: collections.Counter())
    tot = collections.Counter()
    for f in files:
        if f.name.endswith(".tmp.npz"):
            continue
        with np.load(f, allow_pickle=False) as z:
            m = json.loads(str(z["meta"]))
            E = z["E"]
            kinds = z["kind"]
        sp = split_of(m["seed"])
        cond = m["disturb"] or m["condition"]
        failed_grasp = bool(E[:, 3].sum() > 0) or bool((kinds == "perturb").any())
        rec = failed_grasp and bool(m["success"])
        for key in (sp, "all"):
            c = C[key]
            c["episodes"] += 1
            c["decisions"] += len(E)
            c[f"cond:{cond}"] += 1
            c[f"source:{m['source']}"] += 1
            c["success"] += bool(m["success"])
            c["with_drop_or_failed_grasp"] += failed_grasp
            c["recovered_after_failure"] += rec
            c["grasp_events"] += int(E[:, 0].sum())
            c["place_events"] += int(E[:, 1].sum())
            c["collision_events"] += int(E[:, 2].sum())
            c["drop_events"] += int(E[:, 3].sum())
            c["scene_configs"] += 0
        tot[m["scene_config_id"]] += 1
    return dict(folder=d, splits={k: dict(v) for k, v in C.items()}, distinct_scene_configs=len(tot),
                split_policy="whole episodes by seed (85 % train / 7.5 % validation / 7.5 % test); every episode has its own "
                             "scene configuration (layout, lighting, surface, base pose), so the split is by episode and by scene config")


def heldout() -> dict:
    v3 = json.loads((ROOT / "results/v3/world_model_eval.json").read_text())
    sel = v3["models"][v3["selected"]]
    t = sel["test"]
    out = dict(source="results/v3/world_model_eval.json (test split, perceived inputs vs true outcome)", checkpoint_id=sel["checkpoint_id"],
               n=t["n"], moving_cube_mm={h: round(t[h]["moving_mm"], 1) for h in ("H8", "H16", "H32") if h in t},
               moving_cube_median_mm={h: round(t[h]["moving_median_mm"], 1) for h in ("H8", "H16", "H32") if h in t},
               nothing_moves_baseline_mm={h: round(t[h]["nothing_moves_mm"], 1) for h in ("H8", "H16", "H32") if h in t},
               gripper_mm={h: round(t[h]["gripper_mm"], 1) for h in ("H8", "H16") if h in t},
               event_auroc={k: round(v, 3) for k, v in t["auroc"].items()}, held_acc16=round(t["held_acc16"], 4),
               rho_uncertainty_error=round(t["rho_uncertainty_error"], 3), ranking=t["ranking"])
    v4 = {}
    for f in sorted((ROOT / "results/v4/wm_eval").glob("*visor_wm*.json")):
        d = json.loads(f.read_text())
        x = d.get("test") or d.get("val")
        v4[f.stem] = dict(data=d.get("data"), n=x["n"], H8=round(x["H8"]["moving_mm"], 1), H16=round(x["H16"]["moving_mm"], 1),
                          auroc={k: round(v, 3) for k, v in x["auroc"].items() if v is not None},
                          rho_uncertainty_error=round(x["rho_uncertainty_error"], 3))
    cal = {}
    for m in ("overhead_wrist", "overhead_only"):
        p = ROOT / f"results/v4/calibration_{m}.json"
        if p.exists():
            r = json.loads(p.read_text())["report"]
            cal[m] = {k: dict(auroc=round(v["auroc"], 3), ece_raw=round(v["raw"]["ece"], 4), ece_calibrated=round(v["calibrated"]["ece"], 4),
                              brier=round(v["raw"]["brier"], 4)) for k, v in r.items() if isinstance(v, dict) and "raw" in v}
    return dict(v3_test=out, v4_camera_data=v4, event_calibration=cal)


def curves(models: list[dict], dst: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    seen, ms = set(), []
    for m in models:
        if m["checkpoint_id"] not in seen and any(m["histories"]):
            seen.add(m["checkpoint_id"])
            ms.append(m)
    if not ms:
        return
    fig, axes = plt.subplots(1, len(ms), figsize=(5.2 * len(ms), 3.4), squeeze=False)
    for ax, m in zip(axes[0], ms):
        for k, h in enumerate(m["histories"]):
            ax.plot(range(1, len(h) + 1), h, lw=1.6, label=f"member {k}")
            b = m["best_epochs"][k]
            if b is not None and b < len(h):
                ax.plot(b + 1, h[b], "o", ms=4, color=ax.lines[-1].get_color())
        ax.set_title(f"world model {m['checkpoint_id'][:8]} ({m['kind']})", fontsize=10)
        ax.set_xlabel("epoch")
        ax.set_ylabel("validation loss (EMA weights)")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    dst.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dst, dpi=140)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--packs", nargs="+", default=["checkpoints/frozen/v4", "checkpoints/v5"] +
                    (["checkpoints/frozen/v5"] if (ROOT / "checkpoints/frozen/v5").exists() else []))
    ap.add_argument("--out", default="results/v5/training_evidence.json")
    a = ap.parse_args()
    models = pack_models(a.packs)
    ev = dict(objective=OBJECTIVE, action=ACTION, normalization=NORMALIZATION, horizons=HORIZONS, models=models,
              data=dataset_counts(), heldout=heldout(), curves="docs/images/v5/training_curves.png")
    curves(models, ROOT / ev["curves"])
    p = ROOT / a.out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(ev, indent=1, default=str))
    print(p, len(models), "model sets;", "params/member", sorted({m["params_per_member"] for m in models}))


if __name__ == "__main__":
    main()
