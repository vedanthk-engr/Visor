"""Quick venue fine-tune on real episodes (<= 20 min), with automatic rollback.

    python scripts/quick_finetune_real.py --data data/real/overhead_wrist --camera-mode overhead_wrist
    python scripts/quick_finetune_real.py --data data/real_mock/overhead_only --camera-mode overhead_only --backend mock

1. Windows from the dataset's own splits (by scene configuration: train / val / test, ``visor.realdata.dataset``).
2. Two candidates from the current model set's world model: (a) every member fine-tuned at a low learning rate on real
   training windows mixed with simulation windows (``--sim-ratio`` sim per real, default 1), (b) the base model plus a
   learned residual correction. The one with the lower +16 moving-cube error on the real VALIDATION split is the
   candidate; its error on the real TEST split is reported.
3. Closed-loop check: the candidate and the base model sort the same ``--check`` scenes (Mock: automatic; real arm: the
   operator lays out each sheet). The candidate is accepted only if its validation error is lower AND it sorts at least
   as many scenes and cubes with no more contact steps (base + max(5, 25 %)). Otherwise **rollback**: the base model stays (and the report says so).
4. Writes a complete model set ``checkpoints/real/<stamp>/<mode>/`` (base or candidate), training evidence
   ``results/v5/real/finetune_<stamp>_<mode>.json``. ``scripts/freeze_real.py`` freezes it.
Refused while a trial freeze is active.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def windows(files: list[Path]) -> dict | None:
    from visor.data.dataset import episode_arrays, make_samples
    parts = []
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            ep = episode_arrays(z)
        if ep["T"] < 20:
            continue
        parts.append(make_samples(ep, 2))
    if not parts:
        return None
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    d.update(S=d["X"], S8=d["Y8"], S16=d["Y16"])
    return d


def closed_loop(cfg, pack_cfg, wm_path: str, seeds: list[int], backend: str, residual: str | None = None) -> dict:
    """Sort ``seeds`` with a model; Mock through the evaluation pool, the real arm one scene at a time."""
    if backend != "mock":
        raise SystemExit("closed-loop check on the real arm: run scripts/finale_run.py --practice with each model "
                         "(the operator lays out the sheets); then re-run this script with --check 0 --accept/--reject")
    from visor.eval.run_eval import run_jobs
    jobs = [dict(seed=s, condition="standard", mode="full", wm="default", run_id=f"qft_{int(time.time())}", episode_id=k,
                 backend="mock", gaps_level=1.0) for k, s in enumerate(seeds)]
    os.environ.setdefault("VISOR_QUIET", "1")
    rows = run_jobs(jobs, pack_cfg, {"default": wm_path}, min(len(jobs), 8), {"default": pack_cfg})
    return dict(scenes=len(rows), success=sum(bool(r["success"]) for r in rows), cubes=sum(int(r["cubes_correct"]) for r in rows),
                time_s=round(float(np.mean([r["sim_time_s"] for r in rows])), 1), contact=sum(int(r.get("collisions", 0)) for r in rows))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--backend", choices=["real", "mock"], default="real")
    ap.add_argument("--sim", nargs="*", default=["data/v3/branch_r0"])
    ap.add_argument("--sim-ratio", dest="sim_ratio", type=float, default=1.0)
    ap.add_argument("--minutes", type=float, default=12.0, help="training budget (the whole run stays under 20 min)")
    ap.add_argument("--check", type=int, default=8, help="closed-loop scenes per model")
    ap.add_argument("--check-seed", dest="check_seed", type=int, default=1350000)
    ap.add_argument("--pack", default="working")
    ap.add_argument("--stamp", default=None)
    ap.add_argument("--config", default="config.yaml")
    from visor.modes import add_mode_arg, apply_mode, find_pack, write_manifest
    add_mode_arg(ap)
    a = ap.parse_args()
    from visor.finale.freeze import assert_can_train
    assert_can_train("quick fine-tune")
    from visor.paths import load_config
    from visor.models.ensemble import WorldModelEnsemble
    from visor.models.residual import train_residual
    from visor.realdata.dataset import RealDataset
    from visor.train.train_v3 import load_branch, train
    from finetune_v3 import as_v3
    from train_v2 import metrics
    t_start = time.time()
    cfg = apply_mode(load_config(ROOT / a.config), a.camera_mode)
    mode = cfg["camera_mode"]
    base_pack = find_pack(cfg, mode, a.pack)
    base = WorldModelEnsemble.load(base_pack.wm)
    ds = RealDataset(ROOT / a.data)
    W = {s: windows(ds.files(s)) for s in ("train", "val", "test")}
    if any(v is None for v in W.values()):
        sys.exit(f"{len(ds.usable())} usable episodes do not fill train / val / test (need ~20+); collect more first")
    sim = load_branch([str(ROOT / d) for d in a.sim], ("train",))["train"]
    n_real = len(W["train"]["X"])
    n_sim = min(len(sim["X"]), int(a.sim_ratio * n_real))
    pick = np.random.default_rng(0).choice(len(sim["X"]), n_sim, replace=False)
    hw = as_v3(W["train"])
    keys = ("X", "Xg", "A", "Y8", "Y16", "E")
    D = dict(train={k: np.concatenate([sim[k][pick], hw[k]]).astype(np.float32) for k in keys},
             val={k: v.astype(np.float32) for k, v in as_v3(W["val"]).items()})
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    ft = train(base.kind, base.mcfg, D, members=len(base.members), minutes=a.minutes / len(base.members), epochs=40, bs=256,
               lr=3e-4, init=base, seed0=7000, log=lambda m: print("[qft]" + m, flush=True))
    t_ft = time.time() - t0
    t0 = time.time()
    rs = train_residual(base, W["train"], W["val"])
    t_rs = time.time() - t0
    M = {"base": base, "finetune": ft, "residual": rs}
    res = dict(data=a.data, camera_mode=mode, backend=a.backend, base_pack=str(base_pack.root), base_checkpoint=base.checkpoint_id,
               episodes=dict(train=len(ds.usable("train")), val=len(ds.usable("val")), test=len(ds.usable("test"))),
               windows={k: len(v["X"]) for k, v in W.items()}, sim_windows=n_sim, device=dev,
               objective="same loss as the simulation model (MODEL_CARD.md); fine-tune: AdamW lr 3e-4 from the base weights, "
                         "real:sim windows 1:%g; residual: MLP on (state, action) -> correction of +8/+16 state, MSE" % a.sim_ratio,
               minutes=dict(finetune=round(t_ft / 60, 2), residual=round(t_rs / 60, 2)),
               val={k: metrics(m, W["val"]) for k, m in M.items()}, test={k: metrics(m, W["test"]) for k, m in M.items()},
               histories=[x.get("history") for x in ft.info.get("members", [])])
    err = lambda k: res["val"][k]["moving_cube_err_mm_h16"] or 1e9
    cand = min(("finetune", "residual"), key=err)
    res["candidate"] = cand
    better_val = err(cand) < err("base") * 0.98
    stamp = a.stamp or time.strftime("%Y%m%d_%H%M%S")
    out = ROOT / "checkpoints" / "real" / stamp / mode
    tmp = ROOT / "checkpoints" / "real" / stamp / f"_{mode}_candidate"
    shutil.copytree(base_pack.root, tmp, dirs_exist_ok=True)
    if cand == "finetune":
        ft.save(str(tmp / "visor_wm.pt"))
    else:
        rs.save(tmp / "residual.pt")
    write_manifest(tmp, mode, dict(base_pack.manifest.get("settings") or {}, **({"residual": True} if cand == "residual" else {})),
                   note=f"quick fine-tune candidate ({cand}) from {a.data}")
    if a.check > 0 and better_val:
        seeds = [a.check_seed + 10 * k for k in range(a.check)]
        from visor.seeds import guard_validation
        guard_validation(seeds)
        from visor.modes import load_pack
        cp = load_pack(tmp, mode)
        res["closed_loop"] = dict(seeds=seeds, base=closed_loop(cfg, base_pack.config(cfg), base_pack.wm, seeds, a.backend),
                                  candidate=closed_loop(cfg, cp.config(cfg), cp.wm, seeds, a.backend))
        cl = res["closed_loop"]
        b, c = cl["base"], cl["candidate"]
        cl["contact_allowed"] = int(b["contact"] + max(5, 0.25 * b["contact"]))     # contacts must not grow (safety)
        ok_loop = c["success"] >= b["success"] and c["cubes"] >= b["cubes"] and c["contact"] <= cl["contact_allowed"]
    else:
        ok_loop = False
    accept = bool(better_val and ok_loop and cand == "finetune")    # the planner loads ensembles; a residual is reported only
    res["decision"] = dict(accepted=accept, better_on_validation=better_val, closed_loop_ok=ok_loop,
                           reason=("candidate better on real validation and not worse in closed loop" if accept else
                                   "ROLLBACK: " + ("not better on real validation" if not better_val else
                                                   "worse in the closed-loop check (success, cubes or contacts)" if not ok_loop else
                                                   "the residual model is not loadable by the planner")))
    if accept:
        shutil.move(str(tmp), str(out))
    else:
        shutil.copytree(base_pack.root, out, dirs_exist_ok=True)
        write_manifest(out, mode, base_pack.manifest.get("settings") or {}, note=f"rollback: base model kept ({res['decision']['reason']})")
        shutil.rmtree(tmp, ignore_errors=True)
    res["pack"] = str(out.relative_to(ROOT)).replace("\\", "/")
    res["total_minutes"] = round((time.time() - t_start) / 60, 2)
    dst = ROOT / "results" / "v5" / "real" / f"finetune_{stamp}_{mode}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(res, indent=1, default=str))
    for s in ("val", "test"):
        for k, m in res[s].items():
            print(f"[qft] {s:4s} {k:9s} moving cube +16 {m['moving_cube_err_mm_h16'] or float('nan'):6.1f} mm  gripper +16 {m['gripper_err_mm_h16']:5.1f} mm")
    if "closed_loop" in res:
        print(f"[qft] closed loop: base {res['closed_loop']['base']}  candidate {res['closed_loop']['candidate']}")
    print(f"[qft] {res['decision']['reason']} -> {res['pack']} ({res['total_minutes']} min)  evidence {dst.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
