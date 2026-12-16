"""Fine-tune the world model on hardware data (real arm, or Mock hardware standing in for it).

    python scripts/train_v2.py --real                      # data/real/episodes
    python scripts/train_v2.py --real --data data/mock_real/episodes --tag mock

Compares, on a held-out split of the HARDWARE episodes:
  (a) sim-only    — the current sim-trained ensemble, unchanged;
  (b) fine-tune   — every member fine-tuned from its sim weights on 1:1 sim:hardware samples (lr x0.3);
  (c) residual    — upgrade K: frozen sim ensemble + learned real-minus-sim correction.
Picks the variant with the lowest hardware-validation moving-cube error at +16 (gripper error breaks ties), saves it
to checkpoints/v2/real_<tag>.pt (or real_<tag>_residual.pt) — never over the sim checkpoint unless --promote —
and re-fits the per-phase conformal surprise thresholds on the hardware validation windows.
Writes results/v2/real_finetune_<tag>.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visor.data.dataset import CUBE_DIM, ROBOT_DIM, episode_arrays, load_split, make_samples  # noqa: E402
from visor.models.ensemble import WorldModelEnsemble  # noqa: E402
from visor.paths import load_config, paths  # noqa: E402


def split_of(seed: int) -> str:
    h = int(hashlib.sha1(str(seed).encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else ("val" if h < 85 else "test")


def hw_windows(files: list[Path], split: str) -> dict | None:
    parts = []
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            if split_of(meta["seed"]) != split:
                continue
            ep = episode_arrays(z)
        if ep["T"] < 20:
            continue
        smp = make_samples(ep, 2)
        parts.append(smp)
    if not parts:
        return None
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    d.update(S=d["X"], S8=d["Y8"], S16=d["Y16"])
    return d


def metrics(wm, W: dict) -> dict:
    p = wm.predict(W["S"], W["A"])
    out = {}
    for h, key, Y in ((8, "state8", W["S8"]), (16, "state16", W["S16"])):
        pc = p[key][:, ROBOT_DIM:ROBOT_DIM + 21].reshape(-1, 3, CUBE_DIM)[:, :, :3]
        yc = Y[:, ROBOT_DIM:ROBOT_DIM + 21].reshape(-1, 3, CUBE_DIM)[:, :, :3]
        xc = W["S"][:, ROBOT_DIM:ROBOT_DIM + 21].reshape(-1, 3, CUBE_DIM)[:, :, :3]
        moving = np.linalg.norm(yc - xc, axis=-1) > 0.01
        err = np.linalg.norm(pc - yc, axis=-1)
        out[f"moving_cube_err_mm_h{h}"] = float(1000 * err[moving].mean()) if moving.any() else None
        out[f"gripper_err_mm_h{h}"] = float(1000 * np.linalg.norm(p[key][:, 6:9] - Y[:, 6:9], axis=-1).mean())
        out[f"joint_err_rad_h{h}"] = float(np.abs(p[key][:, :6] - Y[:, :6]).mean())
    out["n_windows"] = int(len(W["S"]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true", required=True, help="fine-tune on hardware data")
    ap.add_argument("--data", default="data/real/episodes")
    ap.add_argument("--tag", default="real")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--promote", action="store_true", help="also copy the chosen model to checkpoints/v2/default.pt")
    ap.add_argument("--max_minutes", type=float, default=3.0)
    a = ap.parse_args()
    cfg = load_config(a.config)
    P = paths(cfg)
    files = sorted(Path(a.data).glob("ep_*.npz"))
    if not files:
        sys.exit(f"no hardware episodes in {a.data} (run scripts/collect_real.py)")
    Wtr, Wva = hw_windows(files, "train"), hw_windows(files, "val")
    if Wva is None:
        Wva = hw_windows(files, "test")
    if Wtr is None or Wva is None:
        sys.exit(f"not enough hardware episodes in {a.data} for a train/val split ({len(files)} episodes)")
    print(f"hardware windows: train {len(Wtr['S'])}, val {len(Wva['S'])} from {len(files)} episodes")
    base_path = str(P["checkpoints"] / "default.pt")
    base = WorldModelEnsemble.load(base_path)
    res = dict(data=a.data, n_episodes=len(files), base_checkpoint=base.checkpoint_id, time=time.strftime("%F %T"))
    res["sim_only"] = metrics(base, Wva)
    print("(a) sim-only   ", res["sim_only"])

    # (b) fine-tune every member on 1:1 sim:hardware
    from visor.train.train_wm import train_member
    index = json.load(open(P["data"] / "index.json"))
    sim_tr = load_split(index, "train")
    rng = np.random.default_rng(0)
    n = len(Wtr["X"])
    pick = rng.choice(len(sim_tr["X"]), min(n, len(sim_tr["X"])), replace=False)
    keys = ["X", "A", "Y8", "Y16", "E"]
    mix = {k: np.concatenate([sim_tr[k][pick], Wtr[k]]).astype(np.float32) for k in keys}
    va = {k: Wva[k].astype(np.float32) for k in keys}
    members = []
    t0 = time.time()
    for k, m in enumerate(base.members):
        mm, info = train_member(base.kind, base.mcfg, base.norm, mix, va, seed=5000 + k, log=lambda *x: None,
                                max_minutes=a.max_minutes, init=m.state_dict(), lr_scale=0.3)
        members.append(mm)
    ft = WorldModelEnsemble(base.kind, base.mcfg, base.norm, members,
                            dict(base.info, finetuned_on=a.data, finetune_seconds=time.time() - t0))
    res["finetune"] = metrics(ft, Wva)
    print("(b) fine-tune  ", res["finetune"])

    # (c) residual head (upgrade K)
    from visor.models.residual import train_residual
    rw = train_residual(base, Wtr, Wva)
    res["residual"] = dict(metrics(rw, Wva), **rw.info)
    print("(c) residual   ", res["residual"])

    def key(r):
        return (r["moving_cube_err_mm_h16"] if r["moving_cube_err_mm_h16"] is not None else 1e9, r["gripper_err_mm_h16"])
    choice = min(("sim_only", "finetune", "residual"), key=lambda v: key(res[v]))
    res["chosen"] = choice
    out_ck = P["checkpoints"] / f"real_{a.tag}.pt"
    if choice == "finetune":
        ft.save(str(out_ck))
        chosen_wm = ft
    elif choice == "residual":
        rw.save(P["checkpoints"] / f"real_{a.tag}_residual.pt")
        chosen_wm = rw
    else:
        shutil.copy(base_path, out_ck)
        chosen_wm = base
    if a.promote and choice == "finetune":
        shutil.copy(out_ck, base_path)

    # re-fit conformal thresholds on the hardware validation windows
    from visor.planning.conformal import calibrate, phase_of, surprise_scores
    p8 = chosen_wm.predict(Wva["S"], Wva["A"])["state8"]
    sc = surprise_scores(p8, Wva["S8"])
    res["conformal"] = calibrate(sc, phase_of(Wva["S"]), float(cfg.get("upgrades", {}).get("conformal_alpha", 0.05)))
    (P["results"] / f"conformal_{a.tag}.json").write_text(json.dumps(dict(calibration=res["conformal"]), indent=1))
    (P["results"] / f"real_finetune_{a.tag}.json").write_text(json.dumps(res, indent=1))
    print(f"chosen: {choice}; wrote results/v2/real_finetune_{a.tag}.json")


if __name__ == "__main__":
    main()
