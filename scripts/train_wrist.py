"""Wrist network: collect randomised pictures, train, export to ONNX, compare with the geometric estimator.

    python scripts/train_wrist.py collect --scenes 2400              # .venv, CPU pool -> data/v4/wrist/*.npz
    python scripts/train_wrist.py real                               # optional: labelled real pictures -> data/real_labels/wrist.npz
    .venv_gpu/Scripts/python scripts/train_wrist.py train            # GPU -> checkpoints/v4/wrist/wrist.pt
    python scripts/train_wrist.py compare                            # validation pictures -> results/v4/wrist_heads.json

Training scenes use seeds 400000+, validation 965500+ (the same pictures as scripts/eval_wrist.py). Real labelled frames
(scripts/label_real.py, data/real_labels/) are added to the training set when they exist.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
DATA, OUT = Path("data/v4/wrist"), Path("checkpoints/v4/wrist")


def label(sc, tr, seg) -> tuple:
    """(uv of every cube in the 320x240 picture, visible, held class, landing class) from the true state."""
    from visor.cameras import distort_points
    from eval_wrist import true_landing
    p = sc.wrist_params()
    c = (tr["cubes"] - p["pos"]) @ p["R"]
    f = p["fx"]
    uv = np.stack([f * c[:, 0] / np.maximum(1e-3, -c[:, 2]) + p["cx"], -f * c[:, 1] / np.maximum(1e-3, -c[:, 2]) + p["cy"]], -1)
    uv = distort_points(uv, p)
    vis = np.array([(seg == g).sum() > 60 for g in sc.cube_gids]) & (c[:, 2] < -0.02)
    vis &= (uv > 0).all(1) & (uv[:, 0] < 319) & (uv[:, 1] < 239)
    h = tr["held"]
    return uv, vis, h + 1, 0 if h < 0 else 1 + int(true_landing(tr, h)[0])


def job(a) -> dict:
    import mujoco

    from eval_wrist import CONDS, views
    from visor.sim.scene import Scene
    k, n = a
    sc = Scene()
    sc.cube_gids = [sc.m.body_geomadr[sc.m.jnt_bodyid[np.flatnonzero(sc.m.jnt_qposadr == q)[0]]] for q in sc.cube_qadr]
    ren = mujoco.Renderer(sc.m, 120, 160)
    ren.enable_segmentation_rendering()
    X, U, V, HL, L = [], [], [], [], []
    import cv2
    for s in range(n):
        seed = 400000 + k * 1000 + s
        rng = np.random.default_rng(seed)
        for kind, q, i, rgb, tr in views(sc, seed, CONDS[s % 6], rng, 1.0, 15):
            ren.update_scene(sc.d, camera="wrist_cam")
            u, v, h, l = label(sc, tr, ren.render()[..., 0])
            X.append(cv2.resize(rgb, (160, 120), interpolation=cv2.INTER_AREA))
            U.append(u), V.append(v), HL.append(h), L.append(l)
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez(DATA / f"part_{k:03d}.npz", x=np.array(X, np.uint8), uv=np.array(U, np.float32), vis=np.array(V), held=np.array(HL), land=np.array(L))
    return dict(part=k, n=len(X))


def train(a) -> None:
    import torch
    import torch.nn.functional as F

    from visor.perception.wrist_net import GH, GW, build
    P = [np.load(p) for p in sorted(DATA.glob("part_*.npz"))]
    real = Path("data/real_labels/wrist.npz")                # written by `train_wrist.py real` (needs OpenCV)
    if real.exists():
        P = [np.load(real)] * 20 + P                         # the held-out share is cut from the end: simulated only
    x, uv, vis, held, land = (np.concatenate([p[k] for p in P]) for k in ("x", "uv", "vis", "held", "land"))
    n = len(x)
    cut = int(0.93 * n)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"{n} pictures, {dev}, held {np.bincount(held)}, landing {np.bincount(land)}", flush=True)
    X = torch.from_numpy(x).to(dev).permute(0, 3, 1, 2).contiguous()
    del x, P
    cell = torch.from_numpy((uv + 0.5) / (320 / GW) - 0.5)
    gy, gx = torch.meshgrid(torch.arange(GH, device=dev), torch.arange(GW, device=dev), indexing="ij")
    Vt, Ht, Lt = torch.from_numpy(vis).float(), torch.from_numpy(held).long(), torch.from_numpy(land).long()
    net = build().to(dev, memory_format=torch.channels_last)
    scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda")
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    B, best = 256, (9e9, None)
    steps = a.epochs * (cut // B)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    wl = torch.tensor([0.6, 1.0, 1.5, 1.0], device=dev)

    def loss_of(idx, aug: bool):
        xb = X[idx.to(dev)].float() / 255
        if aug:                                              # appearance changes on top of the simulated webcam
            b = len(idx)
            r = lambda lo, hi, *s: lo + (hi - lo) * torch.rand(b, *s, device=dev)
            xb = xb * r(0.65, 1.4, 1, 1, 1) * r(0.88, 1.12, 3, 1, 1)
            xb = (xb - 0.5) * r(0.75, 1.25, 1, 1, 1) + 0.5 + 0.02 * torch.randn_like(xb) * r(0, 2, 1, 1, 1)
            xb = xb.clamp(0, 1)
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            heat, c = net(((xb - 0.45) / 0.25).contiguous(memory_format=torch.channels_last))
        heat, c = heat.float(), c.float()
        cx, v = cell[idx].to(dev).float(), Vt[idx].to(dev)
        d2 = (gx[None, None] - cx[..., 0, None, None]) ** 2 + (gy[None, None] - cx[..., 1, None, None]) ** 2
        tgt = torch.exp(-d2 / (2 * 1.2 ** 2)).flatten(2)
        tgt = tgt / tgt.sum(-1, keepdim=True).clamp_min(1e-6)
        lh = -(tgt * F.log_softmax(heat.flatten(2), -1)).sum(-1)
        lh = (lh * v).sum() / v.sum().clamp_min(1)
        return lh + F.binary_cross_entropy_with_logits(c[:, :3], v) + F.cross_entropy(c[:, 3:7], Ht[idx].to(dev)) + \
            F.cross_entropy(c[:, 7:], Lt[idx].to(dev), weight=wl), c
    t0 = time.time()
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(cut)
        for k in range(cut // B):
            l, _ = loss_of(perm[k * B:(k + 1) * B], True)
            opt.zero_grad(set_to_none=True)
            scaler.scale(l).backward()
            scaler.step(opt)
            scaler.update()
            sch.step()
        net.eval()
        with torch.no_grad():
            ls, hh, ll = [], 0, 0
            for k in range(cut, n, 512):
                i = torch.arange(k, min(n, k + 512))
                l, c = loss_of(i, False)
                ls.append(float(l) * len(i))
                hh += int((c[:, 3:7].argmax(1).cpu() == Ht[i]).sum())
                ll += int((c[:, 7:].argmax(1).cpu() == Lt[i]).sum())
        v = sum(ls) / (n - cut)
        if v < best[0]:
            best = (v, {k: t.detach().cpu().clone() for k, t in net.state_dict().items()})
        print(f"epoch {ep + 1:3d} held-out loss {v:.3f} held {hh / (n - cut):.4f} landing {ll / (n - cut):.4f}  {time.time() - t0:.0f} s", flush=True)
    net.load_state_dict(best[1])
    net.cpu().eval()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(best[1], OUT / "wrist.pt")
    info = dict(pictures=n, epochs=a.epochs, heldout_loss=best[0], params=sum(p.numel() for p in net.parameters()), seconds=round(time.time() - t0))
    (OUT / "wrist.json").write_text(json.dumps(info, indent=1))
    print(info)


def export() -> None:
    import torch

    from visor.perception.wrist_net import build
    net = build()
    net.load_state_dict(torch.load(OUT / "wrist.pt", map_location="cpu"))
    torch.onnx.export(net.eval(), torch.zeros(1, 3, 120, 160), str(OUT / "wrist.onnx"), input_names=["x"], output_names=["heat", "cls"],
                      opset_version=17, dynamo=False)


def compare(a) -> None:
    """Both methods on the same validation pictures, head by head."""
    export()
    from eval_wrist import CONDS, true_landing, views
    from visor.perception.wrist_estimator import WristEstimator
    from visor.perception.wrist_net import WristNetRunner
    from visor.sim.scene import Scene
    sc, net = Scene(), WristNetRunner(OUT / "wrist.onnx")
    rows, ms = [], dict(geometry=[], network=[])
    for ci, c in enumerate(CONDS):
        for s in range(a.n):
            seed = 965500 + 100 * ci + s
            rng = np.random.default_rng(seed)
            est = WristEstimator(sc.wrist_mount(), sc.ik)
            for kind, q, i, rgb, tr in views(sc, seed, c, rng, 1.0):
                by = sc.cfg.base[2]
                cubes = sc.world_to_base(tr["cubes"]) + rng.normal(0, 0.002, (3, 3)) * [1, 1, 0]
                bins = sc.world_to_base(np.c_[tr["bins"], np.zeros(3)])[:, :2] + rng.normal(0, 0.002, 2)
                h = tr["held"]
                t0 = time.perf_counter()
                W = est.look(rgb, q, bins, cubes, sc.cube_yaw() - by, bin_yaw=-by, jaw_cmd=-0.15 if h >= 0 else 0.45, held=h)
                t1 = time.perf_counter()
                N = net(rgb)
                ms["geometry"].append(1000 * (t1 - t0))
                ms["network"].append(1000 * (time.perf_counter() - t1))
                r = dict(cond=c, kind=kind, held=h, held_geo=int(np.argmax(W.held)) if W.held.max() > 0.6 else -1, held_net=int(np.argmax(N["held"])) - 1)
                if h >= 0:
                    r.update(land=int(true_landing(tr, h)[0]), land_geo=W.rim, land_net=int(np.argmax(N["landing"][1:])))
                elif np.linalg.norm(tr["offset"][i]) < 0.1:
                    p = est.ray_plane(N["uv"][i][None], float(cubes[i][2]))[0]
                    o = ((p - est.g) @ est.Rg)[:2]
                    r.update(err_geo=1000 * float(np.linalg.norm(W.offset[i] - tr["offset"][i][:2])) if W.visible[i] else None,
                             err_net=1000 * float(np.linalg.norm(o - tr["offset"][i][:2])) if N["visible"][i] > 0.5 else None)
                rows.append(r)
    acc = lambda a_, b_, rs: round(float(np.mean([r[a_] == r[b_] for r in rs])), 4)
    held = [r for r in rows if r["kind"] != "low"]
    land = [r for r in rows if r["held"] >= 0]
    off = [r for r in rows if "err_geo" in r]
    res = dict(pictures=len(rows))
    for m in ("geo", "net"):
        e = np.array([r[f"err_{m}"] for r in off if r[f"err_{m}"] is not None])
        res["geometry" if m == "geo" else "network"] = dict(
            offset_mm_mean=round(float(e.mean()), 2), offset_mm_p95=round(float(np.percentile(e, 95)), 2), offset_mm_max=round(float(e.max()), 1),
            cube_found=round(len(e) / len(off), 4), held_accuracy=acc("held", f"held_{m}", rows), held_accuracy_above_cube=acc("held", f"held_{m}", held),
            landing_accuracy=acc("land", f"land_{m}", land), ms_median=round(float(np.median(ms["geometry" if m == "geo" else "network"])), 2),
            per_condition={c: dict(offset_mm=round(float(np.mean([r[f"err_{m}"] for r in off if r["cond"] == c and r[f"err_{m}"] is not None])), 2),
                                   held=acc("held", f"held_{m}", [r for r in rows if r["cond"] == c]), landing=acc("land", f"land_{m}", [r for r in land if r["cond"] == c]))
                           for c in CONDS})
    g, w = res["geometry"], res["network"]
    res["choice"] = dict(offset="geometry" if g["offset_mm_mean"] <= w["offset_mm_mean"] else "network", held="geometry" if g["held_accuracy"] >= w["held_accuracy"] else "network",
                         landing="geometry" if g["landing_accuracy"] >= w["landing_accuracy"] else "network")
    res["training"] = net.info
    Path("results/v4/wrist_heads.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["collect", "real", "train", "compare"])
    ap.add_argument("--scenes", type=int, default=2400)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()
    if a.what == "real":                                     # labelled real pictures -> one file the GPU environment can read
        from label_real import arrays
        D = arrays()
        if D:
            np.savez("data/real_labels/wrist.npz", **D)
        print(f"{len(D['x']) if D else 0} labelled real pictures")
    elif a.what == "collect":
        from multiprocessing import get_context
        with get_context("spawn").Pool(a.workers) as pool:
            for r in pool.imap_unordered(job, [(k, 60) for k in range(a.scenes // 60)]):
                print(r, flush=True)
    else:
        (train if a.what == "train" else compare)(a)
