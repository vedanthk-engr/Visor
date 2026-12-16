"""World-model training.

Objective per member:
  L = MSE(normalised robot & cube deltas @ +8, +16)
    + 0.5 * BCE(held / in-correct-bin flags @ +8, +16)
    + event_weight * BCE(events: grasp_success, place_success, collision, drop; pos-weighted)
AdamW + cosine LR, early stopping on the validation loss. Each ensemble member uses a
different seed and a bootstrap resample of the training episodes' samples.
Input augmentation: Gaussian noise on perceived positions (cubes 4 mm, bins/gripper 1 mm)
so the model is robust to perception error at run time.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from visor.data.dataset import CUBE_DIM, ROBOT_DIM, STATE_DIM, Normalizer
from visor.models.ensemble import WorldModelEnsemble, build_model


def _targets(d: dict, norm: Normalizer) -> dict:
    st = norm.stats
    X, Y8, Y16 = d["X"], d["Y8"], d["Y16"]
    N = len(X)
    out = {}
    for h, Y in ((8, Y8), (16, Y16)):
        out[f"robot_d{h}"] = (Y[:, :ROBOT_DIM] - X[:, :ROBOT_DIM]) / st["d_robot_std"]
        cy = Y[:, ROBOT_DIM:ROBOT_DIM + 21].reshape(N, 3, CUBE_DIM)
        cx = X[:, ROBOT_DIM:ROBOT_DIM + 21].reshape(N, 3, CUBE_DIM)
        out[f"cube_d{h}"] = (cy[:, :, :3] - cx[:, :, :3]) / st["d_cube_std"]
        out[f"held{h}"] = cy[:, :, 3]
        out[f"corr{h}"] = cy[:, :, 4]
    out["events"] = d["E"]
    return {k: torch.as_tensor(np.asarray(v, np.float32)) for k, v in out.items()}


def augment(s: torch.Tensor, gen: torch.Generator, cube_sigma: float) -> torch.Tensor:
    s = s.clone()
    B = s.shape[0]
    cubes = s[:, ROBOT_DIM:ROBOT_DIM + 21].view(B, 3, CUBE_DIM)
    bins = s[:, ROBOT_DIM + 21:STATE_DIM].view(B, 3, 2)
    cubes[:, :, :3] += torch.randn(B, 3, 3, generator=gen) * cube_sigma
    bins += torch.randn(B, 3, 2, generator=gen) * 0.001
    s[:, 6:9] += torch.randn(B, 3, generator=gen) * 0.001
    cubes[:, :, 5:7] = bins - cubes[:, :, :2]
    s[:, ROBOT_DIM:ROBOT_DIM + 21] = cubes.reshape(B, 21)
    s[:, ROBOT_DIM + 21:] = bins.reshape(B, 6)
    return s


def loss_fn(out: dict, tg: dict, idx, pos_w: torch.Tensor, event_weight: float) -> tuple[torch.Tensor, dict]:
    l_state = 0.0
    l_flag = 0.0
    for h in (8, 16):
        l_state = l_state + F.mse_loss(out[f"robot_d{h}"], tg[f"robot_d{h}"][idx]) \
            + F.mse_loss(out[f"cube_d{h}"], tg[f"cube_d{h}"][idx])
        l_flag = l_flag + F.binary_cross_entropy_with_logits(out[f"held{h}"], tg[f"held{h}"][idx]) \
            + F.binary_cross_entropy_with_logits(out[f"corr{h}"], tg[f"corr{h}"][idx])
    l_ev = F.binary_cross_entropy_with_logits(out["events"], tg["events"][idx], pos_weight=pos_w)
    total = l_state + 0.5 * l_flag + event_weight * l_ev
    return total, dict(state=float(l_state), flag=float(l_flag), event=float(l_ev))


def train_member(kind: str, mcfg: dict, norm: Normalizer, tr: dict, va: dict, seed: int, log=print,
                 bootstrap: bool = True, max_minutes: float = 6.0, init: dict | None = None,
                 lr_scale: float = 1.0) -> tuple[torch.nn.Module, dict]:
    """Train one member. ``init`` (a state dict) fine-tunes an existing member instead of starting from scratch."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model(kind, mcfg)
    if init is not None:
        model.load_state_dict(init)
    st = norm.stats
    t_s_mean, t_s_std = torch.as_tensor(st["s_mean"]), torch.as_tensor(st["s_std"])
    t_a_mean, t_a_std = torch.as_tensor(st["a_mean"]), torch.as_tensor(st["a_std"])
    Xtr = torch.as_tensor(tr["X"])
    Atr = (torch.as_tensor(tr["A"]) - t_a_mean) / t_a_std
    Ttr = _targets(tr, norm)
    Xva = torch.as_tensor(va["X"])
    Ava = (torch.as_tensor(va["A"]) - t_a_mean) / t_a_std
    Tva = _targets(va, norm)
    ev_rate = Ttr["events"].mean(0).clamp(1e-3, 0.5)
    pos_w = ((1 - ev_rate) / ev_rate).clamp(max=20.0)
    N = len(Xtr)
    epochs, bs = mcfg["epochs"], mcfg["batch"]
    opt = torch.optim.AdamW(model.parameters(), lr=mcfg["lr"] * lr_scale, weight_decay=mcfg["weight_decay"])
    steps_total = epochs * math.ceil(N / bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 0.5 * (1 + math.cos(math.pi * min(k / steps_total, 1.0))))
    best = (float("inf"), None, -1)
    hist = []
    t0 = time.time()
    bad = 0
    for ep in range(epochs):
        model.train()
        idx_all = rng.integers(0, N, N) if bootstrap else rng.permutation(N)
        tot = 0.0
        for k in range(0, N, bs):
            idx = torch.as_tensor(idx_all[k:k + bs])
            s = augment(Xtr[idx], gen, mcfg.get("input_noise", 0.004))
            s_n = (s - t_s_mean) / t_s_std
            out = model(s, s_n, Atr[idx])
            loss, parts = loss_fn(out, Ttr, idx, pos_w, mcfg["event_weight"])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss) * len(idx)
        vl = evaluate_loss(model, Xva, Ava, Tva, norm, pos_w, mcfg["event_weight"])
        hist.append(dict(epoch=ep, train=tot / N, val=vl))
        if vl < best[0] - 1e-4:
            best = (vl, {k: v.clone() for k, v in model.state_dict().items()}, ep)
            bad = 0
        else:
            bad += 1
        if ep % 5 == 0 or ep == epochs - 1:
            log(f"  [{kind} seed {seed}] epoch {ep:3d} train {tot / N:.4f} val {vl:.4f} ({time.time() - t0:.0f}s)")
        if bad >= mcfg["patience"] or (time.time() - t0) / 60 > max_minutes:
            log(f"  [{kind} seed {seed}] stop at epoch {ep} (best {best[2]}, val {best[0]:.4f})")
            break
    model.load_state_dict(best[1])
    model.eval()
    return model, dict(best_epoch=best[2], best_val=best[0], history=hist, seconds=time.time() - t0)


@torch.no_grad()
def evaluate_loss(model, X, A, T, norm, pos_w, event_weight, bs: int = 4096) -> float:
    model.eval()
    st = norm.stats
    s_mean, s_std = torch.as_tensor(st["s_mean"]), torch.as_tensor(st["s_std"])
    tot = 0.0
    for k in range(0, len(X), bs):
        idx = torch.arange(k, min(k + bs, len(X)))
        s = X[idx]
        out = model(s, (s - s_mean) / s_std, A[idx])
        loss, _ = loss_fn(out, T, idx, pos_w, event_weight)
        tot += float(loss) * len(idx)
    return tot / len(X)


def train_ensemble(kind: str, mcfg: dict, tr: dict, va: dict, norm: Normalizer, log=print) -> WorldModelEnsemble:
    members, infos = [], []
    t0 = time.time()
    rate = np.clip(np.asarray(tr["E"]).mean(0), 1e-3, 0.5)
    pos_w = np.minimum((1 - rate) / rate, 20.0)
    for k in range(mcfg["ensemble"]):
        m, info = train_member(kind, mcfg, norm, tr, va, seed=1000 * (k + 1) + (0 if kind == "flat_mlp" else 7), log=log,
                               max_minutes=float(mcfg.get("max_minutes_per_member", 6.0)))
        members.append(m)
        infos.append(info)
    ens = WorldModelEnsemble(kind, mcfg, norm, members,
                             dict(members=infos, train_seconds=time.time() - t0, n_train=len(tr["X"]), n_val=len(va["X"]),
                                  event_pos_weight=pos_w.tolist()))
    return ens
