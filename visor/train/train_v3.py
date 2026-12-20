"""v3 world-model training on counterfactual branching data (GPU when available).

Differences from v2 (``train_wm``): the input is the PERCEIVED state (real perception error, staleness and occlusion
included) half of the time and the true state + noise otherwise; optional per-cube observation age / visibility
features (upgrade G); windows on which the previous model was surprised are sampled ``x3`` (upgrade H, hindsight
surprise replay); every model kind is trained on exactly the same samples. The loss is v2's, with a Huber state term:
perceived states contain a few large errors.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from visor.data.dataset import CUBE_DIM, ROBOT_DIM, STATE_DIM, Normalizer, extra_feats
from visor.models.ensemble import WorldModelEnsemble, build_model, fit_dim


def split_of(seed: int) -> str:
    r = np.random.default_rng(seed * 7 + 1).random()
    return "train" if r < 0.85 else "val" if r < 0.925 else "test"


def load_branch(dirs: list[str], splits=("train", "val", "test"), dim: int = 0) -> dict[str, dict]:
    """Whole episodes go to one split (by seed). ``dim``: input size to bring every data set to."""
    parts: dict = {s: [] for s in splits}
    gid = 0
    for d in dirs:
        for f in sorted(Path(d).glob("ep_*.npz")):
            if f.name.endswith(".tmp.npz"):
                continue
            with np.load(f, allow_pickle=False) as z:
                m = json.loads(str(z["meta"]))
                s = split_of(m["seed"])
                if s not in parts:
                    continue
                x = {k: z[k] for k in ("X", "Xg", "A", "Y8", "Y16", "E", "kind", "src")}
                x["X"] = fit_dim(x["X"], dim) if dim else x["X"]
                # a cube squeezed against a wall can shoot off the table: one such sample ruins the scaling of all others
                far = [np.abs(x[k][:, ROBOT_DIM:ROBOT_DIM + 21].reshape(-1, 3, CUBE_DIM)[:, :, :3]).max((1, 2)) for k in ("X", "Xg", "Y8", "Y16")]
                low = [x[k][:, ROBOT_DIM:ROBOT_DIM + 21].reshape(-1, 3, CUBE_DIM)[:, :, 2].min(1) for k in ("Xg", "Y8", "Y16")]
                keep = (np.max(far, 0) < 0.7) & (np.min(low, 0) > -0.02)
                x["g"] = z["g"].astype(np.int64) + gid
                gid = int(x["g"].max()) + 1
                if not keep.all():
                    x = {k: v[keep] for k, v in x.items()}
                n = len(x["X"])
                x["cond"] = np.array([m["disturb"] or m["condition"]] * n)
                x["dr"] = np.full(n, m["domain"] is not None)
                parts[s].append(x)
    return {s: {k: np.concatenate([p[k] for p in v]) for k in v[0]} for s, v in parts.items() if v}


def targets(x: torch.Tensor, Y8, Y16, st) -> dict:
    """Training targets for input state ``x`` (B, >=36): deltas are taken from what the model is given."""
    B, o = len(x), {}
    cx = x[:, ROBOT_DIM:ROBOT_DIM + 21].view(B, 3, CUBE_DIM)
    for h, Y in ((8, Y8), (16, Y16)):
        cy = Y[:, ROBOT_DIM:ROBOT_DIM + 21].view(B, 3, CUBE_DIM)
        o[f"robot_d{h}"] = (Y[:, :ROBOT_DIM] - x[:, :ROBOT_DIM]) / st["d_robot_std"]
        o[f"cube_d{h}"] = (cy[:, :, :3] - cx[:, :, :3]) / st["d_cube_std"]
        o[f"held{h}"], o[f"corr{h}"] = cy[:, :, 3], cy[:, :, 4]
    return o


def loss_fn(out, tg, E, pos_w, ew, w=None):
    m = (lambda l: l.flatten(1).mean(1)) if w is None else (lambda l: l.flatten(1).mean(1) * w)
    ls = lf = 0.0
    for h in (8, 16):
        ls = ls + m(F.smooth_l1_loss(out[f"robot_d{h}"], tg[f"robot_d{h}"], reduction="none", beta=0.5)) \
            + 2.0 * m(F.smooth_l1_loss(out[f"cube_d{h}"], tg[f"cube_d{h}"], reduction="none", beta=0.5))
        lf = lf + m(F.binary_cross_entropy_with_logits(out[f"held{h}"], tg[f"held{h}"], reduction="none")) \
            + m(F.binary_cross_entropy_with_logits(out[f"corr{h}"], tg[f"corr{h}"], reduction="none"))
    le = m(F.binary_cross_entropy_with_logits(out["events"], E, pos_weight=pos_w, reduction="none"))
    return (ls + 0.5 * lf + ew * le).mean()


def noisy_truth(Xg: torch.Tensor, gen, sigma: float, perc: int) -> torch.Tensor:
    s = Xg.clone()
    B = len(s)
    c = s[:, ROBOT_DIM:ROBOT_DIM + 21].view(B, 3, CUBE_DIM)
    b = s[:, ROBOT_DIM + 21:STATE_DIM].view(B, 3, 2)
    r = lambda *n: torch.randn(*n, generator=gen, device=s.device)
    c[:, :, :3] += r(B, 3, 3) * sigma
    b += r(B, 3, 2) * 0.001
    s[:, 6:9] += r(B, 3) * 0.001
    c[:, :, 5:7] = b - c[:, :, :2]
    if perc:
        z = torch.zeros(B, 3, device=s.device)
        s = torch.cat([s, z, z + 1] + ([z, z, z, z, z + 0.2] if perc > 2 else []), 1)
    return s


def train(kind: str, mcfg: dict, D: dict, members: int = 5, minutes: float = 3.0, epochs: int = 40, bs: int = 2048,
          lr: float = 2e-3, weights: np.ndarray | None = None, init: WorldModelEnsemble | None = None, seed0: int = 0,
          log=print) -> WorldModelEnsemble:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr, va = D["train"], D["val"]
    norm = init.norm if init is not None else Normalizer().fit(dict(X=tr["Xg"], A=tr["A"], Y8=tr["Y8"], Y16=tr["Y16"]))
    st = {k: torch.as_tensor(np.asarray(v), dtype=torch.float32, device=dev) for k, v in norm.stats.items()}
    T = lambda d: {k: torch.as_tensor(d[k], dtype=torch.float32, device=dev) for k in ("X", "Xg", "A", "Y8", "Y16", "E")}
    Tr, Va = T(tr), T(va)
    perc = extra_feats(mcfg)
    dim = STATE_DIM + 3 * perc
    rate = np.clip(tr["E"].mean(0), 1e-3, 0.5)
    pw = np.minimum((1 - rate) / rate, 10.0)
    pos_w = torch.as_tensor(pw, dtype=torch.float32, device=dev)
    N, ew = len(tr["X"]), mcfg.get("event_weight", 0.5)
    P = None if weights is None else torch.as_tensor(weights / weights.sum(), dtype=torch.float32, device=dev)
    nets, infos, t_all = [], [], time.time()
    for k in range(members):
        torch.manual_seed(seed0 + 1000 * (k + 1))
        gen = torch.Generator(device=dev).manual_seed(seed0 + k)
        net = build_model(kind, mcfg).to(dev)
        if init is not None:
            net.load_state_dict(init.members[k].state_dict())
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=mcfg.get("weight_decay", 1e-4))
        steps = math.ceil(N / bs)
        ema = {n: p.detach().clone() for n, p in net.state_dict().items()}
        best, bad, t0, hist = (1e9, None, -1), 0, time.time(), []
        # every member sees a different bootstrap resample of the decisions (disagreement = uncertainty)
        boot = torch.randint(0, N, (N,), generator=gen, device=dev)
        for ep in range(epochs):
            net.train()
            for g in opt.param_groups:
                prog = max(ep / epochs, (time.time() - t0) / 60 / minutes)
                g["lr"] = lr * 0.5 * (1 + math.cos(math.pi * min(1.0, prog))) + 1e-5
            if P is None:
                order = boot[torch.randperm(N, generator=gen, device=dev)]
            else:
                order = torch.multinomial(P, N, replacement=True, generator=gen)
            for i in range(steps):
                b = order[i * bs:(i + 1) * bs]
                if i % 2:
                    x = Tr["X"][b][:, :dim]
                else:
                    x = noisy_truth(Tr["Xg"][b], gen, mcfg.get("input_noise", 0.002), perc)
                a = (Tr["A"][b] - st["a_mean"]) / st["a_std"]
                out = net(x, (x[:, :STATE_DIM] - st["s_mean"]) / st["s_std"], a)
                loss = loss_fn(out, targets(x, Tr["Y8"][b], Tr["Y16"][b], st), Tr["E"][b], pos_w, ew)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    for n, p in net.state_dict().items():
                        ema[n].lerp_(p, 0.005) if p.dtype.is_floating_point else ema[n].copy_(p)
            live = {n: p.detach().clone() for n, p in net.state_dict().items()}
            net.load_state_dict(ema)
            vl = _val(net, Va, st, pos_w, ew, dim)
            hist.append(round(vl, 4))
            if vl < best[0] - 1e-4:
                best, bad = (vl, {n: p.detach().cpu().clone() for n, p in ema.items()}, ep), 0
            else:
                bad += 1
            net.load_state_dict(live)
            if bad >= 8 or (time.time() - t0) / 60 > minutes:
                break
        net = build_model(kind, mcfg)
        net.load_state_dict(best[1])
        nets.append(net.eval())
        infos.append(dict(best_epoch=best[2], best_val=best[0], history=hist, seconds=time.time() - t0))
        log(f"  [{kind}] member {k}: val {best[0]:.4f} at epoch {best[2]}/{ep} ({time.time() - t0:.0f}s)")
    return WorldModelEnsemble(kind, mcfg, norm, nets, dict(members=infos, train_seconds=time.time() - t_all,
                                                           n_train=N, n_val=len(va["X"]), event_pos_weight=pw.tolist(),
                                                           device=dev))


@torch.no_grad()
def _val(net, V, st, pos_w, ew, dim, bs=8192):
    net.eval()
    tot = 0.0
    for i in range(0, len(V["X"]), bs):
        x = V["X"][i:i + bs][:, :dim]
        out = net(x, (x[:, :STATE_DIM] - st["s_mean"]) / st["s_std"], (V["A"][i:i + bs] - st["a_mean"]) / st["a_std"])
        tot += float(loss_fn(out, targets(x, V["Y8"][i:i + bs], V["Y16"][i:i + bs], st), V["E"][i:i + bs], pos_w, ew)) * len(x)
    return tot / len(V["X"])


# ---------------------------------------------------------------------- evaluation on held-out branching data
def predict_all(ens, X, A, bs: int = 4096) -> dict:
    ps = [ens.predict(X[i:i + bs], A[i:i + bs]) for i in range(0, len(X), bs)]
    return {k: np.concatenate([p[k] for p in ps]) for k in ("state8", "state16", "events", "uncertainty")}


def evaluate(ens, D: dict, weights: dict) -> dict:
    """Held-out metrics from PERCEIVED inputs against the true outcome, plus how well the model ranks actions."""
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    from visor.planning.scorer import progress
    p = predict_all(ens, D["X"], D["A"])
    c = lambda S: S[:, ROBOT_DIM:ROBOT_DIM + 21].reshape(-1, 3, CUBE_DIM)
    r: dict = dict(n=len(D["X"]), kind=ens.kind, params=ens.n_params, members=len(ens.members))
    for h, k in ((8, "state8"), (16, "state16")):
        Y = D[f"Y{h}"]
        mv = np.linalg.norm(c(Y)[..., :3] - c(D["Xg"])[..., :3], axis=-1) > 0.005
        e = 1000 * np.linalg.norm(c(p[k])[..., :3] - c(Y)[..., :3], axis=-1)
        n0 = 1000 * np.linalg.norm(c(D["X"])[..., :3] - c(Y)[..., :3], axis=-1)
        r[f"H{h}"] = dict(moving_mm=float(e[mv].mean()), moving_median_mm=float(np.median(e[mv])),
                          resting_mm=float(e[~mv].mean()), nothing_moves_mm=float(n0[mv].mean()), n_moving=int(mv.sum()))
        r[f"H{h}"]["gripper_mm"] = float(1000 * np.linalg.norm(p[k][:, 6:9] - Y[:, 6:9], axis=1).mean())
    r["auroc"] = {n: float(roc_auc_score(D["E"][:, i], p["events"][:, i])) if 0 < D["E"][:, i].sum() < len(p["events"])
                  else None for i, n in enumerate(("grasp", "place", "collision", "drop"))}
    r["held_acc16"] = float(((c(p["state16"])[..., 3] > .5) == (c(D["Y16"])[..., 3] > .5)).mean())
    err = np.linalg.norm(c(p["state16"])[..., :3] - c(D["Y16"])[..., :3], axis=-1).max(1)
    r["rho_uncertainty_error"] = float(spearmanr(p["uncertainty"], err)[0])
    # action ranking: within each decision (same state, several actions) does the predicted progress pick the action
    # whose TRUE progress is best? regret = true progress lost by following the model instead of the best action
    reg, hit, rnd = [], [], []
    order = np.argsort(D["g"], kind="stable")
    for idx in np.split(order, np.flatnonzero(np.diff(D["g"][order])) + 1):
        uns = c(D["Xg"])[idx[0], :, 4] < 0.5
        tp = progress(D["Y16"][idx], uns)
        if np.ptp(tp) < 0.05:
            continue
        pp = progress(p["state16"][idx], uns)
        b = int(np.argmax(pp))
        reg.append(tp.max() - tp[b])
        rnd.append(tp.max() - tp.mean())
        hit.append(tp[b] >= tp.max() - 0.02)
    r["ranking"] = dict(decisions=len(reg), regret=float(np.mean(reg)), random_regret=float(np.mean(rnd)),
                        picks_best=float(np.mean(hit)))
    return r


def surprise_weights(ens, D: dict, factor: float = 3.0, pct: float = 85.0) -> np.ndarray:
    """Upgrade H: windows with a large error of the previous model are sampled ``factor`` times more often."""
    p = predict_all(ens, D["X"], D["A"])
    c = lambda S: S[:, ROBOT_DIM:ROBOT_DIM + 21].reshape(-1, 3, CUBE_DIM)
    e = (np.linalg.norm(c(p["state16"])[..., :3] - c(D["Y16"])[..., :3], axis=-1)
         + 0.03 * np.abs(c(p["state16"])[..., 3] - c(D["Y16"])[..., 3])).max(1)
    return np.where(e > np.percentile(e, pct), factor, 1.0).astype(np.float32)
