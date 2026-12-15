"""Upgrade B — learned value head.

V(s) = expected discounted number of cubes that will still become sorted from state s (hindsight labels: reward
+1 at every control step where the count of correctly sorted cubes increases, gamma per control step). Failed and
looping episodes therefore get low values without any hand-made "steps-to-go" censoring. Used by the planner as
``score += w_value * V(predicted state at +16)``: a far-sighted term on top of the 16-step predicted progress.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from visor.data.dataset import STATE_DIM, episode_arrays

GAMMA = 0.995


def returns(in_bin: np.ndarray, gamma: float = GAMMA) -> np.ndarray:
    sorted_n = np.stack([in_bin[:, i, i] for i in range(3)], -1).sum(-1).astype(np.float32)
    r = np.maximum(np.diff(sorted_n, prepend=sorted_n[0]), 0.0)
    G = np.zeros_like(r)
    acc = 0.0
    for t in range(len(r) - 1, -1, -1):
        acc = r[t] + gamma * acc
        G[t] = acc
    return np.r_[G[1:], 0.0].astype(np.float32)       # value of s_t = rewards from t+1 on


class ValueNet(nn.Module):
    def __init__(self, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(STATE_DIM, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class ValueHead:
    def __init__(self, net: ValueNet, mu, sd, info=None):
        self.net, self.mu, self.sd, self.info = net.eval(), mu, sd, info or {}

    @torch.no_grad()
    def __call__(self, S: np.ndarray) -> np.ndarray:
        x = (np.atleast_2d(S).astype(np.float32) - self.mu) / self.sd
        return self.net(torch.as_tensor(x)).numpy()

    def save(self, path) -> None:
        torch.save(dict(state=self.net.state_dict(), mu=self.mu, sd=self.sd, info=self.info), path)

    @staticmethod
    def load(path) -> "ValueHead | None":
        if not Path(path).exists():
            return None
        d = torch.load(path, map_location="cpu", weights_only=False)
        net = ValueNet()
        net.load_state_dict(d["state"])
        return ValueHead(net, d["mu"], d["sd"], d.get("info"))


def load_value_data(index: dict, split: str, stride: int = 2):
    X, Y = [], []
    for e in index["episodes"]:
        if e["split"] != split:
            continue
        with np.load(e["file"], allow_pickle=False) as z:
            ep = episode_arrays(z)
        G = returns(ep["in_bin"])
        X.append(ep["S"][::stride])
        Y.append(G[::stride])
    return np.concatenate(X).astype(np.float32), np.concatenate(Y).astype(np.float32)


def train_value(index: dict | None, epochs: int = 30, seed: int = 0, input_noise: float = 0.004,
                dirs: list[str] | None = None) -> ValueHead:
    """Fit V on v2 episodes (``index``) or, when ``dirs`` is given, on v3 branching data."""
    torch.manual_seed(seed)
    load = (lambda s: load_branch_values(dirs, s)) if dirs else (lambda s: load_value_data(index, s))
    (Xtr, ytr), (Xva, yva) = load("train"), load("val")
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    net = ValueNet()
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    xt, yt = torch.as_tensor(Xtr), torch.as_tensor(ytr)
    xv, yv = torch.as_tensor((Xva - mu) / sd), torch.as_tensor(yva)
    mu_t, sd_t = torch.as_tensor(mu), torch.as_tensor(sd)
    best, best_state = float("inf"), None
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(xt))
        for k in range(0, len(xt), 1024):
            b = perm[k:k + 1024]
            x = xt[b] + torch.randn_like(xt[b]) * input_noise          # perception-like noise on states
            opt.zero_grad()
            ((net((x - mu_t) / sd_t) - yt[b]) ** 2).mean().backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(((net(xv) - yv) ** 2).mean())
        if vl < best:
            best, best_state = vl, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    with torch.no_grad():
        pred = net(xv).numpy()
    r = float(np.corrcoef(pred, yva)[0, 1])
    return ValueHead(net, mu, sd, dict(val_mse=best, val_var=float(yva.var()), val_corr=r, n_train=len(Xtr),
                                       gamma=GAMMA))


def load_branch_values(dirs: list[str], split: str, stride: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """v3: (perceived state, value) of every decision of the branching-data episodes. Whole episodes belong to one
    split, the same one the world model uses. One decision = ``stride`` control steps."""
    import json

    from visor.train.train_v3 import split_of
    X, Y = [], []
    for d in dirs:
        for f in sorted(Path(d).glob("ep_*.npz")):
            if f.name.endswith(".tmp.npz"):
                continue
            with np.load(f, allow_pickle=False) as z:
                if split_of(json.loads(str(z["meta"]))["seed"]) != split:
                    continue
                m = z["src"] == 0                               # the chunk that was really executed
                S, after, true = z["X"][m][:, :STATE_DIM], z["Y8"][m], z["Xg"][m]
            n0 = true[:, 9:30].reshape(-1, 3, 7)[:, :, 4].round().sum(1)       # correctly sorted cubes before / after
            n1 = after[:, 9:30].reshape(-1, 3, 7)[:, :, 4].round().sum(1)
            G, acc = np.zeros(len(S), np.float32), 0.0
            for t in range(len(S) - 1, -1, -1):
                acc = max(0.0, float(n1[t] - n0[t])) + GAMMA ** stride * acc
                G[t] = acc
            X.append(S), Y.append(G)
    return np.concatenate(X).astype(np.float32), np.concatenate(Y).astype(np.float32)
