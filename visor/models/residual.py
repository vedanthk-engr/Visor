"""Upgrade K — residual world model for sim-to-real.

The sim-trained ensemble is frozen; a small MLP predicts the real-minus-sim correction of the +8 / +16 robot and
cube positions from (state, action summary). Trained on hardware data (Mock hardware with hidden parameter gaps
now; the real arm later). ``ResidualWM`` is a drop-in replacement for :class:`WorldModelEnsemble` in the planner.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from visor.data.dataset import CUBE_DIM, ROBOT_DIM

N_OUT = 2 * (ROBOT_DIM + 9)          # (+8, +16) x (robot 9 + cube xyz 3x3)


def _features(S: np.ndarray, A: np.ndarray) -> np.ndarray:
    """State + compact action summary (chunk mean, end, net change) — enough for a smooth correction."""
    A = np.asarray(A, np.float32)
    return np.concatenate([S, A.mean(1), A[:, -1], A[:, 7]], 1).astype(np.float32)


class ResidualNet(nn.Module):
    def __init__(self, d_in: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, N_OUT))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x)


def _pack(S8: np.ndarray, S16: np.ndarray) -> np.ndarray:
    def part(S):
        return np.concatenate([S[:, :ROBOT_DIM], S[:, ROBOT_DIM:ROBOT_DIM + 21].reshape(-1, 3, CUBE_DIM)[:, :, :3]
                               .reshape(-1, 9)], 1)
    return np.concatenate([part(S8), part(S16)], 1)


def _apply(S8: np.ndarray, S16: np.ndarray, corr: np.ndarray):
    S8, S16 = S8.copy(), S16.copy()
    d = ROBOT_DIM + 9
    for S, c in ((S8, corr[:, :d]), (S16, corr[:, d:])):
        S[:, :ROBOT_DIM] += c[:, :ROBOT_DIM]
        cubes = S[:, ROBOT_DIM:ROBOT_DIM + 21].reshape(-1, 3, CUBE_DIM)
        cubes[:, :, :3] += c[:, ROBOT_DIM:].reshape(-1, 3, 3)
        cubes[:, :, 5:7] = S[:, ROBOT_DIM + 21:].reshape(-1, 3, 2) - cubes[:, :, :2]
        S[:, ROBOT_DIM:ROBOT_DIM + 21] = cubes.reshape(-1, 21)
    return S8, S16


class ResidualWM:
    """Frozen base ensemble + learned residual. Exposes the ensemble's ``predict`` interface."""

    def __init__(self, base, net: ResidualNet, mu, sd, info: dict | None = None):
        self.base, self.net, self.mu, self.sd = base, net.eval(), mu, sd
        self.info = info or {}
        self.kind = f"{base.kind}+residual"
        self.members = base.members
        self.checkpoint_id = f"{base.checkpoint_id}+res"

    def __getattr__(self, k):
        return getattr(self.base, k)

    @torch.no_grad()
    def correction(self, S, A) -> np.ndarray:
        x = (_features(S, A) - self.mu) / self.sd
        return self.net(torch.as_tensor(x)).numpy()

    def predict(self, states, actions, members=None) -> dict:
        p = self.base.predict(states, actions, members)
        p["state8"], p["state16"] = _apply(p["state8"], p["state16"], self.correction(np.asarray(states), actions))
        return p

    def save(self, path: str | Path) -> None:
        torch.save(dict(state=self.net.state_dict(), mu=self.mu, sd=self.sd, d_in=self.net.net[0].in_features,
                        info=self.info), path)

    @staticmethod
    def load(path: str | Path, base) -> "ResidualWM":
        d = torch.load(path, map_location="cpu", weights_only=False)
        net = ResidualNet(d["d_in"])
        net.load_state_dict(d["state"])
        return ResidualWM(base, net, d["mu"], d["sd"], d.get("info"))


def train_residual(base, W_tr: dict, W_va: dict, epochs: int = 200, lr: float = 1e-3, seed: int = 0,
                   wd: float = 1e-3) -> ResidualWM:
    """W: windows with S (N,36), A (N,16,6) deltas, S8, S16 (true future states on hardware)."""
    torch.manual_seed(seed)
    def prep(W):
        p = base.predict(W["S"], W["A"])
        y = _pack(W["S8"], W["S16"]) - _pack(p["state8"], p["state16"])
        return _features(W["S"], W["A"]), y.astype(np.float32)
    Xtr, ytr = prep(W_tr)
    Xva, yva = prep(W_va)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    net = ResidualNet(Xtr.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=wd)
    xt, yt = torch.as_tensor((Xtr - mu) / sd), torch.as_tensor(ytr)
    xv, yv = torch.as_tensor((Xva - mu) / sd), torch.as_tensor(yva)
    best, best_state, bad = float("inf"), None, 0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(xt))
        for k in range(0, len(xt), 256):
            b = perm[k:k + 256]
            opt.zero_grad()
            ((net(xt[b]) - yt[b]) ** 2).mean().backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(((net(xv) - yv) ** 2).mean())
        if vl < best - 1e-9:
            best, best_state, bad = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 15:
                break
    net.load_state_dict(best_state)
    with torch.no_grad():
        zero = float((yv ** 2).mean())
    return ResidualWM(base, net, mu, sd, dict(val_mse=best, val_mse_zero=zero, epochs=ep + 1, n_train=len(Xtr)))
