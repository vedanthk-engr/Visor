"""Upgrade A — proprioceptive touch: what is between / under the gripper fingers, from the gripper servo alone.

Features (all available on the real SO-101 at 20 Hz): jaw position, jaw command, jaw position error, jaw velocity,
gripper servo load (fraction of stall torque) and gripper height from forward kinematics. A small MLP predicts the
contact type {none, cube, bin_wall, table}; labels come from MuJoCo contacts in the sim episodes
(``Scene.jaw_contact_type``). Training adds a noise model matched to ``MockRobot`` (encoder noise + 4096-tick
quantisation, load noise). The held-cube logic uses it: a jaw that is blocked open while commanded closed is only read
as "holding a cube" if touch does not say it is stopped by a bin wall or the table.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

CONTACT_TYPES = ("none", "cube", "bin_wall", "table")
STALL_TORQUE_NM = 2.94
N_FEAT = 6


def features(jaw_q, jaw_cmd, jaw_qd, jaw_load, grasp_z) -> np.ndarray:
    jaw_q, jaw_cmd = np.asarray(jaw_q, np.float32), np.asarray(jaw_cmd, np.float32)
    return np.stack([jaw_q, jaw_cmd, jaw_cmd - jaw_q, np.asarray(jaw_qd, np.float32),
                     np.asarray(jaw_load, np.float32), np.asarray(grasp_z, np.float32) * 10.0], -1)


class TouchNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_FEAT, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 4))

    def forward(self, x):
        return self.net(x)


class TouchSensor:
    """Runtime wrapper: ``probs(jaw_q, jaw_cmd, jaw_qd, jaw_load, grasp_z) -> (4,)``."""

    def __init__(self, net: TouchNet, mu: np.ndarray, sd: np.ndarray):
        self.net, self.mu, self.sd = net.eval(), mu, sd

    @staticmethod
    def load(path: str | Path = "checkpoints/v3/touch.pt") -> "TouchSensor | None":
        p = Path(path)
        if not p.exists():
            return None
        d = torch.load(p, map_location="cpu", weights_only=False)
        net = TouchNet()
        net.load_state_dict(d["state"])
        return TouchSensor(net, np.asarray(d["mu"], np.float32), np.asarray(d["sd"], np.float32))

    def probs(self, jaw_q, jaw_cmd, jaw_qd, jaw_load, grasp_z) -> np.ndarray:
        x = (features(jaw_q, jaw_cmd, jaw_qd, jaw_load, grasp_z) - self.mu) / self.sd
        with torch.no_grad():
            return torch.softmax(self.net(torch.as_tensor(x[None], dtype=torch.float32)), -1)[0].numpy()


# ---------------------------------------------------------------------- training
def episode_features(z, rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
    q = z["q"][:-1] if len(z["q"]) > len(z["jaw_contact"]) else z["q"]
    n = min(len(z["jaw_contact"]), len(q), len(z["act_force"]), len(z["qvel"]), len(z["jaw_cmd"]))
    jq = z["q"][:n, 5].astype(np.float32)
    load = np.clip(z["act_force"][:n, 5] / STALL_TORQUE_NM, -1, 1).astype(np.float32)
    qd = z["qvel"][:n, 5].astype(np.float32)
    if rng is not None:   # noise model matched to MockRobot / STS3215: encoder noise + quantisation, load noise
        tick = 2 * np.pi / 4096
        jq = np.round((jq + rng.normal(0, 0.0015, n)) / tick) * tick
        load = load + rng.normal(0, 0.03, n).astype(np.float32)
        qd = qd + rng.normal(0, 0.03, n).astype(np.float32)
    X = features(jq, z["jaw_cmd"][:n], qd, load, z["grasp_pos"][:n, 2])
    return X.astype(np.float32), z["jaw_contact"][:n].astype(np.int64)


def train(index: dict, out: str | Path = "checkpoints/v3/touch.pt", epochs: int = 25, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    data = {s: ([], []) for s in ("train", "val", "test")}
    for e in index["episodes"]:
        with np.load(e["file"], allow_pickle=False) as z:
            if "jaw_contact" not in z.files:
                continue
            X, y = episode_features(z, rng)
        data[e["split"]][0].append(X)
        data[e["split"]][1].append(y)
    D = {s: (np.concatenate(v[0]), np.concatenate(v[1])) for s, v in data.items() if v[0]}
    Xtr, ytr = D["train"]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    counts = np.bincount(ytr, minlength=4).astype(np.float32)
    w = torch.as_tensor(np.where(counts > 0, (counts.sum() / np.maximum(counts, 1)) ** 0.5, 0.0), dtype=torch.float32)
    net = TouchNet()
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss(weight=w)
    Xt = torch.as_tensor((Xtr - mu) / sd)
    yt = torch.as_tensor(ytr)
    for ep in range(epochs):
        perm = torch.randperm(len(Xt))
        for k in range(0, len(Xt), 512):
            b = perm[k:k + 512]
            opt.zero_grad()
            lossf(net(Xt[b]), yt[b]).backward()
            opt.step()
    sensor = TouchSensor(net, mu, sd)
    res = dict(counts_train=counts.astype(int).tolist())
    for s in ("val", "test"):
        if s not in D:
            continue
        X, y = D[s]
        with torch.no_grad():
            pred = net(torch.as_tensor((X - mu) / sd)).argmax(-1).numpy()
        cm = np.zeros((4, 4), int)
        for a, b in zip(y, pred):
            cm[a, b] += 1
        res[s] = dict(confusion=cm.tolist(), accuracy=float((pred == y).mean()),
                      recall={CONTACT_TYPES[k]: float(cm[k, k] / max(1, cm[k].sum())) for k in range(4)},
                      precision={CONTACT_TYPES[k]: float(cm[k, k] / max(1, cm[:, k].sum())) for k in range(4)},
                      wall_read_as_cube=int(cm[2, 1]), wall_total=int(cm[2].sum()))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=net.state_dict(), mu=mu, sd=sd, classes=CONTACT_TYPES, eval=res), out)
    return res
