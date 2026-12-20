"""Ensemble world model: normalisation, decoding to physical predictions, uncertainty, rollouts."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from visor.data.dataset import CUBE_DIM, EXT_DIM, ROBOT_DIM, STATE_DIM, Normalizer, extra_feats
from visor.models.flat_mlp import FlatMLP
from visor.models.object_centric import ObjectCentricWM


def build_model(kind: str, mcfg: dict) -> torch.nn.Module:
    if kind == "flat_mlp":
        return FlatMLP(hidden=mcfg.get("flat_hidden", 256), H=mcfg.get("horizon", 16),
                       perc=extra_feats(mcfg))
    if kind == "object_centric":
        return ObjectCentricWM(dim=mcfg.get("oc_dim", 96), heads=mcfg.get("oc_heads", 4),
                               layers=mcfg.get("oc_layers", 2), H=mcfg.get("horizon", 16),
                               perc=extra_feats(mcfg))
    raise ValueError(kind)


def n_params(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


class WorldModelEnsemble:
    def __init__(self, kind: str, mcfg: dict, norm: Normalizer, members: list[torch.nn.Module], info: dict | None = None):
        self.kind = kind
        self.mcfg = mcfg
        self.norm = norm
        self.dim = STATE_DIM + 3 * extra_feats(mcfg)
        self.members = members
        for m in self.members:
            m.eval()
        self.info = info or {}
        st = norm.stats
        self.t = {k: torch.as_tensor(np.asarray(v), dtype=torch.float32) for k, v in st.items()}
        self.checkpoint_id = self.info.get("checkpoint_id", "untracked")
        # event heads were trained with class-weighted BCE (pos_weight w): undo the induced prior shift so the
        # planner sees calibrated probabilities: p = sigmoid(logit - log w). Ranking (AUROC) is unchanged.
        pw = self.info.get("event_pos_weight")
        self.logit_shift = torch.log(torch.as_tensor(pw, dtype=torch.float32)) if pw is not None else torch.zeros(4)

    # ------------------------------------------------------------------ io
    def save(self, path: str) -> str:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(kind=self.kind, mcfg=self.mcfg, norm=self.norm.to_json(),
                        members=[m.state_dict() for m in self.members], info=self.info), path)
        h = file_hash(path)
        return h

    @staticmethod
    def load(path: str) -> "WorldModelEnsemble":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        members = []
        for sd in ck["members"]:
            m = build_model(ck["kind"], ck["mcfg"])
            m.load_state_dict(sd)
            members.append(m)
        info = ck.get("info", {})
        info["checkpoint_id"] = file_hash(path)
        return WorldModelEnsemble(ck["kind"], ck["mcfg"], Normalizer.from_json(ck["norm"]), members, info)

    @property
    def n_params(self) -> int:
        return n_params(self.members[0])

    # ------------------------------------------------------------------ core
    def normalize(self, s_raw: torch.Tensor, a_raw: torch.Tensor):
        s_n = (s_raw[:, :STATE_DIM] - self.t["s_mean"]) / self.t["s_std"]
        a_n = (a_raw - self.t["a_mean"]) / self.t["a_std"]
        return s_n, a_n

    def decode(self, s_raw: torch.Tensor, out: dict, h: int) -> torch.Tensor:
        """Predicted raw state at horizon h (8 or 16): flags become probabilities."""
        B = s_raw.shape[0]
        robot = s_raw[:, :ROBOT_DIM] + out[f"robot_d{h}"] * self.t["d_robot_std"]
        cubes = s_raw[:, ROBOT_DIM:ROBOT_DIM + 21].view(B, 3, CUBE_DIM)
        bins = s_raw[:, ROBOT_DIM + 21:STATE_DIM].view(B, 3, 2)
        pos = cubes[:, :, :3] + out[f"cube_d{h}"] * self.t["d_cube_std"]
        held = torch.sigmoid(out[f"held{h}"])
        corr = torch.sigmoid(out[f"corr{h}"])
        rel = bins - pos[:, :, :2]
        newc = torch.cat([pos, held[..., None], corr[..., None], rel], -1)
        return torch.cat([robot, newc.flatten(1), bins.flatten(1)], 1)

    @torch.no_grad()
    def predict(self, states: np.ndarray, actions: np.ndarray, members: list[int] | None = None) -> dict:
        """states (N,36) raw, actions (N,16,6) joint-target DELTAS. Returns numpy predictions.

        Output: state8/state16 (ensemble mean), cube16_all (M,N,3,3), events (N,4) mean probs,
        events_all (M,N,4), uncertainty (N,) = mean ensemble std of cube xyz at +16 (m) + event-prob variance.
        """
        s = torch.as_tensor(fit_dim(states, self.dim), dtype=torch.float32)
        a = torch.as_tensor(np.asarray(actions), dtype=torch.float32)
        s_n, a_n = self.normalize(s, a)
        idx = range(len(self.members)) if members is None else members
        s8, s16, ev = [], [], []
        for k in idx:
            out = self.members[k](s, s_n, a_n)
            s8.append(self.decode(s, out, 8))
            s16.append(self.decode(s, out, 16))
            ev.append(torch.sigmoid(out["events"] - self.logit_shift))
        s8, s16, ev = torch.stack(s8), torch.stack(s16), torch.stack(ev)
        cube16 = s16[:, :, ROBOT_DIM:ROBOT_DIM + 21].reshape(s16.shape[0], s16.shape[1], 3, CUBE_DIM)[..., :3]
        pos_std = cube16.std(0).norm(dim=-1).mean(-1) if len(idx) > 1 else torch.zeros(s.shape[0])
        ev_var = ev.var(0).mean(-1) if len(idx) > 1 else torch.zeros(s.shape[0])
        return dict(state8=s8.mean(0).numpy(), state16=s16.mean(0).numpy(), state16_all=s16.numpy(),
                    cube16_all=cube16.numpy(), events=ev.mean(0).numpy(), events_all=ev.numpy(),
                    pos_std=pos_std.numpy(), ev_var=ev_var.numpy(),
                    uncertainty=(pos_std + 0.05 * ev_var).numpy())

    @torch.no_grad()
    def rollout(self, state: np.ndarray, action_chunks: list[np.ndarray], q_now: np.ndarray) -> list[np.ndarray]:
        """Autoregressive multi-chunk rollout (e.g. H=32 = two chained 16-step chunks).

        ``action_chunks`` are ABSOLUTE joint targets (N,16,6); deltas are taken w.r.t. the predicted joints.
        """
        s = np.asarray(state, np.float32)
        q = np.asarray(q_now, np.float32)
        outs = []
        for ch in action_chunks:
            p = self.predict(s, ch - q[:, None, :])
            s = p["state16"].copy()
            # flags: keep probabilities thresholded for the next input
            for i in range(3):
                o = ROBOT_DIM + i * CUBE_DIM
                s[:, o + 3:o + 5] = (s[:, o + 3:o + 5] > 0.5).astype(np.float32)
            q = s[:, :6]
            outs.append(s)
        return outs


def fit_dim(states: np.ndarray, dim: int) -> np.ndarray:
    """Give perception-aware models their 42-d input from a 36-d state (age 0, visible) and drop extras otherwise."""
    s = np.asarray(states, np.float32)
    if s.shape[1] == dim:
        return s
    if s.shape[1] > dim:
        return s[:, :dim]
    if s.shape[1] < EXT_DIM:
        s = np.concatenate([s[:, :STATE_DIM], np.zeros((len(s), 3), np.float32), np.ones((len(s), 3), np.float32)], 1)
    if dim > EXT_DIM:                          # wrist features: nothing seen from the wrist, sigma 2 mm
        s = np.concatenate([s, np.zeros((len(s), 12), np.float32), np.full((len(s), 3), 0.2, np.float32)], 1)
    return s


def file_hash(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]
