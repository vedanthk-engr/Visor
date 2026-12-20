"""World-model dataset: (state_t, action chunk) -> (state_{t+8}, state_{t+16}, events in [t, t+16)).

State (robot base frame, see ``state_from_*``):
  robot  (9): 6 joint positions (incl. jaw) + grasp-site xyz (forward kinematics)
  cube i (7): xyz, held, in-correct-bin, (matching bin xy - cube xy)   [colour enters only via matching]
  bin j  (2): xy
Action: 16 future joint targets as deltas from the current joints (16 x 6), normalised per joint.
Targets: deltas of robot (9) and cube xyz at +8 and +16, held / in-correct-bin at +8 and +16,
         events: grasp_success, place_success, collision, drop within the chunk.

The train/val/test split is by WHOLE EPISODE (every episode has its own scene
configuration), stratified by condition — adjacent frames never cross splits.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

H = 16
MID = 8
ROBOT_DIM = 9
CUBE_DIM = 7
BIN_DIM = 2
STATE_DIM = ROBOT_DIM + 3 * CUBE_DIM + 3 * BIN_DIM  # 36
EVENTS = ["grasp_success", "place_success", "collision", "drop"]


# ---------------------------------------------------------------------- state vectors
def state_vector(q, grasp_pos, cube_pos, held, in_bin, bin_xy) -> np.ndarray:
    """Assemble the flat state (works for a single state or a leading batch dim)."""
    q = np.asarray(q, np.float32)
    batch = q.shape[:-1]
    cube_pos = np.asarray(cube_pos, np.float32)
    bin_xy = np.asarray(bin_xy, np.float32)
    held = np.asarray(held, np.float32)
    corr = np.stack([np.asarray(in_bin)[..., i, i] for i in range(3)], -1).astype(np.float32)
    rel = bin_xy - cube_pos[..., :2]
    cubes = np.concatenate([cube_pos, held[..., None], corr[..., None], rel], -1)  # (...,3,7)
    return np.concatenate([q, np.asarray(grasp_pos, np.float32), cubes.reshape(*batch, 21), bin_xy.reshape(*batch, 6)], -1)


def split_state(s):
    """Inverse view of :func:`state_vector` (numpy or torch)."""
    robot = s[..., :ROBOT_DIM]
    cubes = s[..., ROBOT_DIM:ROBOT_DIM + 21].reshape(*s.shape[:-1], 3, CUBE_DIM)
    bins = s[..., ROBOT_DIM + 21:].reshape(*s.shape[:-1], 3, BIN_DIM)
    return robot, cubes, bins


def state_from_obs(obs, grasp_pos) -> np.ndarray:
    return state_vector(obs.joints, grasp_pos, obs.cube_pos, obs.held, obs.in_bin, obs.bin_xy)


EXT_DIM = STATE_DIM + 6        # upgrade G: + observation age (3, scaled to 0-1) and visibility (3)


def state_ext(obs, grasp_pos) -> np.ndarray:
    """36-d state + per-cube observation age and visibility (perception-aware models)."""
    age = np.asarray(obs.extra.get("age", np.zeros(3)), np.float32)
    return np.concatenate([state_from_obs(obs, grasp_pos), np.minimum(age, 20) / 20.0,
                           np.asarray(obs.cube_visible, np.float32)]).astype(np.float32)


WRIST_DIM = EXT_DIM + 15       # v4 overhead_wrist: + per cube wrist_visible, held_visual, offset along / across the jaw, sigma


def extra_feats(mcfg: dict) -> int:
    """Perception features per cube that a model expects besides the 36-d state."""
    return (2 if mcfg.get("perc_feats") else 0) + (5 if mcfg.get("wrist_feats") else 0)


def state_wrist(obs, grasp_pos, R) -> np.ndarray:
    """57-d input of the overhead_wrist models. ``R``: rotation of the gripper (forward kinematics, jaw axis = column 0).
    Without a wrist picture the features say so: nothing visible, the sigma of the overhead camera."""
    w = obs.extra.get("wrist")
    vis = np.zeros(3) if w is None else np.asarray(w["visible"], float)
    held = np.zeros(3) if w is None else np.asarray(w["held"], float)
    sig = np.full(3, 0.002) if w is None else np.asarray(w["sigma"], float)
    u = np.array([R[0, 0], R[1, 0]]) / max(1e-6, float(np.hypot(R[0, 0], R[1, 0])))
    d = np.asarray(obs.cube_pos)[:, :2] - np.asarray(grasp_pos)[:2]
    al, ac = d @ u, d @ np.array([-u[1], u[0]])
    return np.concatenate([state_ext(obs, grasp_pos), vis, held, np.clip(al * vis, -0.1, 0.1) * 10, np.clip(ac * vis, -0.1, 0.1) * 10,
                           np.minimum(sig, 0.02) * 100]).astype(np.float32)


# ---------------------------------------------------------------------- episode -> samples
def episode_arrays(z) -> dict:
    T = len(z["target"])
    bin_xy = None
    # bins are static: take them from the scene config expressed in the base frame
    meta = json.loads(str(z["meta"]))
    sc = meta["scene_config"]
    bx, by, byaw = sc["base"]
    c, s_ = np.cos(byaw), np.sin(byaw)
    b = np.array(sc["bin_xy"]) - np.array([bx, by])
    bin_xy = np.stack([c * b[:, 0] + s_ * b[:, 1], -s_ * b[:, 0] + c * b[:, 1]], -1)
    S = state_vector(z["q"], z["grasp_pos"], z["cube_pos"], z["held"], z["in_bin"],
                     np.broadcast_to(bin_xy, (T + 1, 3, 2)))
    return dict(S=S, target=z["target"].astype(np.float32), q=z["q"].astype(np.float32),
                held=z["held"].astype(bool), in_bin=z["in_bin"].astype(bool),
                collision=z["collision"].astype(bool), meta=meta, T=T)


def events_in_window(held, in_bin, collision, t, h=H) -> np.ndarray:
    """Outcome labels for the chunk [t, t+h)."""
    hs = held[t:t + h + 1]                   # (h+1, 3)
    corr = np.stack([in_bin[t:t + h + 1, i, i] for i in range(3)], -1)
    anybin = in_bin[t:t + h + 1].any(-1)
    grasp = bool(np.any(~hs[0] & hs[-1]))
    place = bool(corr[-1].sum() > corr[0].sum())
    coll = bool(collision[t:t + h].any())
    was_held = hs[:-1].any(0)
    drop = bool(np.any(was_held & ~hs[-1] & ~anybin[-1]))
    return np.array([grasp, place, coll, drop], np.float32)


def make_samples(ep: dict, stride: int = 2) -> dict:
    S, tgt, T = ep["S"], ep["target"], ep["T"]
    idx = np.arange(0, T - H + 1, stride)
    X = S[idx]
    A = np.stack([tgt[t:t + H] - ep["q"][t] for t in idx])            # (N,16,6) deltas from current joints
    Y8 = S[idx + MID]
    Y16 = S[idx + H]
    E = np.stack([events_in_window(ep["held"], ep["in_bin"], ep["collision"], t) for t in idx])
    return dict(X=X, A=A.astype(np.float32), Y8=Y8, Y16=Y16, E=E, t=idx)


# ---------------------------------------------------------------------- split & index
def build_index(ep_dir="data/episodes", split=(0.7, 0.15, 0.15), seed: int = 0) -> dict:
    """Episode-level split. ``ep_dir`` may be a list of sources (expert demos, on-policy data);
    each source is split separately (stratified by condition) so adding a source never moves an
    existing episode to a different split."""
    dirs = [ep_dir] if isinstance(ep_dir, str) else list(ep_dir)
    entries = []
    for d in dirs:
        src = []
        for f in sorted(Path(d).glob("ep_*.npz")):
            with np.load(f, allow_pickle=False) as z:
                m = json.loads(str(z["meta"]))
            src.append(dict(file=str(f).replace("\\", "/"), seed=m["seed"], condition=m["condition"],
                            scene_config_id=m["scene_config_id"], success=m["success"], steps=m["steps"],
                            source=m.get("source", "expert")))
        rng = np.random.default_rng(seed)
        by = {}
        for e in src:
            by.setdefault(e["condition"], []).append(e)
        for cond, es in by.items():
            order = rng.permutation(len(es))
            n_tr = int(round(split[0] * len(es)))
            n_va = int(round(split[1] * len(es)))
            for k, o in enumerate(order):
                es[o]["split"] = "train" if k < n_tr else "val" if k < n_tr + n_va else "test"
        entries += src
    # sanity: no scene configuration in two splits
    cfg_split = {}
    for e in entries:
        assert cfg_split.setdefault(e["scene_config_id"], e["split"]) == e["split"]
    idx = dict(episodes=entries, split_rule="by whole episode / scene configuration, stratified by condition, per source",
               counts={s: sum(e["split"] == s for e in entries) for s in ("train", "val", "test")},
               counts_by_source={src: {s: sum(e["split"] == s and e["source"] == src for e in entries)
                                       for s in ("train", "val", "test")} for src in sorted({e["source"] for e in entries})})
    return idx


def load_split(index: dict, split: str, stride: int = 2) -> dict:
    parts = []
    for e in index["episodes"]:
        if e["split"] != split:
            continue
        with np.load(e["file"], allow_pickle=False) as z:
            ep = episode_arrays(z)
        smp = make_samples(ep, stride)
        smp["ep"] = np.full(len(smp["t"]), e["seed"])
        smp["cond"] = np.array([e["condition"]] * len(smp["t"]))
        parts.append(smp)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


# ---------------------------------------------------------------------- normalisation
class Normalizer:
    """Per-feature standardisation for states, actions and state deltas (saved with the checkpoint)."""

    def __init__(self, stats: dict | None = None):
        self.stats = stats

    def fit(self, d: dict) -> "Normalizer":
        X, A = d["X"], d["A"]
        D8, D16 = d["Y8"] - X, d["Y16"] - X
        s_mean, s_std = X.mean(0), X.std(0) + 1e-6
        # flags (held / in-correct-bin) stay raw 0/1
        for i in range(3):
            o = ROBOT_DIM + i * CUBE_DIM
            s_mean[o + 3:o + 5], s_std[o + 3:o + 5] = 0.0, 1.0
        # share cube statistics across the 3 cubes and bins across 3 bins (colour-agnostic)
        c = slice(ROBOT_DIM, ROBOT_DIM + 21)
        cm = s_mean[c].reshape(3, 7).mean(0)
        cs = s_std[c].reshape(3, 7).mean(0)
        cm[3:5], cs[3:5] = 0, 1
        s_mean[c], s_std[c] = np.tile(cm, 3), np.tile(cs, 3)
        b = slice(ROBOT_DIM + 21, STATE_DIM)
        s_mean[b], s_std[b] = np.tile(s_mean[b].reshape(3, 2).mean(0), 3), np.tile(s_std[b].reshape(3, 2).mean(0), 3)
        a_mean = A.reshape(-1, 6).mean(0)
        a_std = A.reshape(-1, 6).std(0) + 1e-6
        # delta scales: robot per-feature, cube xyz shared across cubes
        d_std = np.concatenate([D8, D16]).std(0) + 1e-6
        cub = np.concatenate([D8, D16])[:, c].reshape(-1, 3, 7)[:, :, :3].reshape(-1, 3).std(0) + 1e-4
        self.stats = dict(s_mean=s_mean, s_std=s_std, a_mean=a_mean, a_std=a_std,
                          d_robot_std=d_std[:ROBOT_DIM], d_cube_std=cub)
        return self

    def to_json(self) -> dict:
        return {k: np.asarray(v).tolist() for k, v in self.stats.items()}

    @staticmethod
    def from_json(d: dict) -> "Normalizer":
        return Normalizer({k: np.asarray(v, np.float32) for k, v in d.items()})
