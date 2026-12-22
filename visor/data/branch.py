"""Counterfactual branching data (v3): what each of several different actions does from the SAME state.

The planner compares candidates, so the world model must tell actions apart, not only continue demonstrations. At every
decision of an episode the simulator is snapshotted and, besides the action that will be executed, ``k`` other candidates
from the planner's own generator are executed for 16 control steps; their true outcomes are recorded and the state is
restored. Episodes are driven by the scripted expert (with injected failures and exploration) or by the current planner
(on-policy), under domain randomisation, all six scene conditions and the disturbance types of the suite.

One file per episode: X (perceived state, 42-d), Xg (true state, 36-d), A (16 x 6 deltas), Y8, Y16 (true states), E
(events), g (decision index), kind, src, meta. Everything is in the planner's calibrated base frame.
"""
from __future__ import annotations

import json
import os
import time
import traceback
from pathlib import Path

import numpy as np

from visor.data.dataset import events_in_window, state_ext, state_vector, state_wrist

SRC = ("executed", "branch")


class BranchRecorder:
    def __init__(self, k: int = 6, seed: int = 0, execute_steps: int = 8, bump: int = 0):
        self.k, self.rng, self.exe = k, np.random.default_rng(seed), execute_steps
        self.bump = bump              # v4: so many of the k are candidates bent towards walls, cubes and the table
        self.rows: list = []
        self.n = 0
        self.touch: list = []

    # ---- ground truth in the planner's frame
    def _truth(self, ag) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sc, est = ag.sc.scene, ag.est
        q = sc.joints()
        held, in_bin = sc.held(), sc.in_bin()
        bins = est.world_to_base(np.c_[sc.bin_xy(), np.zeros(3)])[:, :2]
        s = state_vector(q, ag.sc.ik.fk(q[:5])[0], est.world_to_base(sc.cube_pos()), held, in_bin, bins)
        return s, held, in_bin

    def roll(self, ag, chunk: np.ndarray):
        """Execute ``chunk`` through the same safety filter from the current state; returns (Y8, Y16, events, touch)."""
        sc, sf = ag.sc.scene, ag.safety
        saved = (sf.estop, dict(sf.counts), sf.v_prev.copy())
        S, H, B, C = [], [], [], []
        s, h, b = self._truth(ag)
        S.append(s), H.append(h), B.append(b)
        for t in range(16):
            safe, _ = sf.filter(sc.ctrl, chunk[t])
            C.append(bool(sc.step(safe)["collision"]))
            s, h, b = self._truth(ag)
            S.append(s), H.append(h), B.append(b)
            q = s[5]
            self.touch.append((q, sc.ctrl[5], sc.d.qvel[5], sc.d.actuator_force[5], s[8], sc.jaw_contact_type()))
        sf.estop, sf.counts, sf.v_prev = saved
        return S[8], S[16], events_in_window(np.array(H), np.array(B), np.array(C), 0)

    def __call__(self, ag, best, info, obs, g) -> None:
        """``agent.on_decision`` hook: the scene is in the pre-execution state."""
        sc = ag.sc.scene
        q = obs.joints
        X = state_wrist(obs, g, ag.sc.ik.fk(np.asarray(q)[:5])[1]) if getattr(ag, "wrist", None) is not None else state_ext(obs, g)
        Xg, _, _ = self._truth(ag)
        pool = ag.gen.generate(obs, ag.sc.ctrl.copy(), self.rng, None, n=32)
        by: dict = {}
        for c in pool:
            by.setdefault((c.kind, c.cube, c.bin), []).append(c)
        keys = list(by)
        self.rng.shuffle(keys)
        picks = [by[tuple(k) if not isinstance(k, tuple) else k][int(self.rng.integers(len(by[tuple(k)])))]
                 for k in (keys * 3)[: self.k]]
        near = [c for c in pool if c.kind in ("descend", "place", "grasp", "release")]      # the decisive actions
        if near:
            picks[-1] = near[int(self.rng.integers(len(near)))]
        todo = [(np.asarray(c.chunk, float), c.kind) for c in [best] + picks]
        for _ in range(self.bump):
            c = (near or pool)[int(self.rng.integers(len(near or pool)))]
            ch = np.array(c.chunk, float)
            off = self.rng.normal(0, 1, 4)
            off *= self.rng.uniform(0.04, 0.22) / np.linalg.norm(off)
            ch[:, :4] += off * np.minimum(1.0, np.arange(1, len(ch) + 1) / 8.0)[:, None]
            todo.append((ch, "bump"))
        snap = sc.snapshot()
        for j, (ch, kind) in enumerate(todo):
            y8, y16, ev = self.roll(ag, ch)
            self.rows.append((X, Xg, (ch - q[None]).astype(np.float32), y8, y16, ev, self.n, kind, int(j > 0)))
            sc.restore(snap)
        self.n += 1

    def arrays(self) -> dict:
        z = list(zip(*self.rows))
        return dict(X=np.array(z[0], np.float32), Xg=np.array(z[1], np.float32), A=np.array(z[2], np.float32),
                    Y8=np.array(z[3], np.float32), Y16=np.array(z[4], np.float32), E=np.array(z[5], np.float32),
                    g=np.array(z[6], np.int32), kind=np.array(z[7]), src=np.array(z[8], np.int8),
                    touch=np.array(self.touch, np.float32)[::4])


_W: dict = {}


def _init(cfg, ckpt):
    import torch

    torch.set_num_threads(1)
    from visor.models.ensemble import WorldModelEnsemble
    from visor.sim.domain_rand import DomainRandomizer
    from visor.sim.scene import Scene

    sc = Scene()
    _W.update(cfg=cfg, sc=sc, wm=WorldModelEnsemble.load(ckpt) if ckpt else None, dr=DomainRandomizer(sc),
              cam=sc.camera_params())


def _job(a: dict):
    path = Path(a["out"]) / f"ep_{a['idx']:05d}.npz"
    if path.exists():
        return None
    from visor.planning.mpc import VisorAgent
    from visor.sim.disturb import Disturber
    from visor.sim.domain_rand import Domain
    from visor.sim.randomize import sample_scene
    from visor.sim.scene import make_reach_check
    sc, seed = _W["sc"], a["seed"]
    rng = np.random.default_rng(seed + 5)
    try:
        _W["dr"].apply(None)
        sc.cam_override = None
        scfg = sample_scene(seed, a["cond"], make_reach_check(sc))
        dom = Domain.random(rng) if a["dr"] else None
        _W["dr"].apply(dom)
        sc.cam_override = _W["cam"] if dom else None
        up = dict(_W["cfg"].get("upgrades", {}), pipeline=False, **a.get("upgrades", {}))
        cfg = dict(_W["cfg"], planner=dict(_W["cfg"]["planner"], max_plan_steps=a.get("max_steps", 70), early_look=False), upgrades=up)
        ag = VisorAgent(sc, cfg, _W["wm"] if a["mode"] == "full" else None, mode=a["mode"], seed=seed)
        if a["mode"] == "scripted":
            ag.expert.failure_rate, ag.expert.explore_rate = 0.18, 0.15
        else:
            ag.explore_eps = a["eps"]
        if a.get("disturb"):
            ag.disturber = Disturber(a["disturb"], seed)
        rec = BranchRecorder(a["k"], seed + 9, bump=a.get("bump", 0))
        ag.on_decision = rec
        s = ag.run_episode(scfg, a["idx"])
        out = rec.arrays()
        meta = dict(seed=seed, condition=a["cond"], disturb=a.get("disturb"), mode=a["mode"], source=a["mode"],
                    scene_config_id=scfg.config_id(), success=s["success"], n_sorted=s["cubes_correct"],
                    domain=dom.to_dict() if dom else None, n=len(out["X"]))
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, meta=np.array(json.dumps(meta)), **out)
        os.replace(tmp, path)
        return meta
    except Exception:
        traceback.print_exc()
        return dict(seed=seed, error=True)
    finally:
        if a.get("disturb"):
            from visor.sim.disturb import Disturber as D
            D("occlusion", 0).restore(sc)


def plan_jobs(n: int, seed0: int, out: str, cfg: dict, frac_full: float, k: int, eps: float, bump: int = 0) -> list[dict]:
    """Half of the episodes start or run with a disturbance; 60 % use a randomised domain. With ``bump`` (v4) a further
    fifth starts in one of the wrist-critical situations (rim, corner, near edge, ...)."""
    from visor.sim.disturb import TYPES, WRIST_TYPES
    rng = np.random.default_rng(seed0)
    w = cfg["data"]["condition_weights"]
    conds, p = list(w), np.array(list(w.values()), float)
    jobs = []
    for i in range(n):
        dist = str(rng.choice(TYPES, p=[.18, .15, .12, .1, .15, .2, .05, .05])) if rng.random() < 0.45 else None
        if bump and rng.random() < 0.25:
            dist = str(rng.choice(WRIST_TYPES, p=[.25, .15, .25, .1, .1, .15]))
        jobs.append(dict(bump=bump, seed=seed0 + i, idx=i, out=out, cond=str(rng.choice(conds, p=p / p.sum())), disturb=dist,
                         mode="full" if rng.random() < frac_full else "scripted", dr=bool(rng.random() < 0.6), k=k,
                         eps=eps))
    return jobs


def collect(cfg: dict, n: int, out: str, seed0: int, ckpt: str | None, frac_full: float = 0.5, k: int = 6,
            eps: float = 0.15, workers: int = 10, bump: int = 0) -> list[dict]:
    from multiprocessing import Pool
    Path(out).mkdir(parents=True, exist_ok=True)
    jobs = plan_jobs(n, seed0, out, cfg, frac_full, k, eps, bump)
    metas, t0 = [], time.time()
    with Pool(workers, initializer=_init, initargs=(cfg, ckpt)) as pool:
        for i, m in enumerate(pool.imap_unordered(_job, jobs)):
            if m:
                metas.append(m)
            if (i + 1) % 50 == 0 or i + 1 == len(jobs):
                ok = [m for m in metas if not m.get("error")]
                print(f"[branch] {i + 1}/{len(jobs)} episodes, {sum(m['n'] for m in ok)} samples, full sorts "
                      f"{sum(m['success'] for m in ok)}/{len(ok)}, errors {len(metas) - len(ok)} "
                      f"({time.time() - t0:.0f}s)", flush=True)
    return metas
