"""Candidate action generation.

A candidate is a parameterised primitive (kind, target cube/bin, offsets, speed)
turned into a 16-step joint-target chunk. The generator proposes candidates for
EVERY unsorted cube and EVERY bin that is relevant to the observed phase; it
does not know the "right" cube order or the right bin — which one is chosen
is decided by scoring world-model predictions.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from visor.control.primitives import HOVER_Z, JAW_IN_BIN, JAW_OPEN, ChunkBuilder
from visor.profile import V4

KINDS = ["reach", "descend", "grasp", "lift", "carry", "place", "release", "look", "home", "perturb"]


@dataclass
class Candidate:
    kind: str
    cube: int = -1
    bin: int = -1
    params: dict = field(default_factory=dict)
    chunk: np.ndarray | None = None
    id: int = -1
    source: str = "generator"        # "expert" = scripted controller's proposal (P1), "expert_var" = its perturbation
    why: str = ""                    # v4: what the wrist camera changed about this decision

    def describe(self) -> str:
        t = f"cube{self.cube}" if self.cube >= 0 else ""
        b = f"bin{self.bin}" if self.bin >= 0 else ""
        return " ".join(x for x in [self.kind, t, b] if x)

    def to_log(self) -> dict:
        return dict(id=self.id, kind=self.kind, cube=self.cube, bin=self.bin, source=self.source,
                    params={k: round(float(v), 4) for k, v in self.params.items()})


class CandidateGenerator:
    def __init__(self, builder: ChunkBuilder, n: int = 48, offset_std: float = 0.008, offset_max: float = 0.015):
        self.b = builder
        self.n = n
        self.offset_std = offset_std
        self.offset_max = offset_max
        self._grasps: dict = {}
        self._side: dict = {}            # cube -> jaw direction of the last grasp chosen for it
        # real arm (config.yaml hw.grasp_aim, measured on its own grasps): how far beside the cube's centre the fingers have to
        # aim, across the jaw, how far a sampled offset may move that aim, and how far off closing still makes sense
        self.aim = 0.0
        self.spread: float | None = None
        self.gate: float | None = None
        self.refused = 0                 # closings not offered in a row because the gripper stood beside the cube
        self.failed: list = []           # (cube, xy, yaw) of grasps that ran into something: avoided while the cube stays

    # ------------------------------------------------------------------ building
    def build(self, c: Candidate, q: np.ndarray, obs) -> Candidate:
        p = c.params
        dxy = (p.get("dx", 0.0), p.get("dy", 0.0))
        dz = p.get("dz", 0.0)
        sp = p.get("speed", 1.0)
        b = self.b
        if c.kind in ("reach", "look", "descend"):
            # v3 (P2/P3): obstacle-aware grasp = yaw + jaw opening + shift; ``yaw_flip`` picks the best grasp with the
            # jaw axis turned by 90 deg instead
            xy = obs.cube_pos[c.cube][:2]
            yaw, jaw, shift = self.grasp(obs, c.cube, flip=p.get("yaw_flip", 0) > 0.5)
            if self.spread is not None and c.kind == "descend":
                n = math.hypot(*dxy)
                if n > self.spread:
                    dxy = (dxy[0] * self.spread / n, dxy[1] * self.spread / n)
                    p.update(dx=dxy[0], dy=dxy[1])
            if self.aim:
                dxy = (dxy[0] - self.aim * math.sin(yaw), dxy[1] + self.aim * math.cos(yaw))
            dxy = (dxy[0] + shift * math.cos(yaw), dxy[1] + shift * math.sin(yaw))
            jaw = p.get("jaw", jaw)
        if c.kind in ("reach", "look"):
            c.chunk = b.approach(q, xy, yaw, dz=dz + (0.03 if c.kind == "look" else 0.0), dxy=dxy, speed=sp, jaw=jaw)
        elif c.kind == "descend":
            c.chunk = b.descend(q, xy, yaw, dz=dz, dxy=dxy, speed=sp, jaw=jaw)
        elif c.kind == "grasp":
            c.chunk = b.close_gripper(q)
        elif c.kind == "release":
            # inside a bin the jaw opens only as far as the walls allow
            g = b.site_pos(q)
            low_in_bin = g[2] < 0.05 and np.any(np.all(np.abs(np.asarray(obs.bin_xy) - g[:2]) < 0.044, axis=1))
            c.chunk = b.open_gripper(q, JAW_IN_BIN if low_in_bin else JAW_OPEN)
        elif c.kind == "lift":
            c.chunk = b.lift(q, z=HOVER_Z + 0.01 + dz, speed=sp)
        elif c.kind == "carry":
            c.chunk = b.carry_to(q, obs.bin_xy[c.bin], dxy=dxy, dz=dz, speed=sp)
        elif c.kind == "place":
            c.chunk = b.place(q, obs.bin_xy[c.bin], dxy=dxy, dz=dz, speed=sp)
        elif c.kind == "home":
            c.chunk = b.home(q, speed=sp)
        elif c.kind == "perturb":
            pass  # chunk set by the caller
        else:
            raise ValueError(c.kind)
        return c

    def grasp(self, obs, i: int, flip: bool = False) -> tuple[float, float, float]:
        """(yaw, jaw opening, shift along the jaw axis) of the best obstacle-aware grasp of cube ``i``."""
        walls = obs.extra.get("walls", obs.bin_xy)              # self-reset: the real bins (bin_xy then holds targets on the table)
        key = (i, obs.cube_pos.tobytes(), obs.cube_yaw.tobytes(), walls.tobytes(), obs.held.tobytes())
        G = self._grasps.get(key)
        if G is None:
            if len(self._grasps) > 32:
                self._grasps.clear()
            others = [obs.cube_pos[j][:2] for j in range(3) if j != i and not obs.held[j]]
            G = self.b.ik.grasp_options(obs.cube_pos[i][:2], obs.cube_yaw[i], walls, others,
                                        bin_yaw=float(obs.extra.get("bin_yaw", 0.0)))
            bad = [y for j, xy, y in self.failed if j == i and np.linalg.norm(xy - obs.cube_pos[i][:2]) < 0.010]
            last = self._side.get(i)
            if bad or last is not None:
                G = G.copy()
                for y in bad:
                    G[np.cos(G[:, 1] - y) > 0.92, 0] += 0.3
                if last is not None:         # keep the side chosen before unless another is clearly better: the yaw
                    G[np.cos(G[:, 1] - last) > 0.97, 0] -= 0.03      # estimate flickers, and the arm would dither
                G = G[np.argsort(G[:, 0], kind="stable")]
            self._side[i] = float(G[0, 1])
            self._grasps[key] = G
        g = G[0]
        if flip:
            # the jaw turned by 90 deg, but only if its fingers stay clear of walls and cubes; otherwise the same axis
            # from the other side (180 deg), otherwise the best grasp again
            for test in (np.abs(np.cos(G[:, 1] - g[1])) < 0.5, np.cos(G[:, 1] - g[1]) < -0.5):
                alt = G[test & (G[:, 4] > 0.002)]
                if len(alt):
                    g = alt[0]
                    break
        return float(g[1]), float(g[2]), float(g[3])

    def grasp_failed(self, obs, i: int, flip: bool = False) -> None:
        """Remember that the current grasp of cube ``i`` was blocked, so the next attempt comes from another side."""
        self.failed = (self.failed + [(i, obs.cube_pos[i][:2].copy(), self.grasp(obs, i, flip)[0])])[-6:]
        self._grasps.clear()
        self._side.pop(i, None)

    def on_target(self, obs, q: np.ndarray) -> bool:
        """Real arm: does the gripper stand where closing holds the cube below it? In the twin a cube may sit 8 mm beside
        the middle of the fingers; on the real arm those closings came up empty."""
        if self.gate is None:
            return True
        p, R = self.b.ik.fk(np.asarray(q, float)[:5])
        i = int(np.argmin([np.linalg.norm(np.asarray(c)[:2] - p[:2]) for c in obs.cube_pos]))
        up = np.array([-R[1, 0], R[0, 0]])
        across = float(up @ (obs.cube_pos[i][:2] - p[:2])) / max(1e-6, float(np.linalg.norm(up)))
        return abs(across + self.aim) <= self.gate

    def reset(self) -> None:
        """Forget everything remembered about grasps (new episode)."""
        self.refused = 0
        self.failed.clear()
        self._grasps.clear()
        self._side.clear()

    def grasp_yaw(self, obs, i: int) -> float:
        return self.grasp(obs, i)[0]

    def _off(self, rng) -> tuple[float, float]:
        d = np.clip(rng.normal(0, self.offset_std, 2), -self.offset_max, self.offset_max)
        return float(d[0]), float(d[1])

    def _sample_params(self, kind: str, rng, nominal: bool = False) -> dict:
        if nominal:
            return dict(dx=0.0, dy=0.0, dz=0.0, speed=0.9)
        dx, dy = self._off(rng)
        dz = {"descend": rng.uniform(-0.003, 0.006), "reach": rng.uniform(-0.01, 0.015),
              "look": rng.uniform(0.0, 0.02), "carry": rng.uniform(0.0, 0.015),
              "place": rng.uniform(-0.005, 0.01), "lift": rng.uniform(0.0, 0.02)}.get(kind, 0.0)
        p = dict(dx=dx, dy=dy, dz=float(dz), speed=float(rng.uniform(0.6, 1.0)))
        if kind in ("reach", "descend", "look"):
            p["yaw_flip"] = float(rng.random() < 0.2)
        return p

    # ------------------------------------------------------------------ proposal
    def proposals(self, obs, q: np.ndarray, rng: np.random.Generator) -> list[tuple[str, int, int]]:
        """(kind, cube, bin) templates RELEVANT to the observed phase.

        Relevance is purely geometric (is the gripper near a cube / low / near a bin); which cube,
        which bin, which offsets and when to grasp or release is decided by scoring the world model's
        predictions. Several cubes and all three bins are always proposed.
        """
        held = np.flatnonzero(obs.held)
        unsorted = [i for i in range(3) if not obs.sorted_mask[i]]
        jaw_closed = q[5] < 0.15
        g = self.b.site_pos(q)
        out: list[tuple[str, int, int]] = []
        if len(held):
            h = int(held[0])
            near_bin = False
            for j in range(3):
                out.append(("carry", h, j))
                if np.linalg.norm(g[:2] - obs.bin_xy[j]) < 0.035:
                    out.append(("place", h, j))
                    near_bin = True
            out += [("lift", h, -1)]
            if near_bin:  # releasing away from every bin is only ever a drop
                out += [("release", h, -1)]
        else:
            if jaw_closed:
                out += [("release", -1, -1)]
            for i in unsorted:
                out.append(("reach", i, -1))
                if np.linalg.norm(g[:2] - obs.cube_pos[i][:2]) < 0.03 and g[2] > 0.032:  # still above grasp height
                    out.append(("descend", i, -1))
            # v4: closing is proposed only if some cube is at finger height; v3 also closed far above the cube, in cycles
            low = g[2] < 0.045 and (not V4 or any(np.linalg.norm(g[:2] - p[:2]) < 0.03 and g[2] - p[2] < 0.019 for p in obs.cube_pos))
            if low and not jaw_closed:
                if self.refused >= 2 or self.on_target(obs, obs.joints):    # (never refuse for ever)
                    self.refused = 0
                    out += [("grasp", -1, -1)]
                else:
                    self.refused += 1
            if g[2] < 0.05:
                out += [("lift", -1, -1)]
            if unsorted:
                out += [("look", unsorted[int(rng.integers(len(unsorted)))], -1)]
            else:
                out += [("home", -1, -1)]
        return out

    def generate(self, obs, q: np.ndarray, rng: np.random.Generator, prev_best: Candidate | None = None,
                 n: int | None = None) -> list[Candidate]:
        n = self.n if n is None else n
        templates = self.proposals(obs, q, rng)
        cands: list[Candidate] = []
        # one nominal (zero-offset) candidate per template, then random-parameter variants
        for kind, cube, bin_ in templates:
            cands.append(Candidate(kind, cube, bin_, self._sample_params(kind, rng, nominal=True)))
        n_perturb = 2 if (prev_best is not None and prev_best.chunk is not None
                          and prev_best.kind in ("reach", "carry")) else 0
        variable = [t for t in templates if t[0] not in ("grasp", "release", "home")]
        while len(cands) < n - n_perturb and variable:
            kind, cube, bin_ = variable[int(rng.integers(len(variable)))]
            cands.append(Candidate(kind, cube, bin_, self._sample_params(kind, rng)))
        for c in cands:
            self.build(c, q, obs)
        # perturbations of the previous best chunk: continue its remaining steps + joint noise
        for _ in range(n_perturb):
            base = np.asarray(prev_best.chunk, float)
            rest = base[8:] if len(base) > 8 else base[-1:]
            ch = np.concatenate([rest, np.repeat(rest[-1:], 16 - len(rest), 0)], 0)
            noise = rng.normal(0, 0.02, (1, 6)) * np.linspace(0, 1, 16)[:, None]
            noise[:, 5] = 0
            ch = ch + noise
            c = Candidate("perturb", prev_best.cube, prev_best.bin, dict(src=KINDS.index(prev_best.kind)))
            # blend from the current joints so the chunk starts where the arm is
            w = np.clip(np.arange(1, 17) / 4.0, 0, 1)[:, None]
            c.chunk = q[None] * (1 - w) + ch * w
            cands.append(c)
        for k, c in enumerate(cands):
            c.id = k
        return cands

    def resample(self, elites: list[Candidate], obs, q: np.ndarray, rng: np.random.Generator, n: int,
                 scale: float = 0.5) -> list[Candidate]:
        """CEM step: new candidates around elite parameters (same kind/target), shrinking noise."""
        out = []
        el = [e for e in elites if e.kind not in ("perturb", "grasp", "release", "home")]
        if not el:
            return out
        for k in range(n):
            e = el[k % len(el)]
            p = dict(e.params)
            p["dx"] = float(np.clip(p.get("dx", 0) + rng.normal(0, self.offset_std * scale), -self.offset_max, self.offset_max))
            p["dy"] = float(np.clip(p.get("dy", 0) + rng.normal(0, self.offset_std * scale), -self.offset_max, self.offset_max))
            p["dz"] = float(np.clip(p.get("dz", 0) + rng.normal(0, 0.003 * scale), -0.005, 0.02))
            p["speed"] = float(np.clip(p.get("speed", 0.9) + rng.normal(0, 0.1 * scale), 0.5, 1.0))
            out.append(self.build(Candidate(e.kind, e.cube, e.bin, p), q, obs))
        return out
