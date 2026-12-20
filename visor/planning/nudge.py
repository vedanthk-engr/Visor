"""Nudge: free a cube that no finger pair can reach around (corner of a bin, lying across a rim).

The closed fingertips press lightly on top of the cube and drag it towards open space; a cube in a corner tips over once and
ends near the middle of the bin, a cube on a rim drops to one side. Not built in v3. The move is one fixed sequence of about
two seconds; the planner uses it only for a cube it has chosen and whose best grasp would put a finger into a wall.
"""
from __future__ import annotations

import math

import numpy as np

from visor.control.primitives import JAW_CLOSED, ChunkBuilder
from visor.perception.state_estimator import CUBE_HALF

TIP_X = 0.0155            # closed fingertips sit this far beside the grasp point, along the jaw axis (m)
PRESS = 0.003             # the arm is commanded this far below the top of the cube
SLIP = 0.010              # the cube starts to move late
BLOCKED = -0.003          # clearance of the best grasp below which no finger pair fits (m)
BIN_IN, BIN_OUT = 0.040, 0.044


def needed(gen, obs, i: int) -> bool:
    """True if every grasp of cube ``i`` would run into a wall or another cube."""
    if not obs.cube_visible[i] or obs.held.any():
        return False
    gen.grasp(obs, i)                                  # fills the cache with all ranked grasps
    G = next(reversed(gen._grasps.values()))
    return float(G[:, 4].max()) < BLOCKED


def target(obs, i: int) -> np.ndarray:
    """Displacement of the cube (xy, base frame): to the middle of the bin below it, or away from the wall beside it."""
    c = np.asarray(obs.cube_pos[i][:2], float)
    a = float(obs.extra.get("bin_yaw", 0.0))
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    bins = np.asarray(obs.bin_xy, float)
    d = (c - bins) @ R                                 # in axes parallel to the walls
    j = int(np.argmin(np.abs(d).max(1)))
    v = bins[j] - c if np.abs(d[j]).max() < BIN_OUT + 0.004 else c - bins[j]
    v = v / max(1e-6, np.linalg.norm(v))
    best = None
    for k in range(-3, 4):                             # turn away from other cubes if they are in the way
        t = k * math.pi / 8
        u = np.array([math.cos(t) * v[0] - math.sin(t) * v[1], math.sin(t) * v[0] + math.cos(t) * v[1]])
        L = float(np.clip(np.linalg.norm(bins[j] - c) if np.abs(d[j]).max() < BIN_OUT + 0.004 else 0.030, 0.020, 0.036))
        e = c + L * u
        gap = min([9.0] + [float(np.linalg.norm(obs.cube_pos[m][:2] - e)) for m in range(3) if m != i])
        cost = 0.02 * abs(k) + max(0.0, 2.4 * CUBE_HALF - gap) * 10
        if best is None or cost < best[0]:
            best = (cost, L * u)
    return best[1]


def plan(builder: ChunkBuilder, obs, i: int, q: np.ndarray) -> np.ndarray | None:
    """Joint targets of the whole move (n, 6), or None if the arm cannot reach it."""
    ik = builder.ik
    c, move = np.asarray(obs.cube_pos[i], float), target(obs, i)
    top, L = c[2] + CUBE_HALF, np.linalg.norm(move)
    u, end = move / L, move * (1 + SLIP / L)
    best = None
    nat = ik.natural_yaw(c[:2])
    for k in range(8):
        y = nat + k * math.pi / 4
        s = TIP_X * np.array([math.cos(y), math.sin(y)])
        r = [ik.solve_robust(np.r_[c[:2] + t + s, top + 0.011], y, None, allow_tilt=True) for t in (0 * end, end)]
        e = max(x[1] for x in r) + 0.0005 * abs(math.cos(y - math.atan2(u[1], u[0])))
        if all(x[2] for x in r) and (best is None or e < best[0]):
            best = (e, y, s)
    if best is None:
        return None
    _, y, s = best
    h = builder.ik
    P = lambda xy, z, q0: np.r_[h.solve_robust(np.r_[xy + s, z], y, q0[:5], allow_tilt=True)[0], JAW_CLOSED]
    z = top + 0.0144
    long = ChunkBuilder(ik, H=400, dt=builder.dt, vmax=builder.vmax, jaw_steps=builder.jaw_steps)
    q = np.asarray(q, float).copy()
    out = []
    p0 = builder.site_pos(q)
    up = max(0.075, z + 0.02)
    stages = [(p0[:2] - s, max(p0[2], up), 4, 1.0)] if p0[2] < up - 0.01 else []
    stages += [(c[:2], z + 0.018, 8, 1.0), (c[:2], z - PRESS, 5, 0.5), (c[:2] + end, z - PRESS, 12, 0.35), (c[:2] + end, up, 6, 1.0)]
    for xy, zz, n, sp in stages:
        g = P(np.asarray(xy), zz, q)
        seg = long.build(q, [(g, n)], sp)
        m = int(np.argmax(np.abs(seg - g).max(1) < 1e-9)) + 1
        out.append(seg[:m])
        q = g
    return np.concatenate(out)
