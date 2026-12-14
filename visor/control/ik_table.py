"""Upgrade J — precomputed top-down IK table (latency).

The arm's top-down solutions depend (up to the base pan and the wrist roll) only on the target's distance from the
pan axis ``r`` and height ``z``. A table over (r, z) built once (``python -m visor.control.ik_table``) gives a
near-exact initial guess (a few refinement iterations instead of a 5-seed multi-start) and a feasibility flag
(targets that are not top-down reachable skip the multi-start and go straight to the tilted solve).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from visor.robot_spec import SPEC

R_GRID = np.arange(0.04, 0.42, 0.005)
Z_GRID = np.arange(-0.02, 0.32, 0.005)
PATH = Path(__file__).resolve().parents[2] / "checkpoints" / "v2" / f"ik_table_{SPEC.name}.npz"


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def build(ik) -> dict:
    Q = np.full((len(R_GRID), len(Z_GRID), 5), np.nan)
    ok = np.zeros((len(R_GRID), len(Z_GRID)), bool)
    for iz, z in enumerate(Z_GRID):
        prev = None
        for ir, r in enumerate(R_GRID):
            pos = np.array([0.0, -r, z])
            yaw = ik.natural_yaw(pos[:2])
            q, e, good = ik._solve_robust(pos, yaw, prev, False, 0.003)
            if good:
                Q[ir, iz], ok[ir, iz] = q, True
                prev = q
    # wrist-roll sensitivity to the commanded yaw (sign/scale), measured at a mid-workspace point
    pos = np.array([0.0, -0.2, 0.05])
    y0 = ik.natural_yaw(pos[:2])
    qa, _, _ = ik._solve_robust(pos, y0, None, False, 0.003)
    qb, _ = ik.solve(pos, y0 + 0.3, qa, iters=200)
    roll_gain = float((qb[4] - qa[4]) / 0.3)
    return dict(Q=Q, ok=ok, roll_gain=roll_gain, r=R_GRID, z=Z_GRID)


class IKTable:
    def __init__(self, d: dict):
        self.Q, self.ok, self.roll_gain = d["Q"], d["ok"], float(d["roll_gain"])
        self.r, self.z = d["r"], d["z"]

    @staticmethod
    def load(path: Path = PATH) -> "IKTable | None":
        if not Path(path).exists():
            return None
        with np.load(path) as z:
            return IKTable({k: z[k] for k in z.files})

    def lookup(self, ik, pos: np.ndarray, yaw: float) -> tuple[np.ndarray | None, bool]:
        """(initial q5 or None, top-down feasible according to the table)."""
        r = math.hypot(pos[0], pos[1])
        ir = (r - self.r[0]) / (self.r[1] - self.r[0])
        iz = (pos[2] - self.z[0]) / (self.z[1] - self.z[0])
        if not (0 <= ir < len(self.r) - 1 and 0 <= iz < len(self.z) - 1):
            return None, False
        i, j = int(ir), int(iz)
        cell = self.ok[i:i + 2, j:j + 2]
        if not cell.all():
            # partially feasible cell: take the nearest feasible corner as the guess, but report infeasible only if
            # the whole cell is infeasible
            if not cell.any():
                return None, False
            k = np.argwhere(cell)[0]
            q = self.Q[i + k[0], j + k[1]].copy()
        else:
            fr, fz = ir - i, iz - j
            Qc = self.Q[i:i + 2, j:j + 2]
            q = ((1 - fr) * (1 - fz) * Qc[0, 0] + fr * (1 - fz) * Qc[1, 0] + (1 - fr) * fz * Qc[0, 1]
                 + fr * fz * Qc[1, 1])
        q[0] = SPEC.pan_sign * _wrap(math.atan2(pos[1], pos[0]) + math.pi / 2)
        q[4] = q[4] + self.roll_gain * _wrap(yaw - ik.natural_yaw(np.asarray(pos[:2])))
        return np.clip(q, ik.lo, ik.hi), True


if __name__ == "__main__":
    import time

    from visor.control.ik import IKSolver
    t = time.time()
    d = build(IKSolver())
    PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PATH, **d)
    print(f"IK table {d['Q'].shape[:2]}, feasible {d['ok'].mean():.2f}, roll gain {d['roll_gain']:.3f}, "
          f"{time.time() - t:.0f}s -> {PATH}")
