"""Upgrade C — stall detector + boredom penalty.

A stall is declared when the *observed* task progress (``scorer.progress`` of the current observation) has not
improved by ``eps`` for ``n_no_progress`` decisions, or the same (kind, cube, bin) has been chosen ``k_repeat`` times in
a row without progress. On a stall the repeated (kind, cube) is penalised for ``penalty_steps`` decisions (pushing the
planner to an alternative such as a different approach or a ``perturb``) and a ``look`` is forced.

v3: when the loop was about one cube, that whole cube is put aside for ``cube_steps`` decisions, so a free cube is sorted
first instead of hovering over a hard one (two cubes jammed in a bin) until the time is up.

The detector always runs, so loop rate can be reported with the upgrade off; ``active`` decides whether it acts.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class StallDetector:
    active: bool = True
    n_no_progress: int = 8
    k_repeat: int = 5
    eps: float = 0.01
    penalty: float = 0.5
    penalty_steps: int = 6
    best: float = -np.inf
    since_best: int = 0
    recent: deque = field(default_factory=lambda: deque(maxlen=16))
    bored: dict = field(default_factory=dict)          # (kind, cube) -> remaining decisions
    cube_steps: int = 15
    cube_penalty: float = 1.0
    bored_cube: dict = field(default_factory=dict)     # cube -> remaining decisions
    n_stalls: int = 0
    look_every: int = 20                                # at most one forced look per this many decisions
    last_look: int = -10**6
    n_updates: int = 0

    def want_look(self) -> bool:
        """A stall forces a fresh look only if none was forced recently (looks are expensive)."""
        if self.n_updates - self.last_look >= self.look_every:
            self.last_look = self.n_updates
            return True
        return False

    def reset(self) -> None:
        self.best, self.since_best, self.n_stalls = -np.inf, 0, 0
        self.n_updates, self.last_look = 0, -10**6
        self.recent.clear()
        self.bored.clear()
        self.bored_cube.clear()

    def update(self, progress_now: float, last_choice: tuple | None) -> bool:
        """Call once per decision with the observed progress and the previous choice. Returns True on a stall."""
        self.n_updates += 1
        for B in (self.bored, self.bored_cube):
            for k in list(B):
                B[k] -= 1
                if B[k] <= 0:
                    del B[k]
        if progress_now > self.best + self.eps:
            self.best, self.since_best = progress_now, 0
            self.recent.clear()
        else:
            self.since_best += 1
        if last_choice is not None:
            self.recent.append(last_choice)
        rep = len(self.recent) >= self.k_repeat and len(set(list(self.recent)[-self.k_repeat:])) == 1
        if self.since_best >= self.n_no_progress or rep:
            self.n_stalls += 1
            if self.active and self.recent:
                # every (kind, cube) that keeps recurring in the loop (e.g. reach <-> perturb) gets bored of
                for kc, n in Counter(r[:2] for r in self.recent).items():
                    if n >= 2:
                        self.bored[kc] = self.penalty_steps
                cube, n = Counter(r[1] for r in self.recent).most_common(1)[0]
                if self.cube_steps and cube >= 0 and n >= 0.6 * len(self.recent):
                    self.bored_cube[cube] = self.cube_steps
            self.since_best = 0
            self.recent.clear()
            return True
        return False

    def penalties(self, cands) -> np.ndarray:
        """Boredom penalty for each candidate (0 when inactive or nothing is penalised)."""
        if not self.active or not (self.bored or self.bored_cube):
            return np.zeros(len(cands))
        hover = ("reach", "descend", "look", "perturb")
        return np.array([(self.penalty if (c.kind, c.cube) in self.bored else 0.0)
                         + (self.cube_penalty if c.cube in self.bored_cube and c.kind in hover else 0.0) for c in cands])

