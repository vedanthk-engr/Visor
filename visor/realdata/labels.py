"""Automatic outcome labels for a real (or Mock) episode, from what the rig measures - never from a simulator.

Inputs: the per-step arrays of :class:`visor.data.real_record.RealStepRecorder` (perceived cube positions, held and
in-bin flags, gripper command, gripper position from FK, servo load, collision / safety flags) and the agent summary.

Events (each with its control step):
  grasp_ok / grasp_fail   the gripper closed near a cube; the cube is perceived as held within 1 s of closing, or not
  place_ok / place_fail   the gripper opened while holding a cube; within 1.5 s the cube is perceived in its own bin, or not
  recovery                a cube that had a failed grasp or place ended sorted
  contact                 steps with a safety-layer / force-supervisor contact or load event
The operator confirms or corrects the episode-level summary in <= 3 s (``visor.realdata.confirm``).
"""
from __future__ import annotations

import numpy as np

from visor.robot_spec import SPEC

# gripper command hysteresis (rad): the command ramps over several steps, so a grasp is "the command entered the closed
# band after having been open" - not a single-step jump
CLOSED = SPEC.jaw_closed + 0.35 * (SPEC.jaw_open - SPEC.jaw_closed)
OPEN = SPEC.jaw_closed + 0.70 * (SPEC.jaw_open - SPEC.jaw_closed)
HZ = 20


def _nearest_cube(cube_pos: np.ndarray, grip: np.ndarray) -> tuple[int, float]:
    d = np.linalg.norm(cube_pos[:, :2] - grip[None, :2], axis=1)
    i = int(np.nanargmin(d)) if np.isfinite(d).any() else -1
    return i, float(d[i]) if i >= 0 else np.inf


def label_episode(arr: dict, summary: dict | None = None, near_m: float = 0.03) -> dict:
    """Events and per-episode counts from recorder arrays (``arrays()`` output)."""
    jaw = np.asarray(arr["jaw_cmd"], float)
    held = np.asarray(arr["held"], bool)
    inb = np.asarray(arr["in_bin"], bool)
    cp = np.asarray(arr["cube_pos"], float)
    gp = np.asarray(arr["grasp_pos"], float)
    coll = np.asarray(arr.get("collision", np.zeros(len(jaw), bool)), bool)
    T = len(jaw)
    ev: list[dict] = []
    failed = set()
    k = 1
    state = "open" if jaw[0] > OPEN else "closed"
    while k < T:
        closing = state == "open" and jaw[k] <= CLOSED
        opening = state == "closed" and jaw[k] > OPEN
        if closing:
            state = "closed"
        elif opening:
            state = "open"
        if closing:                                                         # a grasp: gripper closes
            i, d = _nearest_cube(cp[k], gp[k])
            if i >= 0 and d < near_m + 0.02:
                win = held[k:min(T, k + HZ), i]
                ok = bool(win.any())
                ev.append(dict(step=int(k), kind="grasp_ok" if ok else "grasp_fail", cube=i, dist_mm=round(1000 * d, 1)))
                if not ok:
                    failed.add(i)
        if opening:                                                         # a release: gripper opens
            hs = np.flatnonzero(held[max(0, k - 6):k].any(0))
            for i in hs:
                win = inb[k:min(T, k + int(1.5 * HZ)), i, i]
                ok = bool(win.any())
                ev.append(dict(step=int(k), kind="place_ok" if ok else "place_fail", cube=int(i)))
                if not ok:
                    failed.add(int(i))
        k += 1
    final_sorted = np.array([bool(inb[-1, i, i]) for i in range(3)]) if len(inb) else np.zeros(3, bool)
    if summary is not None and "cubes_correct" in summary and len(inb) == 0:
        final_sorted = np.arange(3) < int(summary["cubes_correct"])
    for i in sorted(failed):
        if final_sorted[i]:
            ev.append(dict(step=int(T - 1), kind="recovery", cube=int(i)))
    contact_steps = int(coll.sum())
    n = {k: sum(e["kind"] == k for e in ev) for k in ("grasp_ok", "grasp_fail", "place_ok", "place_fail", "recovery")}
    return dict(events=ev, counts=dict(n, contact_steps=contact_steps), sorted=final_sorted.astype(int).tolist(),
                n_sorted=int(final_sorted.sum()), success=bool(final_sorted.all()))
