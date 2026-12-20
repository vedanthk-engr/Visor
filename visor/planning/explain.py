"""Upgrade I — explainable decisions.

Every decision stores the signed contribution of each score term for the chosen candidate and the runner-up,
the margin between them, and a one-line reason naming the term that decided it. Written into every decision log
record (``explanation``) and published in the telemetry ``Decision`` message.
"""
from __future__ import annotations

import numpy as np

TERMS = ("progress", "grasp", "place", "collision", "drop", "uncertainty", "commit")


def score_terms(scores: dict, k: int, weights: dict | None = None, use_uncertainty: bool = True) -> dict:
    """Signed contribution of every term for candidate ``k`` (they sum to its score)."""
    if scores is None:
        return {}
    if "terms" in scores:
        return {t: round(float(v[k]), 4) for t, v in scores["terms"].items()}
    w = weights or {}
    out = dict(progress=w.get("progress", 0) * scores["dprogress"][k], grasp=w.get("grasp", 0) * scores["p_grasp"][k],
               place=w.get("place", 0) * scores["p_place"][k], collision=-w.get("collision", 0) * scores["p_collision"][k],
               drop=-w.get("drop", 0) * scores["p_drop"][k],
               uncertainty=-w.get("uncertainty", 0) * scores["uncertainty"][k] if use_uncertainty else 0.0)
    return {t: round(float(v), 4) for t, v in out.items()}


def _label(c) -> str:
    s = c.kind
    if getattr(c, "cube", -1) >= 0:
        s += f" cube{c.cube}"
    if getattr(c, "bin", -1) >= 0:
        s += f" bin{c.bin}"
    return s


def _with_wrist(d: dict, chosen) -> dict:
    """v4: name the wrist camera's evidence when it changed the decision."""
    w = getattr(chosen, "why", "")
    if w:
        d["wrist"] = w
        d["reason"] += f" | {w}"
    return d


def explain(cands: list, scores: dict | None, chosen_id: int, weights: dict | None = None,
            use_uncertainty: bool = True, mode: str = "full") -> dict:
    """Chosen vs runner-up breakdown and a one-line reason."""
    idx = {int(c.id): k for k, c in enumerate(cands)}
    kc = idx.get(int(chosen_id), 0)
    chosen = cands[kc]
    if scores is None or len(cands) < 2:
        return _with_wrist(dict(chosen_terms={}, runner_up=-1, runner_up_terms={}, margin=None,
                                reason=f"{mode}: {chosen.describe() if hasattr(chosen, 'describe') else _label(chosen)}"), chosen)
    order = np.argsort(-np.asarray(scores["score"]))
    kr = next(int(k) for k in order if int(k) != kc)
    ct, rt = score_terms(scores, kc, weights, use_uncertainty), score_terms(scores, kr, weights, use_uncertainty)
    margin = float(scores["score"][kc] - scores["score"][kr])
    diff = {t: ct.get(t, 0.0) - rt.get(t, 0.0) for t in ct}
    top = max(diff, key=lambda t: diff[t]) if diff else "score"
    worst = min(diff, key=lambda t: diff[t]) if diff else None
    reason = (f"{_label(chosen)} over {_label(cands[kr])} by {margin:+.2f}: mostly {top} ({diff.get(top, 0):+.2f})")
    if worst is not None and diff[worst] < -0.05:
        reason += f", despite {worst} ({diff[worst]:+.2f})"
    return _with_wrist(dict(chosen_terms=ct, runner_up=int(cands[kr].id), runner_up_terms=rt, margin=round(margin, 4),
                            reason=reason), chosen)
