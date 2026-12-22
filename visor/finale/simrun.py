"""Run a trial protocol in simulation / on Mock and aggregate it the way the PS scores it.

Every result row carries the safety taxonomy (``visor.finale.taxonomy``) and per-decision planning latency, so every
table can be reported per condition with latency.
"""
from __future__ import annotations

import math
import os
import time
from collections import defaultdict

import numpy as np

from visor.finale.protocol import CHANGED, Trial
from visor.finale.taxonomy import classify_episode


def jobs_for(trials: list[Trial], run_id: str, backend: str = "sim", extra: dict | None = None) -> list[dict]:
    jobs = []
    for t in trials:
        for arm in t.arms:
            j = dict(seed=t.seed, condition=t.condition, mode=arm, wm="default", run_id=run_id, tag=t.block, set=t.block,
                     trial_id=t.trial_id, block=t.block, arm=arm)
            if backend == "mock":
                j.update(backend="mock", gaps_level=1.0)
            if t.block == "no_recal":
                j["nominal_base"] = False                # only the automatic wiggle calibration
            j.update(extra or {})
            jobs.append(j)
    for k, j in enumerate(jobs):
        j["episode_id"] = k
    return jobs


def run(trials: list[Trial], cfgs: dict, ckpts: dict, run_id: str | None = None, workers: int = 10, backend: str = "sim",
        extra: dict | None = None) -> list[dict]:
    from visor.eval.run_eval import run_jobs
    os.environ.setdefault("VISOR_QUIET", "1")
    run_id = run_id or time.strftime("%Y%m%d_%H%M%S") + "_protocol"
    rows = run_jobs(jobs_for(trials, run_id, backend, extra), cfgs["default"], ckpts, workers, cfgs)
    return [slim(r) for r in rows]


def slim(r: dict) -> dict:
    """Result row without the bulky per-step history, plus taxonomy counts and latency statistics."""
    out = {k: v for k, v in r.items() if k not in ("history",)}
    out.update(classify_episode(r))
    lat = np.asarray(r.get("decision_ms") or [h.get("latency_ms", 0.0) for h in r.get("history", [])], float)
    obs = np.asarray([h.get("observe_ms", 0.0) for h in r.get("history", [])], float)
    out["decision_ms"] = [round(float(x), 2) for x in lat]
    if len(obs) == len(lat) and len(lat):
        out["e2e_ms"] = [round(float(a + b), 2) for a, b in zip(lat, obs)]
    H = r.get("history", [])
    if any("paused" in h for h in H):          # v5: one entry per real pause (older rows repeated the last one)
        out["pauses"] = [round(float(h["pause_ms"]), 1) for h in H if h.get("paused")]
        out["pauses_arm"] = [round(float(h.get("pause_arm_ms", 0.0)), 1) for h in H if h.get("paused")]
    else:
        out["pauses"] = [round(float(h.get("pause_ms", 0.0)), 1) for h in H if h.get("pause_ms")]
    return out


def _lat(rows: list[dict], key: str = "decision_ms") -> dict:
    v = np.concatenate([np.asarray(r.get(key) or [], float) for r in rows]) if rows else np.zeros(0)
    if not len(v):
        return dict(mean=None, p95=None, max=None, n=0)
    return dict(mean=round(float(v.mean()), 1), p95=round(float(np.percentile(v, 95)), 1), max=round(float(v.max()), 1), n=int(len(v)))


def agg(rows: list[dict]) -> dict:
    """PS fields for a group of episodes: full success, cube accuracy, time, retries, the safety taxonomy, latency."""
    n = len(rows)
    s = lambda k: sum(float(r.get(k, 0) or 0) for r in rows)
    return dict(n=n, success=sum(bool(r["success"]) for r in rows), cubes=int(s("cubes_correct")),
                cube_acc=round(s("cubes_correct") / (3 * n), 3) if n else None,
                full_rate=round(sum(bool(r["success"]) for r in rows) / n, 3) if n else None,
                time_s=round(s("sim_time_s") / n, 1) if n else None,
                time_success_s=round(float(np.mean([r["sim_time_s"] for r in rows if r["success"]])), 1) if any(r["success"] for r in rows) else None,
                retries=int(s("retries")), operator_estop=int(s("operator_estop")), auto_hard_stop=int(s("auto_hard_stop")),
                safety_hold=int(s("safety_hold")), contact_light=int(s("contact_light")), collision=int(s("collision")),
                contact_steps=int(s("collisions")), stalls=int(s("stalls")), surprises=int(s("surprises")),
                latency=_lat(rows), latency_e2e=_lat(rows, "e2e_ms"))


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar (binomial) p for discordant pairs b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def summarize(rows: list[dict], arm: str = "full") -> dict:
    """Per block and per condition tables of ``arm``, the ablation pairs (full vs random) and the PS score estimate."""
    full = [r for r in rows if r.get("arm", r.get("mode")) == arm and not (r.get("block") == "ablation" and arm != "full")]
    by = defaultdict(list)
    for r in full:
        by[(r.get("block"), r["condition"])].append(r)
    blocks = sorted({r.get("block") for r in full})
    out = dict(blocks={b: agg([r for r in full if r.get("block") == b]) for b in blocks},
               per_condition={b: {c: agg(v) for (bb, c), v in by.items() if bb == b} for b in blocks})
    std = [r for r in full if r.get("block") == "standard"]
    chg = [r for r in full if r.get("block") == "changed"]
    score = {}
    if std:
        score["autonomous_sorting"] = round(25 * sum(r["success"] for r in std) / len(std), 2)
    if chg:
        rates = [np.mean([r["success"] for r in chg if r["condition"] == c]) for c in CHANGED if any(r["condition"] == c for r in chg)]
        score["generalization"] = round(25 * float(np.mean(rates)), 2)
    mixed = [r for r in full if r.get("block") == "mixed"]
    if mixed:
        score["mixed_full_success"] = round(25 * sum(r["success"] for r in mixed) / len(mixed), 2)
    out["score_estimate"] = score
    ab = defaultdict(dict)
    for r in rows:
        if r.get("block") == "ablation":
            ab[r["trial_id"]][r.get("arm", r["mode"])] = r
    pairs = []
    for tid, d in sorted(ab.items()):
        if "full" in d and "random" in d:
            pairs.append(dict(trial_id=tid, seed=d["full"]["seed"], condition=d["full"]["condition"],
                              full_success=bool(d["full"]["success"]), full_cubes=int(d["full"]["cubes_correct"]),
                              off_success=bool(d["random"]["success"]), off_cubes=int(d["random"]["cubes_correct"]),
                              full_steps=int(d["full"]["plan_steps"]), off_steps=int(d["random"]["plan_steps"])))
    if pairs:
        b = sum(p["full_success"] and not p["off_success"] for p in pairs)
        c = sum(p["off_success"] and not p["full_success"] for p in pairs)
        out["ablation"] = dict(pairs=pairs, full=sum(p["full_success"] for p in pairs), off=sum(p["off_success"] for p in pairs),
                               full_cubes=sum(p["full_cubes"] for p in pairs), off_cubes=sum(p["off_cubes"] for p in pairs),
                               discordant=[b, c], p_mcnemar=round(mcnemar_p(b, c), 4))
    return out
