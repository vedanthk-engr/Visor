"""Stage 5 — system identification of the SO-101 actuators from commanded-vs-measured joint logs.

Excitation (``excitation``): per joint, around a safe work pose, small steps (+/-A), holds under gravity and a slow
chirp (0.2 -> 1.5 Hz); every target goes through the robot backend (and its safety layer) and both the command
actually SENT and the measured encoder angle are logged at 20 Hz.

Fit (``fit_joint``): the twin (a noise-free MockWorld with candidate parameters) replays the sent commands; per joint
we fit kp, damping, friction-loss and armature scales plus backlash and command latency by minimising the RMS
tracking difference (Nelder-Mead in log/bounded space — the spec's CMA-ES fallback "least squares / simple
optimiser" because each joint has only 6 parameters). Latency and backlash are then shared (median over joints).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize

from visor.hw.mock_world import Gaps, MockWorld

AMP = np.array([0.12, 0.10, 0.10, 0.12, 0.15, 0.25])
DT = 0.05


def excitation(q0: np.ndarray, j: int, amp: float | None = None, seed: int = 0) -> np.ndarray:
    """(T, 6) joint targets for joint ``j``: hold, +step, hold, -step, hold, chirp, hold."""
    a = AMP[j] if amp is None else amp
    rng = np.random.default_rng(seed)
    seg = [np.zeros(20), np.full(40, a), np.zeros(30), np.full(40, -a * rng.uniform(0.7, 1.0)), np.zeros(30)]
    t = np.arange(120) * DT
    f = 0.2 + (1.5 - 0.2) * t / t[-1]
    seg.append(0.6 * a * np.sin(2 * np.pi * np.cumsum(f) * DT))
    seg.append(np.zeros(20))
    off = np.concatenate(seg)
    Q = np.repeat(np.asarray(q0, float)[None], len(off), 0)
    Q[:, j] += off
    return Q


def run_on_backend(be, Q: np.ndarray) -> dict:
    """Drive a backend (Mock or real, through its safety layer) along Q; log sent commands and measured joints."""
    sent, meas, load = [], [], []
    for q in Q:
        be.step(q)
        sent.append(be.ctrl.copy())
        st = be.robot_state()
        meas.append(np.asarray(st.q, float))
        load.append(np.asarray(st.load, float))
    return dict(sent=np.array(sent), meas=np.array(meas), load=np.array(load))


def _params_to_gaps(j: int, x: np.ndarray, base: Gaps | None = None) -> Gaps:
    g = Gaps() if base is None else Gaps(**{k: (list(v) if isinstance(v, list) else v)
                                            for k, v in base.to_dict().items()})
    g.pos_noise_rad, g.rgb_noise, g.blur_px = 0.0, 0.0, 0.0
    for name, k in (("kp_scale", 0), ("damping_scale", 1), ("friction_scale", 2), ("armature_scale", 3)):
        v = list(getattr(g, name))
        v[j] = float(math.exp(x[k]))
        setattr(g, name, v)
    g.backlash_rad = float(np.clip(x[4], 0.0, 0.03))
    g.latency_s = float(np.clip(x[5], 0.0, 0.12))
    return g


def simulate(twin: MockWorld, scfg, gaps: Gaps, q_start: np.ndarray, sent: np.ndarray) -> np.ndarray:
    twin.apply_gaps(gaps)
    twin.reset(scfg, q_start)
    twin._queue.clear()
    twin._applied = np.asarray(q_start, float).copy()
    twin._last_dir = np.zeros(6)
    out = []
    for q in sent:
        twin.command(q)
        twin.advance(DT)
        out.append(twin.scene.d.qpos[:6].copy())
    return np.array(out)


def tracking_rms(sim: np.ndarray, meas: np.ndarray, j: int) -> float:
    return float(np.sqrt(np.mean((sim[:, j] - meas[:, j]) ** 2)))


def fit_joint(twin: MockWorld, scfg, log: dict, q_start: np.ndarray, j: int, iters: int = 160,
              base: Gaps | None = None) -> tuple[Gaps, float, float]:
    """Returns (fitted gaps, rms before (nominal twin), rms after)."""
    meas = log["meas"] - (log["meas"][0] - q_start)            # remove the constant encoder offset at the start
    x0 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    before = tracking_rms(simulate(twin, scfg, _params_to_gaps(j, x0, base), q_start, log["sent"]), meas, j)

    def loss(x):
        if np.any(np.abs(x[:4]) > 1.0):
            return 1e3
        sim = simulate(twin, scfg, _params_to_gaps(j, x, base), q_start, log["sent"])
        return tracking_rms(sim, meas, j)
    best = None
    for start in (x0, np.array([0.0, 0.0, 0.0, 0.0, 0.008, 0.04])):
        r = minimize(loss, start, method="Nelder-Mead",
                     options=dict(maxfev=iters, xatol=1e-3, fatol=1e-6,
                                  initial_simplex=np.vstack([start, start + np.diag([0.25, 0.3, 0.4, 0.2, 0.006, 0.03])])))
        if best is None or r.fun < best.fun:
            best = r
    return _params_to_gaps(j, best.x, base), before, float(best.fun)
