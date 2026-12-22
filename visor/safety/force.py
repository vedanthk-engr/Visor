"""Force / torque supervisor: per-servo load against a gravity-compensated baseline for the current pose.

The STS3215 reports "present load" (fraction of stall torque). Gravity alone loads the shoulder and elbow differently
in every pose, so a fixed limit is either blind (high) or trips on its own (low). Instead:

1. **Calibration** (preflight, arm in free space: wrist and fingertips >= 10 cm above the table): the arm is held still
   in 45 poses; the load of every servo is fitted as
   a linear function of gravity features ``sin`` / ``cos`` of sums and differences of the pitch joints (the gravity
   torque of a planar chain is a sum of such terms, whatever the joint sign conventions). The residual spread gives a
   per-joint threshold. Saved to ``calib/force_baseline.json`` (Mock: ``calib/mock/force_baseline.json``).
   A second sweep moves between the poses at the active speed profile and fits a motion envelope (threshold + kv |qd| +
   ka |qdd|) above every free-motion residual: fast motion loads the servos far more than gravity (Mock: up to 0.9 of
   stall), so the supervisor is sensitive at rest and in slow phases (descend, grasp, place - where contacts happen) and
   leaves fast free moves to RealSafety's absolute load limit.
2. **Supervision** (every control step): residual = measured load - baseline(q). Above the envelope for ``hold_s`` ->
   ``force_hold`` (a ``safety_hold``: the arm holds its pose);
   ``max_holds`` holds within ``window_s`` -> torque off (``auto_hard_stop``).
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

PITCH = (1, 2, 3)          # shoulder_lift, elbow_flex, wrist_flex


def features(q: np.ndarray) -> np.ndarray:
    """Gravity features of joint vector(s) ``q`` (..., >=4) -> (..., 15)."""
    q = np.asarray(q, float)
    a, b, c = q[..., 1], q[..., 2], q[..., 3]
    ang = [a, a + b, a - b, a + b + c, a + b - c, a - b + c, a - b - c]
    return np.stack([np.ones_like(a)] + [f(x) for x in ang for f in (np.sin, np.cos)], -1)


@dataclass
class ForceBaseline:
    W: list                      # (15, 6) weights
    sigma: list                  # (6,) residual std at rest
    threshold: list              # (6,) residual threshold at rest
    n_poses: int = 0
    kv: list = field(default_factory=lambda: [0.12] * 6)    # threshold increase per rad/s (motion envelope)
    ka: list = field(default_factory=lambda: [0.0] * 6)     # ... per rad/s^2
    created: str = ""
    source: str = ""

    def predict(self, q: np.ndarray) -> np.ndarray:
        return features(q) @ np.asarray(self.W)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=1))

    @staticmethod
    def load(path: str | Path) -> "ForceBaseline":
        return ForceBaseline(**json.loads(Path(path).read_text()))


def fit_baseline(Q: np.ndarray, L: np.ndarray, k_sigma: float = 5.0, floor: float = 0.08, ridge: float = 1e-3,
                 source: str = "") -> ForceBaseline:
    """Fit loads ``L`` (n, 6) in poses ``Q`` (n, 6) measured at rest."""
    X = features(Q)
    W = np.linalg.solve(X.T @ X + ridge * np.eye(X.shape[1]), X.T @ L)
    r = L - X @ W
    sig = r.std(0)
    thr = np.maximum(floor, k_sigma * sig + 0.03)
    return ForceBaseline(W.tolist(), sig.round(5).tolist(), thr.round(4).tolist(), len(Q), time.strftime("%Y-%m-%d %H:%M:%S"), source)


def fit_envelope(base: ForceBaseline, R: np.ndarray, V: np.ndarray, A: np.ndarray, margin: float = 1.15) -> ForceBaseline:
    """Smallest kv, ka >= 0 with threshold + kv |qd| + ka |qdd| above every free-motion residual |R| (per joint, LP)."""
    from scipy.optimize import linprog
    kv, ka = [], []
    for j in range(6):
        need = np.abs(R[:, j]) - base.threshold[j]
        m = need > 0
        if not m.any():
            kv.append(0.0); ka.append(0.0)
            continue
        res = linprog(c=[V[:, j].sum(), A[:, j].sum()], A_ub=-np.c_[V[m, j], A[m, j]], b_ub=-need[m], bounds=[(0, None), (0, None)])
        x = res.x if res.success else np.array([need.max() / max(V[:, j].max(), 1e-3), 0.0])
        kv.append(float(x[0] * margin)); ka.append(float(x[1] * margin))
    base.kv, base.ka = np.round(kv, 4).tolist(), np.round(ka, 5).tolist()
    return base


def calibration_poses(n: int = 40, seed: int = 0) -> np.ndarray:
    """Poses for the preflight sweep: arm in free space above the table, gripper half open."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        q = np.array([rng.uniform(-0.8, 0.8), rng.uniform(-1.2, 0.3), rng.uniform(-0.3, 1.4), rng.uniform(-1.0, 1.0),
                      rng.uniform(-1.0, 1.0), 0.6])
        out.append(q)
    return np.asarray(out)


def free_space(ik, q, min_z: float = 0.10) -> bool:
    """Wrist and fingertips at least ``min_z`` above the table: nothing can touch the arm (a pose in contact with the
    table or a bin carries contact forces, not gravity, and ruins the fit)."""
    from visor.robot_spec import SPEC
    p, R = ik.fk(np.asarray(q, float)[:5])
    tip = p - R[:, 1] * SPEC.tip_below_site
    return bool(tip[2] > min_z and p[2] > min_z)


def calibrate(backend, poses: np.ndarray | None = None, approach_steps: int = 40, hold_steps: int = 20, measure_steps: int = 6,
              is_safe=None, n: int = 45, settle_max: int = 160) -> ForceBaseline:
    """Drive ``backend`` (HardwareBackend, through RealSafety) to ``n`` free-space poses, hold still, average the load.
    ``is_safe(q)``: extra pose filter (default: the geofence)."""
    if poses is None:
        poses = calibration_poses(6 * n, seed=1)
    ok = lambda q: free_space(backend.ik, q) and (is_safe(q) if is_safe else backend.safety is None or backend.safety.geofence(q) is None)
    poses = [q for q in poses if ok(q)][:n]
    Q, L = [], []
    for q in poses:
        q0 = backend.joints()
        for k in range(1, approach_steps + 1):
            backend.step(q0 + (q - q0) * min(1.0, k / (approach_steps * 0.6)))
        for _ in range(settle_max):                     # slow speed profiles take longer: wait until there and still
            st = backend.robot_state()
            if np.abs(st.q[:5] - q[:5]).max() < 0.01 and np.abs(st.qd[:5]).max() < 0.02:
                break
            backend.step(q)
        loads = []
        for i in range(hold_steps):
            backend.step(q)
            if i >= hold_steps - measure_steps:
                loads.append(backend.robot_state().load.copy())
        Q.append(backend.joints())
        L.append(np.mean(loads, 0))
    base = fit_baseline(np.asarray(Q), np.asarray(L), source=getattr(backend, "source", ""))
    # motion envelope: move between the same poses at the active speed profile and record the residuals
    R, V, A, prev = [], [], [], None
    for q in poses[::-1]:
        q0 = backend.joints()
        for k in range(1, approach_steps + 1):
            backend.step(q0 + (q - q0) * min(1.0, k / (approach_steps * 0.35)))
            st = backend.robot_state()
            acc = np.zeros(6) if prev is None else (st.qd - prev) / getattr(backend, "dt", 0.05)
            prev = st.qd.copy()
            R.append(st.load - base.predict(st.q)); V.append(np.abs(st.qd)); A.append(np.abs(acc))
    return fit_envelope(base, np.asarray(R), np.asarray(V), np.asarray(A))


@dataclass
class ForceConfig:
    hold_s: float = 0.10          # residual above threshold this long -> hold
    max_holds: int = 3            # this many holds ...
    window_s: float = 30.0        # ... within this window -> torque off
    resume_s: float = 1.0         # residual below threshold this long -> the hold may be released
    joints: tuple = (0, 1, 2, 3, 4)   # the gripper squeezes cubes on purpose: not supervised


@dataclass
class ForceSupervisor:
    baseline: ForceBaseline
    cfg: ForceConfig = field(default_factory=ForceConfig)
    state: str = "ok"             # ok | hold | off

    def __post_init__(self):
        self._since: dict[int, float] = {}
        self._clear_since: float | None = None
        self.holds: list[float] = []
        self.events: list[dict] = []
        self.last_residual = np.zeros(6)
        self._qd_prev, self._t_prev = None, None

    def residual(self, q, load) -> np.ndarray:
        return np.asarray(load, float) - self.baseline.predict(np.asarray(q, float))

    def update(self, t: float, q, qd, load) -> str | None:
        """One state sample. Returns ``force_hold``, ``auto_hard_stop``, ``force_clear`` or None."""
        r = self.residual(q, load)
        self.last_residual = r
        qd = np.asarray(qd, float)
        acc = np.zeros(6) if self._qd_prev is None or t <= self._t_prev else (qd - self._qd_prev) / (t - self._t_prev)
        self._qd_prev, self._t_prev = qd.copy(), t
        b = self.baseline
        thr = np.asarray(b.threshold) + np.asarray(b.kv) * np.abs(qd) + np.asarray(b.ka) * np.abs(acc)
        over = [j for j in self.cfg.joints if abs(r[j]) > thr[j]]
        if self.state == "off":
            return None
        if self.state == "hold":
            if over:
                self._clear_since = None
                return None
            self._clear_since = t if self._clear_since is None else self._clear_since
            if t - self._clear_since >= self.cfg.resume_s:
                return "force_clear"
            return None
        for j in list(self._since):
            if j not in over:
                self._since.pop(j)
        for j in over:
            t0 = self._since.setdefault(j, t)
            if t - t0 >= self.cfg.hold_s - 1e-9:
                self.holds = [h for h in self.holds if t - h <= self.cfg.window_s] + [t]
                self._since.clear()
                self._clear_since = None
                ev = dict(t=t, joint=j, residual=round(float(r[j]), 3), threshold=round(float(thr[j]), 3))
                if len(self.holds) >= self.cfg.max_holds:
                    self.state = "off"
                    self.events.append(dict(ev, kind="auto_hard_stop", detail=f"{len(self.holds)} force holds in {self.cfg.window_s:.0f} s"))
                    return "auto_hard_stop"
                self.state = "hold"
                self.events.append(dict(ev, kind="force_hold"))
                return "force_hold"
        return None

    def release(self) -> None:
        if self.state == "hold":
            self.state = "ok"
            self._clear_since = None
