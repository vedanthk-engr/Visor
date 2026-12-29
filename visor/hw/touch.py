"""Touch calibration: where the robot base stands, without the wrist marker.

The operator guides the tip of the FIXED finger by hand (torque off, bus read-only) onto six marker corners of the printed ArUco
board, twelve touches in all, some with the gripper leaned. Forward kinematics of the touches must land on the dots, which
gives the base (x, y, yaw, height) in the table frame and the zero errors of shoulder lift, elbow and wrist flex. The board must lie
where it lies for ``hw_calibrate.py table``: both use its centre as the table origin. Valid until the base or board moves,
or the arm is calibrated again with LeRobot.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import least_squares

from visor.hw.calib_targets import ARUCO
from visor.robot_spec import SPEC

TIP_LOCAL = np.array([-0.00967, 0.0, -0.10431])       # fixed finger's tip in the frame of SPEC.fixed_jaw_body (from its mesh)
_P = ARUCO["marker_m"] + ARUCO["sep_m"]
# The near left corner (seen from behind the arm) of six markers in the table frame (m): a sharp point, unlike the centre. The board's title edge faces the arm (+y). Numbered as the operator sees
# them from behind the arm: 1 near left, 2 near right, 3 middle left, 4 middle right, 5 far left, 6 far right.
DOTS = np.array([[1.5, 1], [-1.5, 1], [0.5, 0], [-0.5, 0], [1.5, -1], [-1.5, -1]]) * _P + ARUCO["marker_m"] / 2
UP, IN, OUT = "gripper upright", "gripper leaned: top TOWARDS the arm", "gripper leaned: top AWAY from the arm"
# only leans that the wrist can reach: AWAY works close to the arm only, and 5 and 6 are never quite upright
PLAN = [(0, UP), (1, UP), (2, UP), (3, UP), (4, UP), (5, UP), (0, OUT), (1, OUT), (2, IN), (3, IN), (4, IN), (5, IN)]
MIN_LEAN_DEG = 8.0             # against the upright touch of the same corner
MAX_RMS_MM, MAX_MM, MAX_ZERO_DEG = 3.0, 7.0, 25.0


class StaleBase(RuntimeError):
    """The saved base does not belong to the arm's present calibration."""


def fit_touches(ik, Q, dots) -> dict:
    """Base and joint zero errors (added to ``Q``) that put the fingertip of every touch on its dot, at table height."""
    Q, dots = np.asarray(Q, float), np.asarray(dots, float)

    def tips(x):
        o = np.r_[0.0, x[3:6], 0.0]
        B = np.array([ik.fk_point(q[:5] + o, SPEC.fixed_jaw_body, TIP_LOCAL) for q in Q])
        c, s = math.cos(x[2]), math.sin(x[2])
        return np.c_[x[0] + c * B[:, 0] - s * B[:, 1], x[1] + s * B[:, 0] + c * B[:, 1], B[:, 2] + x[6]]

    def err(x):
        return 1000 * (tips(x) - np.c_[dots, np.zeros(len(dots))])

    best = None
    for yaw in (0.0, math.pi / 2, math.pi, -math.pi / 2):              # the board may lie the wrong way round: find out
        p = np.array([0.22 * -math.sin(yaw), 0.22 * math.cos(yaw), yaw, 0, 0, 0, 0])
        r = least_squares(lambda x: np.r_[err(x).ravel(), 0.05 * np.degrees(x[3:6]), 200 * x[6]], p, loss="soft_l1", f_scale=3.0, x_scale="jac")
        if best is None or r.cost < best.cost:
            best = r
    x = best.x
    e = np.linalg.norm(err(x), axis=1)
    yaw = (x[2] + math.pi) % (2 * math.pi) - math.pi
    return dict(base=[float(x[0]), float(x[1]), float(yaw)], height_mm=1000 * float(x[6]), zeros_deg=np.degrees(x[3:6]).tolist(), mm=e.tolist(),
                rms_mm=float(np.sqrt(np.mean(e ** 2))))


def solve(ik, Q, plan=PLAN) -> dict:
    """The calibration result (``write_result`` format). Up to two bad touches are left out and named."""
    dots = np.array([DOTS[i] for i, _ in plan])
    keep, dropped = list(range(len(plan))), []
    f = fit_touches(ik, Q, dots)
    while len(dropped) < 2 and max(f["mm"]) > max(4.0, 2.5 * float(np.median(f["mm"]))):
        k = keep.pop(int(np.argmax(f["mm"])))
        dropped.append(k + 1)
        f = fit_touches(ik, np.asarray(Q)[keep], dots[keep])
    b, worst = f["base"], max(f["mm"])
    error = ""
    if len(keep) < 10:
        error = "too few good touches"
    elif f["rms_mm"] > MAX_RMS_MM or worst > MAX_MM:
        error = f"the touches do not agree (rms {f['rms_mm']:.1f} mm, worst {worst:.1f} mm): the tip was not exactly on the corners, or the board or base moved"
    elif max(map(abs, f["zeros_deg"])) > MAX_ZERO_DEG:
        error = "a joint zero is more than 25 deg off: run lerobot-calibrate again"
    elif abs(b[2]) > math.radians(60):
        error = "the board lies the wrong way round: turn it so that its TITLE edge is nearest to the arm, then repeat"
    return dict(name="base", method="touch", ok=not error, error=error, base=b, zeros_deg=f["zeros_deg"], per_touch_mm=[round(v, 2) for v in f["mm"]],
                residuals=dict(rms_mm=f["rms_mm"], max_mm=float(worst), poses=len(keep), left_out=dropped),
                values=dict(x=b[0], y=b[1], yaw_deg=math.degrees(b[2]), lift_zero_deg=f["zeros_deg"][0],
                            elbow_zero_deg=f["zeros_deg"][1], wrist_zero_deg=f["zeros_deg"][2], base_height_mm=f["height_mm"]))


# ---------------------------------------------------------------------- operator
def sample(reader, seconds: float = 0.5) -> tuple[np.ndarray, float]:
    """Mean joint angles over ``seconds`` and how much they moved meanwhile (deg)."""
    S, t0 = [], time.time()
    while time.time() - t0 < seconds:
        s = reader.read_once()
        if s.torque_enabled:
            raise RuntimeError("the motors are holding the arm (torque is on): switch the servo supply off and on, then start again")
        S.append(s.q)
    S = np.array(S)
    return S.mean(0), float(np.degrees(np.ptp(S[:, :5], axis=0)).max())


def lean_error(plan, Q, k: int, q) -> str:
    """Is touch ``k`` leaned the way it should be? Compared with the upright touch of the same corner (joint zeros cancel)."""
    i, how = plan[k]
    ref = next((Q[j] for j in range(min(k, len(Q))) if plan[j] == (i, UP)), None)
    if how == UP or ref is None:
        return ""
    lean = math.degrees(sum(q[1:4]) - sum(ref[1:4])) * (1 if how == OUT else -1)
    if lean >= MIN_LEAN_DEG:
        return ""
    return f"leaned {abs(lean):.0f} deg the WRONG way" if lean < -MIN_LEAN_DEG else f"leaned only {max(lean, 0):.0f} deg, about 15 are needed"


def collect(reader, ask=input, say=print, plan=PLAN, Q=None, redo=None) -> list[np.ndarray]:
    """All touches of ``plan``; with ``Q`` and ``redo`` (indices) only those again."""
    if redo is not None:
        Q = list(Q)
        for k in redo:
            Q[k] = _touch(reader, ask, say, plan, Q, k)
        return Q
    Q = []
    while len(Q) < len(plan):
        q = _touch(reader, ask, say, plan, Q, len(Q))
        Q = Q[:-1] if q is None else Q + [q]
    return Q


def _touch(reader, ask, say, plan, Q, k: int) -> np.ndarray | None:
    """One touch; None = the operator wants to go back."""
    i, how = plan[k]
    while True:
        a = ask(f"[{k + 1}/{len(plan)}] corner {i + 1}, {how}. Tip on the corner, hold still, ENTER (b = back, q = quit): ").strip().lower()
        if a == "q":
            raise KeyboardInterrupt
        if a == "b":
            return None if k == len(Q) else Q[k]
        try:
            q, moved = sample(reader)
        except RuntimeError as e:
            if "torque" in str(e):
                raise
            say(f"    not read ({e}). Same corner again.")
            continue
        if moved > 0.6:
            say(f"    the arm moved {moved:.1f} deg while reading. Hold it still, same corner again.")
            continue
        bad = lean_error(plan, Q, k, q)
        if bad:
            say(f"    {bad}. {how[0].upper() + how[1:]}, same corner again.")
            continue
        say("    ok")
        return q


# ---------------------------------------------------------------------- files
def lerobot_offsets(robot_id: str) -> dict:
    from visor.hw.arm_reader import load_calibration
    return {m: v["homing_offset"] for m, v in load_calibration(robot_id).items()}


def save_zeros(jm, zeros_deg, robot_id: str, path: Path, how: str = "touch calibration") -> None:
    """Add the measured zero errors to the joint map; they are void after the next LeRobot calibration (JointMap.load)."""
    d = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}) if path.exists() else {}
    off = np.degrees(jm.offset_rad) + np.r_[0.0, zeros_deg, 0.0]
    d.update(sign=jm.sign.astype(int).tolist(), offset_deg=[round(float(v), 3) for v in off],
             note=f"{time.strftime('%Y-%m-%d %H:%M')} zeros of lift, elbow and wrist flex measured by {how}",
             measured_with=dict(file=f"~/.cache/huggingface/lerobot/calibration/robots/so_follower/{robot_id}.json",
                                homing_offset=lerobot_offsets(robot_id)))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")


def _rough(calib_dir: Path, robot_id: str) -> tuple[list[float], list[float]]:
    """Base and zero errors from the last touches, also failed ones (a few mm off): enough to plan safe heights with."""
    from visor.control.ik import IKSolver
    from visor.hw.joint_map import JointMap
    p = calib_dir / "touch_last.json"
    d = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    if d.get("homing_offset") != lerobot_offsets(robot_id) or "points_m" not in d:
        raise RuntimeError("no touches of this arm calibration: run scripts/hw_calibrate.py touch --real first")
    f = solve(IKSolver(), np.radians(np.array(d["q_deg"])), [tuple(v) for v in d["plan"]])
    if f["residuals"]["rms_mm"] > 8:
        raise RuntimeError("the last touches are too far off to plan with: run scripts/hw_calibrate.py touch --real again")
    z = np.array(f["zeros_deg"]) + np.array(d["offset_deg"])[1:4] - np.degrees(JointMap.load().offset_rad)[1:4]
    return f["base"], z.tolist()


def saved_base(calib_dir: str | Path, robot_id: str) -> list[float] | None:
    """Base pose of the last touch calibration, for runs without the wrist marker. None: base_pose.json came from the marker
    (or is missing), so a run finds the base by itself as before."""
    p = Path(calib_dir) / "base_pose.json"
    d = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    if d.get("method") not in ("touch", "board"):
        return None
    if d.get("measured_with") != lerobot_offsets(robot_id):
        raise StaleBase("The arm was calibrated again after the touch calibration: run scripts/hw_calibrate.py touch --real.")
    return [float(v) for v in d["base"]]


def _report(r, ik, Q, rid: str, hw: dict) -> dict:
    """Save the raw touches (whatever the result), solve and print the error of every touch."""
    p = Path(hw.get("calib_dir", "calib")) / "touch_last.json"
    p.write_text(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), q_deg=np.degrees(Q).round(3).tolist(), plan=PLAN, points_m=DOTS.tolist(),
                                 offset_deg=np.degrees(r.jm.offset_rad).tolist(), homing_offset=lerobot_offsets(rid)), indent=1), encoding="utf-8")
    res = solve(ik, Q)
    out = [k - 1 for k in res["residuals"]["left_out"]]
    used = iter(res["per_touch_mm"])
    mm = [math.inf if k in out else next(used) for k in range(len(PLAN))]
    res["all_mm"] = sorted(enumerate(mm), key=lambda t: -t[1])
    print("\nerror per touch (mm): " + ", ".join(f"{k + 1}: {'left out' if e == math.inf else e}" for k, e in enumerate(mm)))
    return res


def run_real(cfg: dict) -> dict:
    """The whole step on the real arm. Never moves it: :class:`ArmReader` cannot send anything but reads."""
    from visor.control.ik import IKSolver
    from visor.hw.arm_reader import ArmReader
    hw = cfg.get("hw", {})
    rid = hw.get("robot_id", "visor_so101")
    r = ArmReader(hw.get("port"), rid)
    r.open()
    if r.warning:
        r.close_port()
        raise RuntimeError(r.warning)
    try:
        print("\nTOUCH CALIBRATION: the motors stay limp, you move the arm. Hold it, it drops when you let go.\n"
              "  - base clamped, board taped flat, its TITLE edge nearest to the arm (picture: docs/calibration_guide/touch_points.png)\n"
              "  - camera DOWN (towards the arm), moving jaw LEFT seen from behind\n"
              "  - jaw closed; touch with the tip of the FIXED finger, the one that does not move when the jaw opens\n"
              "  - target: the corner of the black square that is NEAREST TO THE ARM and LEFT, seen from behind the arm\n"
              "  - touch lightly, look from close by, never push the board or the base\n")
        Q, ik = collect(r), IKSolver()
        for again in range(4):
            res = _report(r, ik, Q, rid, hw)
            if res["ok"] or again == 3 or not res["error"].startswith(("the touches", "too few")):
                break
            bad = [k for k, e in res["all_mm"] if e > 3.0][:4]           # the worst four, worst first
            print(f"\n{res['error']}\nTouch only these again, carefully: " + ", ".join(str(k + 1) for k in bad))
            Q = collect(r, Q=Q, redo=bad)
    finally:
        r.close_port()
    res.pop("all_mm", None)
    res["measured_with"] = lerobot_offsets(rid)
    if res["ok"]:
        save_zeros(r.jm, res["zeros_deg"], rid, Path("calib/joint_map.yaml"))
    return res


def simulate(seed: int = 0, hand_mm: float = 1.0) -> dict:
    """Rehearsal without an arm: hidden base and joint zeros, hand and encoder noise. Adds the error against the truth."""
    from visor.control.ik import IKSolver
    ik, rng = IKSolver(), np.random.default_rng(seed)
    base = np.array([rng.uniform(-.02, .02), 0.22 + rng.uniform(-.02, .02), rng.uniform(-.15, .15)])
    zero = np.radians(np.r_[0, rng.uniform(-4, 4, 2), rng.uniform(-15, 15), 0])
    c, s = math.cos(base[2]), math.sin(base[2])
    Q = []
    for i, how in PLAN:
        d = DOTS[i] + rng.normal(0, hand_mm / 1000, 2) - base[:2]
        t = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], 0.0])
        q0 = ik.solve_robust(t + [0, 0, 0.02], 0.0, None)[0]
        lean = q0[1:4].sum() + {UP: 0.0, IN: -0.35, OUT: 0.3}[how]
        r = least_squares(lambda q: np.r_[100 * (ik.fk_point(q, SPEC.fixed_jaw_body, TIP_LOCAL) - t), 0.3 * (q[1:4].sum() - lean), q[4] - q0[4]],
                          np.clip(q0, ik.lo + 1e-6, ik.hi - 1e-6), bounds=(ik.lo, ik.hi))
        Q.append(r.x - zero + np.radians(rng.normal(0, 0.1, 5)))
    res = solve(ik, Q)
    res["truth_check"] = dict(base_err_mm=1000 * math.hypot(res["base"][0] - base[0], res["base"][1] - base[1]),
                              yaw_err_deg=abs(math.degrees(res["base"][2] - base[2])),
                              zero_err_deg=float(np.abs(np.array(res["zeros_deg"]) - np.degrees(zero[1:4])).max()))
    return res
