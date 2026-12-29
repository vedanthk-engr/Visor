"""Bring-up wizard steps (Mission Control > Hardware, and scripts/hw_calibrate.py): each returns pass/fail numbers.

Order after assembly: servos (IDs, bus, temperatures) -> joint directions -> camera identity -> lens -> table ->
base -> joint zeros -> wrist mount + focus -> colours -> force baseline -> full pre-flight.
Steps that need no motion run on the real rig too; steps that move the arm run on the real rig only from the command
line (typed confirmation, slow speed, through RealSafety) - the app runs them on the Mock rig.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

STEPS = [
    dict(id="servos", name="Servos and IDs", motion=False,
         what="All six servos answer on the bus with IDs 1-6, voltage in range, nothing hot. On a new arm first run "
              "LeRobot's motor setup and calibration (lerobot-setup-motors, lerobot-calibrate).",
         real="python scripts/preflight.py --real"),
    dict(id="directions", name="Joint directions", motion=True,
         what="Each joint is nudged +5 degrees and back: the encoder must move the same way as the twin "
              "(a reversed motor or a wrong calibration file shows up here before anything else).",
         real="python scripts/hw_calibrate.py directions --real"),
    dict(id="cameras", name="Which camera is which", motion=False,
         what="Overhead sees the table, wrist sees the jaw; the two slots must be different devices.",
         real="python scripts/hw_cameras.py"),
    dict(id="intrinsics", name="Camera lens", motion=False,
         what="Checkerboard shown at 12 poses; solves focal length and distortion.",
         real="python scripts/hw_calibrate.py intrinsics --real"),
    dict(id="table", name="Table plane (ArUco)", motion=False,
         what="Marker board flat on the table; solves where the camera is.",
         real="python scripts/hw_calibrate.py table --real"),
    dict(id="base", name="Robot base", motion=True,
         what="Real arm: guide the limp arm by hand onto 6 dots of the ArUco board (12 touches). Mock: the marked wrist "
              "moves to 5 poses. Solves the base position and rotation.",
         real="python scripts/hw_calibrate.py touch --real"),
    dict(id="joints", name="Joint zeros", motion=True,
         what="Compares encoder angles with the camera; solves the zero offsets (autonomy gate: RMS < 5 mm).",
         real="python scripts/hw_calibrate.py joints --real"),
    dict(id="wrist", name="Wrist mount and focus", motion=False, wrist=True,
         what="Focus at 8 to 15 cm, lens, and the camera's tilt on the gripper, found with a cube between the fingers.",
         real="python scripts/hw_calibrate.py wrist --real"),
    dict(id="colors", name="Cube colours", motion=False,
         what="Measures the cubes' hue under the venue light.",
         real="python scripts/hw_calibrate.py colors --real"),
    dict(id="force", name="Force baseline", motion=True,
         what="Free-space poses with the workspace empty; the force supervisor is OFF by default (see DECISIONS.md), "
              "the baseline is still recorded for diagnostics.",
         real="python scripts/preflight.py --real --force-calibrate"),
    dict(id="preflight", name="Pre-flight", motion=False,
         what="Everything at once: cameras, exposure, servos, calibration age and position, models and freeze, safety "
              "devices, disk. Green = ready for shadow mode.",
         real="python scripts/preflight.py --real --save-ref"),
]


def mock_backend(mode: str = "overhead_wrist", config: str = "config.yaml"):
    """The calibrated Mock rig (calib/mock), as the run scripts build it."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_real import _build_backend
    from visor.modes import apply_mode
    from visor.paths import load_config
    cfg = apply_mode(load_config(ROOT / config), mode)
    be, calib = _build_backend(argparse.Namespace(backend="mock", mock_seed=0, slow=True), cfg)
    return be, calib, cfg


def check_directions(backend, nudge: float = 0.087, steps: int = 30) -> dict:
    """Nudge each arm joint +``nudge`` rad and back through the safety layer; the measured joint must follow with
    the right sign and roughly the right size."""
    q0 = backend.joints().copy()
    out, ok = {}, True
    for j in range(5):
        tgt = q0.copy()
        tgt[j] += nudge
        for _ in range(steps):
            backend.step(tgt)
        d = float(backend.joints()[j] - q0[j])
        for _ in range(steps):
            backend.step(q0)
        good = d > 0.5 * nudge and d < 1.5 * nudge
        ok &= good
        out[f"joint{j + 1}_moved_deg"] = round(float(np.degrees(d)), 2)
    return dict(name="directions", ok=bool(ok), residuals=out,
                values=dict(expected_deg=round(float(np.degrees(nudge)), 1)))


def run_mock(step: str, mode: str = "overhead_wrist") -> dict:
    """Run one wizard step on the Mock rig (Mission Control)."""
    if step in ("intrinsics", "table", "base", "joints", "colors", "wrist"):
        from visor.hw.calibrate import run_mock_calibration
        return run_mock_calibration(step)
    from visor.hw import preflight as PF
    be, calib, cfg = mock_backend(mode)
    try:
        if step == "servos":
            cs = PF.check_servos(be)
            return dict(name=step, ok=all(c["level"] != "fail" for c in cs),
                        residuals={c["name"]: c["value"] for c in cs}, fixes=[c["fix"] for c in cs if c["fix"]])
        if step == "directions":
            be.safety.connect()
            return check_directions(be)
        if step in ("cameras", "preflight"):
            from visor.control.primitives import PARK_Q
            from visor.sim.randomize import sample_scene
            be.reset_episode(sample_scene(1300000, "standard"), PARK_Q)
            if step == "cameras":
                cs = PF.check_cameras(be, mode, None)
            else:
                cs = PF.run(be, cfg, calib)["checks"]
            return dict(name=step, ok=all(c["level"] != "fail" for c in cs),
                        residuals={c["name"]: f"{c['level'].upper()} {c['value']}" for c in cs},
                        fixes=[f"{c['name']}: {c['fix']}" for c in cs if c["fix"]])
        if step == "force":
            fc = (cfg.get("safety") or {}).get("force") or {}
            p = calib / fc.get("baseline", "force_baseline.json")
            return dict(name=step, ok=True, residuals={"baseline": "present" if p.exists() else "not recorded",
                                                     "supervisor": "on" if fc.get("enabled", True) else "off by design"})
        raise ValueError(step)
    finally:
        if be.safety is not None:
            be.safety.stop(True, "wizard step done")
