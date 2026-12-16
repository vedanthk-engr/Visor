"""Calibration tools (Stage 4). Every sub-command works on the Mock rig (default) and on the real camera/arm.

    python scripts/hw_calibrate.py all                      # Mock: intrinsics, table, base, joints, colors -> calib/mock/
    python scripts/hw_calibrate.py intrinsics --real        # real camera (no arm motion)
    python scripts/hw_calibrate.py table --real
    python scripts/hw_calibrate.py colors --real
    python scripts/hw_calibrate.py base --real              # MOVES THE ARM (slow, through RealSafety): typed confirmation
    python scripts/hw_calibrate.py joints --real            # MOVES THE ARM: the autonomy gate (RMS < 5 mm)

Real sub-commands write to ``hw.calib_dir`` (calib/); Mock ones to calib/mock/ and also print the error against the
hidden truth. Results are published to Mission Control when it is running (CalibrationResult telemetry).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visor.hw import calibrate as C  # noqa: E402
from visor.paths import load_config  # noqa: E402

ARM_STEPS = {"base", "joints"}


def confirm_real(steps) -> None:
    moving = sorted(set(steps) & ARM_STEPS)
    print("\n=== REAL HARDWARE ===")
    if moving:
        print(f"Steps {moving} MOVE THE ARM (slow mode, through the safety layer).")
        print("Check: workspace clear of people/objects except the table board, e-stop (power switch) within reach,")
        print("arm starts near the park pose, camera fixed.")
    word = "MOVE" if moving else "CAMERA"
    if input(f"Type {word} to continue: ").strip() != word:
        sys.exit("aborted: confirmation not given")


def run_real(steps, cfg) -> dict:
    hw = cfg.get("hw", {})
    out = Path(hw.get("calib_dir", "calib"))
    op = C.HumanOperator()
    from visor.hw.camera import USBCamera
    cam = USBCamera(hw.get("camera_index", 0), *hw.get("camera_capture", [1280, 720]),
                    calib_file=str(out / "camera.yaml"), out_size=tuple(hw.get("camera_out", [640, 480])))
    cam.connect()
    results = {}
    backend = None
    try:
        for name in steps:
            if name == "intrinsics":
                r = C.cal_intrinsics(cam, op)
            elif name == "table":
                r = C.cal_table(cam, yaml.safe_load((out / "camera.yaml").read_text(encoding="utf-8")), op,
                                board_half_t=0.0001)
            elif name == "colors":
                r = C.cal_colors(cam, op)
            elif name in ARM_STEPS:
                camp = C.load_camera(out)
                if camp is None:
                    sys.exit("run intrinsics and table first")
                if backend is None:
                    from visor.hw.factory import make_real_backend
                    from visor.robot_spec import SPEC
                    backend = make_real_backend(cfg, camp, slow=True)
                    backend.camera.disconnect()      # this script owns `cam`
                    backend.camera = cam
                    backend.safety.connect()          # torque on (after confirm_real)
                    C.move_to(backend, SPEC.park_q, max_steps=200)
                if name == "base":
                    r = C.cal_base(backend, cam, camp, backend.ik)
                else:
                    b = json.loads((out / "base_pose.json").read_text(encoding="utf-8"))["base"]
                    r = C.cal_joints(backend, cam, camp, backend.ik, b)
            else:
                raise ValueError(name)
            r["source"] = "real"
            if r.get("ok"):
                C.write_result(r, out)
            results[name] = r
    finally:
        if backend is not None:
            from visor.robot_spec import SPEC
            C.move_to(backend, SPEC.park_q, max_steps=200)
            backend.safety.stop(True, "calibration done")
            backend.robot.disconnect()
        cam.disconnect()
    return results


def publish(results: dict) -> None:
    """Best effort: send results to a running Mission Control (so its calibration panel shows them)."""
    try:
        import urllib.request
        for r in results.values():
            req = urllib.request.Request("http://127.0.0.1:8765/api/calibration_result", method="POST",
                                         data=json.dumps(r, default=float).encode(), headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=0.5)
    except Exception:
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["all", "intrinsics", "table", "base", "joints", "colors"])
    ap.add_argument("--real", action="store_true", help="real camera / arm (default: Mock rig)")
    ap.add_argument("--seed", type=int, default=0, help="Mock: hidden-gap seed")
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    steps = ["intrinsics", "table", "base", "joints", "colors"] if a.step == "all" else [a.step]
    if a.real:
        cfg = load_config(a.config)
        confirm_real(steps)
        res = run_real(steps, cfg)
    else:
        need = {"table": ["intrinsics"], "base": ["intrinsics", "table"], "joints": ["intrinsics", "table", "base"]}
        full = []
        for s in steps:
            for d in need.get(s, []) + [s]:
                if d not in full:
                    full.append(d)
        res = C.run_all_mock(seed=a.seed, steps=full)
    for name, r in res.items():
        flag = "PASS" if r.get("ok") else "FAIL"
        print(f"{name:11s} {flag}  residuals={json.dumps(r.get('residuals', {}), default=float)}"
              + (f"  vs hidden truth={json.dumps(r['truth_check'], default=float)}" if r.get("truth_check") else "")
              + (f"  error={r['error']}" if r.get("error") else ""))
    publish(res)
    if not all(r.get("ok") for r in res.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
