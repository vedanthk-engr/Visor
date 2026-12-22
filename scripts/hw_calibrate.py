"""Calibration tools (Stage 4). Every sub-command works on the Mock rig (default) and on the real camera/arm.

    python scripts/hw_calibrate.py all                      # Mock: intrinsics, table, base, joints, colors -> calib/mock/
    python scripts/hw_calibrate.py intrinsics --real        # real camera (no arm motion)
    python scripts/hw_calibrate.py table --real
    python scripts/hw_calibrate.py colors --real
    python scripts/hw_calibrate.py wrist --real             # wrist camera: focus, lens, tilt (arm limp, no motion)
    python scripts/hw_calibrate.py base --real              # MOVES THE ARM (slow, through RealSafety): typed confirmation
    python scripts/hw_calibrate.py joints --real            # MOVES THE ARM: the autonomy gate (RMS < 5 mm)
    python scripts/hw_calibrate.py directions --real        # MOVES THE ARM: each joint +5 deg and back (sign check)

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
from visor.cameras import mode_of  # noqa: E402
from visor.hw import calibrate as C  # noqa: E402
from visor.paths import load_config  # noqa: E402

ARM_STEPS = {"base", "joints", "directions"}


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
    from visor.hw.factory import open_usb_camera
    cam = wcam = None
    if set(steps) != {"wrist"}:
        cam = open_usb_camera(cfg, "overhead")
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
            elif name == "wrist":                         # the arm stays torque-off; the jaw is closed by hand
                from visor.hw.robot import SO101Robot
                from visor.sim.scene import Scene
                nominal = Scene().wrist_mount()
                wcam = open_usb_camera(cfg, "wrist")
                wcam.connect()
                bot = SO101Robot(hw.get("port", "COM3"), hw.get("robot_id", "visor_so101"))
                bot.connect()
                try:
                    while True:
                        f = C.cal_wrist_focus(wcam)
                        print(f"sharpness {f['residuals']['sharpness']:.2f}: {f['values']['advice']}")
                        if f["ok"] or input("turn the lens ring, then press Enter (s = skip): ").strip() == "s":
                            break
                    r = C.cal_wrist(wcam, op, lambda: bot.read_state().q[5], nominal)
                finally:
                    bot.disconnect()
            elif name in ARM_STEPS:
                camp = C.load_camera(out)
                if camp is None:
                    sys.exit("run intrinsics and table first")
                if backend is None:
                    from visor.hw.factory import make_real_backend
                    from visor.robot_spec import SPEC
                    backend = make_real_backend(dict(cfg, camera_mode="overhead_only"), camp, slow=True, camera=cam)
                    backend.safety.connect()          # torque on (after confirm_real)
                    C.move_to(backend, SPEC.park_q, max_steps=200)
                if name == "directions":
                    from visor.hw.wizard import check_directions
                    r = check_directions(backend)
                elif name == "base":
                    r = C.cal_base(backend, cam, camp, backend.ik)
                else:
                    b = json.loads((out / "base_pose.json").read_text(encoding="utf-8"))["base"]
                    r = C.cal_joints(backend, cam, camp, backend.ik, b)
            else:
                raise ValueError(name)
            r["source"] = "real"
            if r.get("ok") and name != "directions":
                C.write_result(r, out)
            results[name] = r
    finally:
        if backend is not None:
            from visor.robot_spec import SPEC
            C.move_to(backend, SPEC.park_q, max_steps=200)
            backend.safety.stop(True, "calibration done")
            backend.robot.disconnect()
        for c in (cam, wcam):
            if c is not None:
                c.disconnect()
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
    ap.add_argument("step", choices=["all", "intrinsics", "table", "base", "joints", "colors", "wrist", "directions"])
    ap.add_argument("--real", action="store_true", help="real camera / arm (default: Mock rig)")
    ap.add_argument("--seed", type=int, default=0, help="Mock: hidden-gap seed")
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    steps = ["intrinsics", "table", "base", "joints", "colors"] + (["wrist"] if mode_of(load_config(a.config)) == "overhead_wrist" else []) if a.step == "all" else [a.step]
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
        if a.step == "directions":
            from visor.hw.wizard import run_mock
            res = {"directions": run_mock("directions")}
        else:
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
