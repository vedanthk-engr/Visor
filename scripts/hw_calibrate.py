"""Calibration tools (Stage 4). Every sub-command works on the Mock rig (default) and on the real camera/arm.

    python scripts/hw_calibrate.py all                      # Mock: intrinsics, table, base, joints, colors -> calib/mock/
    python scripts/hw_calibrate.py intrinsics --real        # real camera (no arm motion)
    python scripts/hw_calibrate.py table --real
    python scripts/hw_calibrate.py colors --real
    python scripts/hw_calibrate.py wrist --real             # wrist camera: focus, lens, tilt (arm limp, no motion)
    python scripts/hw_calibrate.py touch --real             # robot base by hand-guided touches (arm limp, no marker, no motion)
    python scripts/hw_calibrate.py board --real             # MOVES THE ARM (slow): base, joint zeros, wrist camera from pictures of the board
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
                op.shots = out / "checker_shots"
                r = C.cal_intrinsics(cam, op)
                op.shots = None
            elif name == "table":
                r = C.cal_table(cam, yaml.safe_load((out / "camera.yaml").read_text(encoding="utf-8")), op,
                                board_half_t=0.0001)
            elif name == "colors":
                r = C.cal_colors(cam, op)
                camp, bp = C.load_camera(out), out / "base_pose.json"
                if camp is not None and bp.exists():       # the real question: does the arm's own detector see them all?
                    import cv2
                    base = json.loads(bp.read_text(encoding="utf-8"))["base"]
                    while True:
                        found, img = C.see_objects(cam, camp, base)
                        cv2.imwrite(str(out / "colors_check.png"), img[..., ::-1])
                        for k, v in found.items():
                            print(f"    {k:11s}", "NOT SEEN" if v is None else f"seen at x {1000 * v[0]:+.0f} mm, y {1000 * v[1]:+.0f} mm")
                        print(f"    picture: {out / 'colors_check.png'}")
                        lost = [k for k, v in found.items() if v is None]
                        if not lost or input("move the missing ones (shadow, glare, too close to another?), "
                                             "then press ENTER to look again (s = stop): ").strip() == "s":
                            break
                    r["ok"] = not lost                      # the detector decides; the colour numbers are for the record
                    if lost:
                        r["error"] = "not seen: " + ", ".join(lost)
            elif name == "wrist":                         # the arm stays torque-off; the jaw is closed by hand
                from visor.hw.arm_reader import find_port
                from visor.hw.robot import SO101Robot
                from visor.sim.scene import Scene
                sc = Scene()
                sc.set_camera_side(hw.get("wrist_camera_side") == "opposite")
                nominal = sc.wrist_mount()
                wcam = open_usb_camera(cfg, "wrist")
                wcam.connect()
                bot = SO101Robot(find_port(hw.get("port")), hw.get("robot_id", "visor_so101"))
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
                    backend = make_real_backend(dict(cfg, camera_mode="overhead_only"), camp, slow=True, camera=cam,
                                                use_saved_base=False)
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
    ap.add_argument("step", choices=["all", "intrinsics", "table", "base", "joints", "colors", "wrist", "directions", "touch", "board"])
    ap.add_argument("--real", action="store_true", help="real camera / arm (default: Mock rig)")
    ap.add_argument("--refit", action="store_true", help="board --real: compute again from the last recorded pictures, no motion")
    ap.add_argument("--seed", type=int, default=0, help="Mock: hidden-gap seed")
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    steps = ["intrinsics", "table", "base", "joints", "colors"] + (["wrist"] if mode_of(load_config(a.config)) == "overhead_wrist" else []) if a.step == "all" else [a.step]
    if a.step == "board":                                 # MOVES THE ARM: typed confirmation inside
        from visor.hw import board_view
        if not a.real:
            res = {"board": board_view.simulate(a.seed, print)}
        else:
            cfg = load_config(a.config)
            try:
                hw = cfg.get("hw", {})
                r = board_view.finish(Path(hw.get("calib_dir", "calib")), hw.get("robot_id", "visor_so101")) if a.refit else board_view.run_real(cfg)
            except RuntimeError as e:
                sys.exit(f"board calibration: {e}")
            if r["ok"]:
                out = Path(cfg.get("hw", {}).get("calib_dir", "calib"))
                C.write_result(dict(r, source="real"), out)
                C.write_result(dict(board_view.wrist_mount_result(r), source="real"), out)
            res = {"board": r}
    elif a.step == "touch":                                 # no camera and no motion: the operator moves the limp arm
        from visor.hw import touch
        if not a.real:
            res = {"touch": touch.simulate(a.seed)}
        else:
            cfg = load_config(a.config)
            try:
                r = touch.run_real(cfg)
            except KeyboardInterrupt:
                sys.exit("\nstopped, nothing saved")
            except RuntimeError as e:
                sys.exit(f"touch calibration: {e}")
            if r["ok"]:
                C.write_result(dict(r, source="real"), Path(cfg.get("hw", {}).get("calib_dir", "calib")))
            res = {"touch": r}
    elif a.real:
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
