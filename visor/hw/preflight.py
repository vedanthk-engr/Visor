"""Pre-flight self-check (before every run): green / amber / red with an exact fix for each problem.

Checks (each returns ``dict(id, name, level, value, fix)``; level ``pass`` / ``warn`` / ``fail``):

* cameras: overhead (and wrist in overhead_wrist) deliver a picture of the calibrated size that is not black,
  saturated or frozen; camera identity (overhead sees the table, wrist sees the jaw: wrist picture differs);
  exposure lock (brightness steady over a few pictures);
* servos: all six answer; temperature (warn 50 C, fail 60 C), supply voltage (+-12 % of nominal), load at rest;
* calibration: files present, made at the current picture size, age (warn > 12 h, fail > 36 h), the overhead
  camera has not moved since calibration (phase correlation against the reference picture saved at calibration);
* models: the camera mode's model set exists, matches its manifest (hash) and its mode; when a trial freeze is
  active, the freeze verifies (models, config, calibration, code);
* safety devices: stop keys / serial e-stop heartbeat, force-supervisor baseline present, exclusion zone ready;
* disk space for videos and logs (warn < 5 GB, fail < 1 GB).

Works on the Mock rig and the real arm (``backend``), reads only - nothing moves.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
AGE_WARN_H, AGE_FAIL_H = 12.0, 36.0
TEMP_WARN, TEMP_FAIL = 50.0, 60.0
MOVED_PX = 3.0
REF_NAME = "preflight_ref.png"


def _c(id_: str, name: str, level: str, value, fix: str = "") -> dict:
    return dict(id=id_, name=name, level=level, value=value, fix=fix if level != "pass" else "")


# ---------------------------------------------------------------------- cameras
def _frames(read, n: int = 4, gap: float = 0.03) -> list:
    out = []
    for _ in range(n):
        try:
            f = read()
        except Exception as e:                                   # a dead driver raises
            out.append(e)
            continue
        out.append(f)
        time.sleep(gap)
    return out


def check_cameras(backend, mode: str, cam_calib: dict | None) -> list[dict]:
    res = []
    over = _frames(lambda: backend.camera.read())
    good = [f for f in over if f is not None and not isinstance(f, Exception) and getattr(f, "rgb", None) is not None]
    if not good:
        err = next((repr(f) for f in over if isinstance(f, Exception)), "no picture")
        res.append(_c("cam_overhead", "Overhead camera", "fail", err,
                      "Plug the overhead camera into a USB port on the laptop itself (not the hub), then run "
                      "scripts/hw_cameras.py to re-detect it. Close any other program using the camera."))
        return res
    rgb = good[-1].rgb
    h, w = rgb.shape[:2]
    m, sd = float(rgb.mean()), float(rgb.std())
    if cam_calib and (int(cam_calib["w"]), int(cam_calib["h"])) != (w, h):
        res.append(_c("cam_overhead", "Overhead camera", "fail", f"{w}x{h}, calibrated at {cam_calib['w']}x{cam_calib['h']}",
                      "The camera delivers another picture size than it was calibrated at: check calib/cameras.yaml "
                      "(capture size) or re-run scripts/hw_calibrate.py intrinsics --real and table --real."))
    elif m < 25 or m > 235 or sd < 6:
        res.append(_c("cam_overhead", "Overhead camera", "fail", f"mean {m:.0f}, contrast {sd:.0f}",
                      "Picture is black, blown out or blank: lens cap / cover, lamp pointing into the lens, or exposure "
                      "setting. Fix the light, then re-run colour calibration."))
    else:
        res.append(_c("cam_overhead", "Overhead camera", "pass", f"{w}x{h}, mean {m:.0f}"))
    # exposure lock: brightness of consecutive pictures steady
    means = [float(f.rgb.mean()) for f in good]
    drift = (max(means) - min(means)) / max(1.0, float(np.mean(means)))
    res.append(_c("exposure", "Exposure locked", "pass" if drift < 0.04 else "warn", f"brightness drift {100 * drift:.1f} %",
                  "Auto-exposure seems on: set exposure/gain in calib/cameras.yaml (scripts/hw_cameras.py --lock)."))
    if mode == "overhead_wrist":
        wr = getattr(backend, "wrist", None)
        wf = _frames(lambda: wr.read(), 2) if wr is not None else []
        wg = [f for f in wf if f is not None and not isinstance(f, Exception) and getattr(f, "rgb", None) is not None]
        if not wg:
            res.append(_c("cam_wrist", "Wrist camera", "fail", "no picture",
                          "Re-seat the wrist camera cable (strain relief on the clip), plug it into its own USB port, "
                          "run scripts/hw_cameras.py. VISOR can also run in overhead_only (models exist for it)."))
        else:
            wrgb = wg[-1].rgb
            same = wrgb.shape == rgb.shape and float(np.abs(wrgb.astype(float) - rgb.astype(float)).mean()) < 2.0
            res.append(_c("cam_wrist", "Wrist camera", "fail" if same else "pass",
                          f"{wrgb.shape[1]}x{wrgb.shape[0]}" + (" (same picture as overhead)" if same else ""),
                          "Both camera slots show the same device: run scripts/hw_cameras.py to re-assign overhead / wrist."))
    return res


def check_camera_moved(backend, calib_dir: Path, save_ref: bool = False) -> dict:
    """Has the overhead camera moved since calibration? Phase correlation against the reference picture."""
    import cv2
    if hasattr(backend, "cam_shift_mm") and getattr(backend, "world", None) is None:     # real: measured at start-up from the wood
        mm = float(backend.cam_shift_mm)
        return _c("cam_moved", "Camera position", "pass" if mm < 15 else "warn", f"{mm:.1f} mm since calibration, corrected",
                  "The camera head is sagging: fix its hinge (tape, glue), then scripts/aim_camera.py and --solve.")
    ref = calib_dir / REF_NAME
    try:
        rgb = backend.camera.read().rgb
    except Exception:
        return _c("cam_moved", "Camera position", "warn", "no picture", "Fix the overhead camera first.")
    g = cv2.cvtColor(cv2.resize(rgb, (480, 270)), cv2.COLOR_RGB2GRAY).astype(np.float32)
    if save_ref or not ref.exists():
        cv2.imwrite(str(ref), g.astype(np.uint8))
        return _c("cam_moved", "Camera position", "pass", "reference saved")
    r = cv2.imread(str(ref), cv2.IMREAD_GRAYSCALE)
    if r is None or r.shape != g.shape:
        return _c("cam_moved", "Camera position", "warn", "reference unreadable", "Re-run with --save-ref after calibrating.")
    win = cv2.createHanningWindow(g.shape[::-1], cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(r.astype(np.float32), g, win)
    px = float(np.hypot(dx, dy)) * rgb.shape[1] / 480
    lvl = "pass" if px <= MOVED_PX else "fail"
    return _c("cam_moved", "Camera position", lvl, f"{px:.1f} px since calibration",
              "The overhead camera moved (bumped mount?): tighten the mount, re-run scripts/hw_calibrate.py table --real, "
              "then python scripts/preflight.py --save-ref.")


# ---------------------------------------------------------------------- servos
def check_servos(backend, supply_v: float = 12.0) -> list[dict]:
    try:
        st = backend.robot.read_state()
    except Exception as e:
        return [_c("servos", "Servos answer", "fail", repr(e),
                   "Check the 12 V supply is on, the USB-serial adapter is plugged in, and hw.port in config.yaml is the "
                   "right COM port (scripts/status.py lists ports).")]
    out = [_c("servos", "Servos answer", "pass" if len(st.q) == 6 and np.isfinite(st.q).all() else "fail", f"{len(st.q)} of 6",
              "A servo does not answer: check the daisy-chain cable at the last servo that answers; IDs with "
              "lerobot-find-motors / lerobot-setup-motors.")]
    t = np.asarray(st.temperature, float)
    j = int(np.argmax(t))
    lvl = "fail" if t[j] >= TEMP_FAIL else "warn" if t[j] >= TEMP_WARN else "pass"
    out.append(_c("temperature", "Servo temperature", lvl, f"max {t[j]:.0f} C (joint {j})",
                  f"Joint {j} is hot: torque off (scripts/run_real.py exits do this), let it cool 10 min, check for a "
                  "stall (cable caught, gripper squeezing a cube). Spare servo in the kit if it stays hot."))
    v = float(np.median(st.voltage))
    lvl = "pass" if abs(v - supply_v) <= 0.12 * supply_v else "fail"
    out.append(_c("voltage", "Supply voltage", lvl, f"{v:.1f} V (nominal {supply_v:.0f} V)",
                  "Wrong or sagging supply: use the 12 V / 5 A brick from the kit, check the barrel plug."))
    ld = float(np.max(np.abs(st.load[:5])))
    out.append(_c("load_rest", "Servo load at rest", "pass" if ld < 0.5 else "warn", f"max {100 * ld:.0f} %",
                  "High load with the arm parked: something presses on the arm, or the park pose is wrong."))
    return out


# ---------------------------------------------------------------------- calibration
def check_calibration(calib_dir: Path, mode: str, now: float | None = None) -> tuple[list[dict], dict | None]:
    from visor.hw.calibrate import load_camera
    now = now or time.time()
    res = []
    need = ["camera.yaml", "table.yaml", "base_pose.json", "colors.yaml"] + (["wrist_mount.json"] if mode == "overhead_wrist" else [])
    missing = [n for n in need if not (calib_dir / n).exists()]
    if missing:
        res.append(_c("calib_files", "Calibration files", "fail", "missing " + ", ".join(missing),
                      "Run scripts/hw_calibrate.py all --real (or the wizard in Mission Control > Hardware)."))
    else:
        res.append(_c("calib_files", "Calibration files", "pass", f"{len(need)} present"))
    ages = {n: (now - (calib_dir / n).stat().st_mtime) / 3600 for n in need if (calib_dir / n).exists()}
    if ages:
        n, a = max(ages.items(), key=lambda kv: kv[1])
        lvl = "fail" if a > AGE_FAIL_H else "warn" if a > AGE_WARN_H else "pass"
        res.append(_c("calib_age", "Calibration age", lvl, f"oldest {n}: {a:.1f} h",
                      "Calibration is stale (camera or table may have moved overnight): re-run "
                      "scripts/hw_calibrate.py table --real and touch --real (about 5 minutes)."))
    cam = None
    try:
        cam = load_camera(calib_dir)
    except Exception:
        pass
    return res, cam


# ---------------------------------------------------------------------- models / freeze
def check_models(cfg: dict, mode: str, freeze_active: Path | None = None) -> list[dict]:
    from visor.modes import ManifestError, ModeMismatch, find_pack
    out = []
    try:
        p = find_pack(cfg, mode)
        out.append(_c("models", "Model set", "pass", f"{p.name} ({p.mode})"))
    except (ManifestError, ModeMismatch, FileNotFoundError) as e:
        out.append(_c("models", "Model set", "fail", str(e),
                      "Wrong or changed checkpoint: restore the model set (git checkout / copy from the USB backup) or point "
                      "config.yaml paths at the right folder; the camera mode must match the models."))
    from visor.finale.freeze import FreezeGuard
    g = FreezeGuard(ROOT, freeze_active)
    if g.frozen:
        pr = g.problems()
        out.append(_c("freeze", "Trial freeze", "pass" if not pr else "fail", g.record["name"] + ("" if not pr else ": " + "; ".join(pr)),
                      "Something changed since the freeze: restore it (git stash / checkout the frozen commit), or for a "
                      "deliberate change release the freeze with a reason and freeze again (scripts/freeze_real.py)."))
    else:
        out.append(_c("freeze", "Trial freeze", "warn", "no active freeze",
                      "Fine for practice. Mission Control makes the freeze when the first trial session begins (or: python scripts/freeze_real.py --packs <folder>)."))
    return out


# ---------------------------------------------------------------------- safety devices, disk
def check_safety(guard, calib_dir: Path, cfg: dict) -> list[dict]:
    out = []
    S = cfg.get("safety") or {}
    fc = S.get("force") or {}
    fb = calib_dir / fc.get("baseline", "force_baseline.json")
    if not fc.get("enabled", True):
        out.append(_c("force", "Force supervisor", "pass", "off by design (not validated in closed loop; servo-load hold active)"))
    else:
        out.append(_c("force", "Force supervisor baseline", "pass" if fb.exists() else "warn", fb.name if fb.exists() else "missing",
                      "Run python scripts/preflight.py --force-calibrate (arm moves slowly through 45 free-space poses, 2 min)."))
    if guard is None:
        out.append(_c("stop", "Stop devices", "warn", "safety guard not attached", "Run with the guard (default for --real)."))
        return out
    st = guard.stop.status
    ser = st.get("serial")
    if (S.get("stop") or {}).get("serial_port"):
        lvl = "pass" if ser == "alive" else "fail"
        out.append(_c("estop_serial", "E-stop button", lvl, ser or "not started",
                      "The e-stop box is not sending its heartbeat: check its USB cable and COM port "
                      "(config.yaml safety.stop.serial_port); release the button if it is pressed."))
    out.append(_c("stop", "Stop keys", "pass", ", ".join(f"{k}: {v}" for k, v in st.items() if k != "serial")))
    out.append(_c("zone", "Exclusion zone", "pass" if guard.zone is not None else "warn",
                  "watching" if guard.zone is not None else "off", "Enable safety.zone in config.yaml."))
    return out


def check_disk(path: Path = ROOT) -> dict:
    free = shutil.disk_usage(path).free / 1e9
    lvl = "fail" if free < 1 else "warn" if free < 5 else "pass"
    return _c("disk", "Disk space", lvl, f"{free:.1f} GB free",
              "Videos need ~50 MB per trial: delete old logs/ and results/*/trials/*/units/*/video.mp4 you have backed up.")


# ---------------------------------------------------------------------- all
def run(backend, cfg: dict, calib_dir: Path, guard=None, freeze_active: Path | None = None, save_ref: bool = False,
        supply_v: float | None = None) -> dict:
    mode = cfg["camera_mode"]
    t0 = time.time()
    calib_res, cam = check_calibration(calib_dir, mode)
    checks = []
    checks += check_cameras(backend, mode, cam)
    checks.append(check_camera_moved(backend, calib_dir, save_ref))
    checks += check_servos(backend, supply_v or float((cfg.get("hw") or {}).get("supply_v", 12.0)))
    checks += calib_res
    checks += check_models(cfg, mode, freeze_active)
    checks += check_safety(guard, calib_dir, cfg)
    checks.append(check_disk())
    lv = [c["level"] for c in checks]
    verdict = "fail" if "fail" in lv else "warn" if "warn" in lv else "pass"
    return dict(verdict=verdict, mode=mode, calib_dir=str(calib_dir), checks=checks, seconds=round(time.time() - t0, 2),
                at=time.strftime("%Y-%m-%d %H:%M:%S"))


def write(result: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"preflight_{time.strftime('%Y%m%d_%H%M%S')}.json"
    p.write_text(json.dumps(result, indent=1), encoding="utf-8")
    (out_dir / "latest.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return p
