"""Pre-flight self-check of the rig (CLI twin of the in-app pre-flight): cameras, exposure, servos, calibration age and
camera position, model set + trial freeze, safety devices, disk. Every problem comes with the exact fix.

    python scripts/preflight.py                         # Mock rig (default), current camera mode
    python scripts/preflight.py --real                  # real rig: reads only (torque stays OFF, nothing moves)
    python scripts/preflight.py --real --save-ref       # after calibrating: store the camera-position reference
    python scripts/preflight.py --force-calibrate       # force-supervisor baseline (Mock); add --real to MOVE the arm
                                                        # slowly through free-space poses (typed confirmation)
    python scripts/preflight.py --inject hot_servo      # Mock: prove a fault is caught (camera_unplugged,
                                                        # stale_calibration, wrong_checkpoint, hot_servo, wrist_unplugged)
Exit code 0 = all green, 1 = warnings only, 2 = at least one red check. Writes results/v5/preflight/latest.json.
"""
from __future__ import annotations

import argparse

import numpy as np
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from visor.modes import add_mode_arg, apply_mode  # noqa: E402
from visor.paths import load_config  # noqa: E402

FAULTS = ("camera_unplugged", "wrist_unplugged", "stale_calibration", "wrong_checkpoint", "hot_servo")
ICON = {"pass": "OK  ", "warn": "WARN", "fail": "FAIL"}


def inject(kind: str, be, cfg: dict, calib: Path) -> tuple[dict, Path]:
    """Apply a fault to the Mock rig / a scratch copy of its files. Returns (cfg, calib dir) to check."""
    if kind == "camera_unplugged":
        from visor.hw.camera import StreamFault
        be.camera.fault = StreamFault("drop", -1.0)
    elif kind == "wrist_unplugged":
        from visor.hw.camera import StreamFault
        if be.wrist is not None:
            be.wrist.fault = StreamFault("drop", -1.0)
    elif kind == "hot_servo":
        be.robot.fault_injection = {"temperature": 66.0, "joint": 2}
    elif kind == "stale_calibration":
        tmp = Path(tempfile.mkdtemp(prefix="visor_pf_")) / "calib"
        shutil.copytree(calib, tmp)
        old = time.time() - 3 * 24 * 3600
        for p in tmp.iterdir():
            os.utime(p, (old, old))
        calib = tmp
    elif kind == "wrong_checkpoint":
        # the configured model folder now holds the other camera mode's models (a copy error at the venue)
        tmp = Path(tempfile.mkdtemp(prefix="visor_pf_")) / "ckpt"
        from visor.modes import find_pack
        mode = cfg["camera_mode"]
        other = "overhead_only" if mode == "overhead_wrist" else "overhead_wrist"
        shutil.copytree(find_pack(apply_mode(dict(cfg), other), other).root, tmp / mode)
        cfg = dict(cfg, paths=dict(cfg.get("paths", {}), checkpoints=str(tmp), frozen=str(tmp / "_none")))
    else:
        raise ValueError(kind)
    return cfg, calib


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--mock_seed", type=int, default=0)
    ap.add_argument("--inject", choices=FAULTS, default=None)
    ap.add_argument("--save-ref", action="store_true")
    ap.add_argument("--force-calibrate", action="store_true")
    ap.add_argument("--json", action="store_true", help="print the result as JSON")
    ap.add_argument("--config", default="config.yaml")
    add_mode_arg(ap)
    a = ap.parse_args()
    cfg = apply_mode(load_config(a.config), a.camera_mode)
    if a.inject and a.real:
        sys.exit("--inject is for the Mock rig only")
    from run_real import _build_backend, confirm
    ns = argparse.Namespace(backend="real" if a.real else "mock", mock_seed=a.mock_seed, slow=True, wrist_fault=None)
    be, calib = _build_backend(ns, cfg)
    if a.real:
        be.robot.connect()                         # torque stays off: preflight only reads
    guard = None
    try:
        from visor.safety.guard import from_config
        guard = from_config(be, cfg, calib, "demo", start_devices=a.real)
    except Exception as e:
        print(f"[preflight] safety guard not attached: {e!r}")

    if a.force_calibrate:
        from visor.safety import force
        if a.real:
            confirm("MOVE", "Force-supervisor baseline: the arm WILL MOVE slowly through ~45 free-space poses (2 min).\n"
                            "Workspace must be EMPTY (no cubes, bins or hands), stop button in reach.")
        be.safety.connect()
        from visor.safety.profiles import apply as apply_profile
        apply_profile(be.safety, "demo")
        t0 = time.time()
        fb = force.calibrate(be)
        S = cfg.get("safety") or {}
        out = calib / (S.get("force") or {}).get("baseline", "force_baseline.json")
        fb.save(out)
        be.safety.stop(True, "force calibration done")
        print(f"[preflight] force baseline: {out} (per-joint threshold {np.round(fb.threshold, 3).tolist()}, "
              f"{time.time() - t0:.0f} s)")
        return

    if not a.real:                                 # Mock: the operator has laid out a practice scene, arm parked
        from visor.control.primitives import PARK_Q
        from visor.sim.randomize import sample_scene
        be.reset_episode(sample_scene(1300000, "standard"), PARK_Q)
    if a.inject:
        cfg, calib = inject(a.inject, be, cfg, calib)
        print(f"[preflight] injected fault: {a.inject}")
    from visor.hw import preflight as PF
    res = PF.run(be, cfg, calib, guard=guard, save_ref=a.save_ref)
    res["backend"] = "real" if a.real else "mock"
    res["injected"] = a.inject
    if not a.inject:
        PF.write(res, ROOT / "results" / "v5" / "preflight")
    if guard is not None:
        guard.close()
    if a.json:
        print(json.dumps(res, indent=1))
    else:
        print(f"\nVISOR pre-flight ({res['backend']}, {res['mode']}, {res['seconds']} s): {res['verdict'].upper()}")
        for c in res["checks"]:
            print(f"  {ICON[c['level']]}  {c['name']:26s} {c['value']}")
            if c["fix"]:
                print(f"        fix: {c['fix']}")
    sys.exit({"pass": 0, "warn": 1, "fail": 2}[res["verdict"]])


if __name__ == "__main__":
    main()
