"""Find the USB cameras, show one picture of each and save which one is which (no arm, nothing moves).

    python scripts/hw_cameras.py                       # list cameras, save a test picture of each, ask which is which
    python scripts/hw_cameras.py --overhead 1 --wrist 0   # the same without questions
    python scripts/hw_cameras.py --check               # both saved cameras together: live fps and lost frames for 10 s
    python scripts/hw_cameras.py --mock                # rehearsal with the two simulated cameras

Writes ``calib/cameras.yaml``: index, locked exposure / gain / white balance of every camera. Test pictures go to
``calib/camera_tests/``. Plug the two cameras into ports of different USB controllers: two 720p streams on one hub drop
frames.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visor.cameras import load_specs  # noqa: E402
from visor.hw import dshow  # noqa: E402
from visor.modes import add_mode_arg, apply_mode  # noqa: E402
from visor.paths import load_config  # noqa: E402

KEYS = ("overhead", "wrist")


def probe(n: int, out: Path) -> dict:
    """Open every index once; returns {index: (w, h, picture file)}."""
    found = {}
    api = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    for i in range(n):
        cap = cv2.VideoCapture(i, api)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            ok, img = False, None
            for _ in range(15):                          # let auto exposure settle
                ok, img = cap.read()
            if ok:
                out.mkdir(parents=True, exist_ok=True)
                p = out / f"camera_{i}.jpg"
                cv2.putText(img, f"camera {i}", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 200, 255), 5)
                cv2.imwrite(str(p), img)
                found[i] = (img.shape[1], img.shape[0], p)
        cap.release()
    return found


def rate(cams: dict, seconds: float) -> dict:
    """Frames per second and lost frames while all cameras run together."""
    n0 = {k: c.seq for k, c in cams.items()}
    t0 = time.time()
    time.sleep(seconds)
    dt = time.time() - t0
    return {k: dict(fps=round((c.seq - n0[k]) / dt, 1), lost=max(0, round(c.fps * dt) - (c.seq - n0[k]))) for k, c in cams.items()}


def mock() -> None:
    """The same steps on the simulated rig: proves file format and pictures without hardware."""
    from visor.hw.camera import MockCamera
    from visor.hw.mock_world import Gaps, MockWorld
    from visor.sim.randomize import sample_scene
    out = Path("calib/mock/camera_tests")
    out.mkdir(parents=True, exist_ok=True)
    w = MockWorld(Gaps())
    from visor.robot_spec import SPEC
    w.reset(sample_scene(850000, "standard"), SPEC.park_q)
    for k in KEYS:
        f = MockCamera(w, camera=k).read()
        cv2.imwrite(str(out / f"{k}.jpg"), cv2.cvtColor(f.rgb, cv2.COLOR_RGB2BGR))
        print(f"{k}: {f.rgb.shape[1]}x{f.rgb.shape[0]} -> {out / (k + '.jpg')}")
    Path("calib/mock/cameras.yaml").write_text(yaml.safe_dump({k: dict(index=i, name="simulated") for i, k in enumerate(KEYS)}), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overhead", type=int)
    ap.add_argument("--wrist", type=int)
    ap.add_argument("--max-index", type=int, default=6)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--mock", action="store_true")
    add_mode_arg(ap)
    a = ap.parse_args()
    if a.mock:
        mock()
        return
    cfg = apply_mode(load_config("config.yaml"), a.camera_mode)
    need = KEYS if cfg["camera_mode"] == "overhead_wrist" else KEYS[:1]
    file = Path(cfg["hw"]["cameras"])
    if not a.check:
        found = probe(a.max_index, file.parent / "camera_tests")
        if not found:
            sys.exit("no camera found: check the cables, close other programs that use a camera")
        for i, (w, h, p) in found.items():
            print(f"camera {i}: {w}x{h}, test picture {p.resolve()}")
        data = (yaml.safe_load(file.read_text(encoding="utf-8")) or {}) if file.exists() else {}
        for k in need:
            i = getattr(a, k)
            while i not in found:
                i = int(input(f"Which number shows the {k} view? {sorted(found)}: ") or -1)
            dev = dshow.names()
            data[k] = dict(data.get(k) or {}, index=i, name=load_specs()[k].name, device=dev[i].strip() if i < len(dev) else None)
        if len({data[k]["index"] for k in need}) < len(need):
            sys.exit("the same camera was chosen twice")
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(yaml.safe_dump(data), encoding="utf-8")
        print(f"saved {file}")
        from visor.hw import devices
        devices.save({k: v for k, v in devices.choice().items() if k not in need})      # this answer is newer than a choice made in the window
    from visor.hw.factory import open_usb_camera
    cams = {k: open_usb_camera(cfg, k) for k in need}
    try:
        for c in cams.values():
            c.connect()
        data = yaml.safe_load(file.read_text(encoding="utf-8"))
        for k, c in cams.items():                        # from now on the same exposure in every session
            data[k].update({q: c.locked_settings[q] for q in ("exposure", "gain", "wb_kelvin")})
        file.write_text(yaml.safe_dump(data), encoding="utf-8")
        for k, r in rate(cams, 10.0).items():
            print(f"{k}: {r['fps']} fps, {r['lost']} lost frames" + ("" if r["fps"] > 27 else "  <- too slow: use another USB port, more light or a shorter cable"))
    finally:
        for c in cams.values():
            c.disconnect()


if __name__ == "__main__":
    main()
