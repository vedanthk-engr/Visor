"""Which USB port is the arm, which camera is overhead and which is wrist: recognised by themselves, or chosen by the operator.

Automatic (the default):
    arm       the servo board's USB chip (CH34x, VID 1A86); the port number in config.yaml is only the tie-breaker
    cameras   the Windows names saved in calib/cameras.yaml, so another USB socket or another number does not matter

Mission Control > Hardware can overrule each of them. The choice is kept in ``calib/devices.yaml``. A chosen device that
is not plugged in is an error that says so: the program never takes another camera or port silently.

    python -m visor.hw.devices                       # what is connected, and what would be used
    python -m visor.hw.devices --shot 1 out.jpg      # one test picture of camera 1 (used by the window)"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BOARD_VID = 0x1A86                    # CH340 / CH343: the usual servo boards of the SO-101
ROLES = ("overhead", "wrist")
AUTO = "auto"


class DeviceError(RuntimeError):
    """The chosen or recognised device is not there; the text tells the operator what to do."""


def choice_file() -> Path:
    return Path(os.environ.get("VISOR_DEVICES") or ROOT / "calib" / "devices.yaml")


def choice() -> dict:
    """{} = everything automatic; otherwise port (str) and overhead / wrist ({name, nth, index})."""
    import yaml
    try:
        d = yaml.safe_load(choice_file().read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {}
    return {k: v for k, v in d.items() if v and v != AUTO} if isinstance(d, dict) else {}


def save(c: dict) -> None:
    import yaml
    p = choice_file()
    c = {k: v for k, v in c.items() if v and v != AUTO}
    if not c:
        p.unlink(missing_ok=True)
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(".tmp")
    t.write_text("# chosen in Mission Control > Hardware; delete this file to go back to automatic\n" + yaml.safe_dump(c), encoding="utf-8")
    os.replace(t, p)


# ---------------------------------------------------------------------- arm
def ports() -> list[dict]:
    """USB serial ports (Bluetooth ports are left out): [{device, name, board}]."""
    try:
        from serial.tools import list_ports
        return [dict(device=p.device, name=(p.description or p.device).replace(f" ({p.device})", ""), board=p.vid == BOARD_VID)
                for p in list_ports.comports() if p.vid is not None]
    except Exception:
        return []


# ---------------------------------------------------------------------- cameras
def cameras() -> list[dict]:
    """[{index, name, nth}]: ``nth`` tells cameras of the same name apart."""
    from visor.hw import dshow
    out, seen = [], {}
    for i, n in enumerate(dshow.names()):
        n = n.strip()
        k = seen[n.lower()] = seen.get(n.lower(), -1) + 1
        out.append(dict(index=i, name=n or f"Camera {i}", nth=k))
    return out


def camera_file(hw: dict) -> dict:
    import yaml
    try:
        p = Path(hw.get("cameras", "calib/cameras.yaml"))
        return yaml.safe_load((p if p.is_absolute() else ROOT / p).read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return {}


def camera_index(role: str, saved: dict, have: list[dict] | None = None, chosen: dict | None = None) -> int:
    """OpenCV number of the ``role`` camera now. ``saved``: its entry in calib/cameras.yaml."""
    c = choice().get(role) if chosen is None else chosen
    have = cameras() if have is None else have
    if not have:                                     # names cannot be found out (no camera, or not Windows)
        if c or saved.get("index") is not None:
            return int((c or saved)["index"])
        raise DeviceError(f"The {role} camera is not known yet. Choose it in Mission Control > Hardware.")
    found = ", ".join(x["name"] for x in have)
    same = lambda n: [x for x in have if x["name"].lower() == str(n).strip().lower()]
    if c:
        hit = same(c["name"])
        if not hit:
            raise DeviceError(f"The {role} camera chosen in Mission Control ('{c['name']}') is not plugged in (found: {found}). "
                              "Plug it in, or change the choice on the Hardware page.")
        return next((x["index"] for x in hit if x["nth"] == c.get("nth", 0)), hit[0]["index"])
    if not saved.get("device"):
        if saved.get("index") is None:
            raise DeviceError(f"The {role} camera is not known yet. Choose it in Mission Control > Hardware.")
        return int(saved["index"])
    hit = same(saved["device"])
    if not hit:
        raise DeviceError(f"The {role} camera '{saved['device']}' is not plugged in (found: {found}). "
                          "Plug it in, or choose another camera on the Hardware page.")
    idx = [x["index"] for x in hit]
    return saved["index"] if saved.get("index") in idx else idx[0]


def camera_settings(role: str, data: dict, name: str | None) -> dict:
    """Exposure, gain and white balance belong to the camera, not to its place: when the two were mixed up, take the other entry."""
    own = data.get(role) or {}
    if name:
        for e in (own, *(v for k, v in data.items() if k != role and isinstance(v, dict))):
            if str(e.get("device", "")).strip().lower() == name.strip().lower():
                return e
    return own


# ---------------------------------------------------------------------- for the window
def overview(hw: dict) -> dict:
    """Everything the picker shows. Reads names only: no camera and no port is opened."""
    from visor.hw import arm_reader
    pick, have, com, data = choice(), cameras(), ports(), camera_file(hw)
    try:
        port, perr = arm_reader.find_port(hw.get("port")), ""
    except Exception as e:
        port, perr = None, str(e)
    roles = {}
    for r in ROLES:
        saved = data.get(r) or {}
        try:
            i, err = camera_index(r, saved, have, pick.get(r) or {}), ""
        except DeviceError as e:
            i, err = None, str(e)
        if i is not None and not any(x["index"] == i for x in have):
            i, err = None, "No camera is plugged in."
        roles[r] = dict(index=i, error=err, chosen=pick.get(r), calibrated=saved.get("device"))
    both = roles["overhead"]["index"], roles["wrist"]["index"]
    return dict(ports=com, cameras=have, port=dict(device=port, error=perr, chosen=pick.get("port")), **roles,
                same=both[0] is not None and both[0] == both[1])


def choose(hw: dict, b: dict) -> dict:
    """Save the operator's choice: ``port`` ("auto" or a device), ``overhead`` / ``wrist`` ("auto" or a camera number)."""
    c, have = choice(), cameras()
    if "port" in b:
        p = str(b["port"] or AUTO)
        if p != AUTO and p != c.get("port") and p not in [x["device"] for x in ports()]:
            raise DeviceError(f"{p} is not plugged in any more.")
        c["port"] = p
    for r in ROLES:
        if r in b:
            if b[r] in (None, "", AUTO):
                c[r] = AUTO
                continue
            if b[r] == "keep":                       # chosen earlier and not plugged in now
                continue
            x = next((x for x in have if x["index"] == int(b[r])), None)
            if x is None:
                raise DeviceError("This camera is not plugged in any more.")
            c[r] = dict(name=x["name"], nth=x["nth"], index=x["index"])
    data, idx = camera_file(hw), []
    for r in ROLES:
        try:
            idx.append(camera_index(r, data.get(r) or {}, have, c[r] if isinstance(c.get(r), dict) else {}))
        except DeviceError:
            pass
    if have and len(idx) == 2 and idx[0] == idx[1]:
        raise DeviceError("Overhead and wrist cannot be the same camera.")
    save(c)
    return overview(hw)


def shot(index: int, out: str) -> int:
    """One picture, opened and closed again (a process of its own: a hanging driver cannot hang the window)."""
    import cv2
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    try:
        img = None
        for _ in range(12):                          # let the automatic exposure settle
            ok, f = cap.read()
            img = f if ok else img
        if img is None:
            return 1
        h, w = img.shape[:2]
        cv2.imwrite(out, cv2.resize(img, (640, round(640 * h / w))), [cv2.IMWRITE_JPEG_QUALITY, 80])
        return 0
    finally:
        cap.release()


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[1] == "--shot":
        return shot(int(sys.argv[2]), sys.argv[3])
    from visor.paths import load_config
    o = overview(load_config(ROOT / "config.yaml").get("hw", {}))
    for p in o["ports"]:
        print(f"port    {p['device']}: {p['name']}{' (servo board)' if p['board'] else ''}")
    for c in o["cameras"]:
        print(f"camera  {c['index']}: {c['name']}")
    print(f"arm      -> {o['port']['device'] or o['port']['error']}")
    for r in ROLES:
        print(f"{r:8} -> {o[r]['index'] if o[r]['index'] is not None else o[r]['error']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
