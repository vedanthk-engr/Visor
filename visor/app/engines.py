"""What runs behind Mission Control: the simulation, the Mock rig (rehearsal) or the real arm. One at a time.

``scripts/mission_control.py`` (the launcher) owns the window and starts one *engine* program after the other on the same
port, so the window stays open. The program behind the window asks for a change by leaving with ``SWITCH`` after
writing the request file. Calibration tools need the arm and the cameras for themselves: the launcher runs them in a console
window of their own while no engine is connected."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SWITCH = 40                                   # exit code: read the request file
LOADED = ROOT / "logs" / "engine_loaded"          # the waiting engine (scripts/engine_host.py) is ready
REQUEST, REASON = ROOT / "logs" / "engine_request.json", ROOT / "logs" / "engine_exit.json"
KINDS = dict(sim="Simulation", mock="Rehearsal (Mock rig)", real="Real arm")
MODES = ("overhead_only", "overhead_wrist")
PY = sys.executable

# id, name, what it is for, command, does the arm move?
TOOLS = [
    dict(id="scan", name="Read the servos", moves=False, what="Answers of all six motors, voltage and temperature. Nothing moves.",
         cmd=[PY, "scripts/motor_check.py", "--scan"]),
    dict(id="cameras", name="Check the cameras", moves=False, what="Pictures per second and the picture of both cameras.",
         cmd=[PY, "scripts/hw_cameras.py", "--check"]),
    dict(id="cameras_find", name="Find the cameras again", moves=False, what="After plugging cameras into other USB sockets: which one is overhead, which one is wrist.",
         cmd=[PY, "scripts/hw_cameras.py"]),
    dict(id="colors", name="Cube colours", moves=False, what="Measures the colours of the cubes under this light. One cube of each colour on the table.",
         cmd=[PY, "scripts/hw_calibrate.py", "colors", "--real"]),
    dict(id="aim", name="Aim the overhead camera", moves=False, what="Only when the camera was moved so far that Mission Control does not follow it any more.",
         cmd=[PY, "scripts/aim_camera.py"], then=[PY, "scripts/aim_camera.py", "--solve"]),
    dict(id="touch", name="Touch calibration (robot base)", moves=False, what="When the arm's base was moved. You guide the limp arm by hand onto the dots of the board.",
         cmd=[PY, "scripts/hw_calibrate.py", "touch", "--real"]),
    dict(id="joints", name="Joint calibration (LeRobot)", moves=False, what="Only after a motor was changed. Type c and Enter to calibrate again. Do the touch calibration afterwards.",
         cmd=[str(ROOT / ".venv" / "Scripts" / "lerobot-calibrate.exe"), "--robot.type=so101_follower", "--robot.port={port}", "--robot.id={robot_id}"]),
]


def info() -> dict | None:
    """Set by the launcher for the engine it starts; None when the engine was started by hand."""
    v = os.environ.get("VISOR_ENGINE")
    return json.loads(v) if v else None


def port_there(hw: dict) -> bool:
    """Is the arm's USB board plugged in (visor/hw/devices.py: recognised, or chosen in the window)?"""
    return port_of(hw)[0] is not None


def port_of(hw: dict) -> tuple[str | None, str]:
    """(port, "") or (None, why not)."""
    try:
        from visor.hw.arm_reader import find_port
        return find_port(hw.get("port")), ""
    except Exception as e:
        return None, str(e)


def ask(gw, b: dict) -> dict:
    """Mission Control's request to the launcher: ``engine`` (kind, camera_mode), ``tool`` (id) or ``quit``."""
    if info() is None:
        return dict(ok=False, error="Start VISOR with Start_VISOR.bat: then the window can change between simulation and real arm.")
    c = b.get("cmd")
    if c == "quit":
        req = dict(kind="quit")
    elif c == "tool":
        if b.get("id") not in {t["id"] for t in TOOLS}:
            return dict(ok=False, error="Unknown tool.")
        req = dict(kind="tool", id=b["id"])
    else:
        if b.get("kind") not in KINDS or b.get("camera_mode") not in (None, *MODES):
            return dict(ok=False, error="Unknown engine.")
        req = dict(kind="engine", engine=b["kind"], camera_mode=b.get("camera_mode"))
    if getattr(gw, "station", None) is not None:
        return gw.station.leave(req)
    leave = getattr(gw, "leave", None)
    return leave(req) if leave is not None else dict(ok=False, error="Still starting. Try again in a few seconds.")


def write_request(req: dict) -> None:
    REQUEST.parent.mkdir(exist_ok=True)
    REQUEST.write_text(json.dumps(req), encoding="utf-8")


def why(text: str) -> str:
    """An engine that could not start, in the operator's words."""
    t = text.lower()
    if "no arm found" in t or "hardware page" in t:           # already in the operator's words (visor/hw/devices.py)
        return text.split("Error: ", 1)[-1]
    if "in use" in t:
        return text
    if "motor" in t or "servo" in t or "status packet" in t or "torque" in t:
        return "The arm does not answer. Switch the 12 V on, check the cables between the motors, then connect again."
    if "com" in t and ("port" in t or "open" in t) or "serial" in t:
        return "The arm's USB board was not found or another program uses it. Check the USB cable, close other programs, then connect again."
    if "wrist" in t:
        return f"The wrist camera did not start ({text[:120]}). Check its USB cable and connect again, or choose Overhead only."
    if "camera" in t:
        return f"The overhead camera did not start ({text[:120]}). Check its USB cable, then connect again."
    return text[:240]
