"""An engine that has loaded everything and waits: scripts/mission_control.py keeps one ready, so that a change between
simulation, rehearsal and real arm does not load the program again. It opens no camera, no arm and no port before it is told to.

One line of JSON on stdin starts it: {"kind": "sim" | "mock" | "real", "argv": [...], "env": {...}}. End of stdin: it ends."""
from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
    signal.signal(signal.SIGINT, signal.SIG_IGN)                  # Ctrl+C is for the engine that works, not for this one
    t0 = time.time()
    import robot_station as RS
    RS.preload()
    from visor.app import __main__ as sim
    from visor.app import engines
    engines.LOADED.write_text(str(os.getpid()))
    print(f"[mission control] the next engine is loaded and waits ({time.time() - t0:.0f} s)")
    sys.stdout.flush()
    line = sys.stdin.readline()                                   # only now: Windows blocks the loading of libraries while a thread waits here
    if not line.strip():
        os._exit(0)                                               # Mission Control is closed
    order = json.loads(line)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    os.environ.update(order["env"])
    sys.argv = [("visor.app" if order["kind"] == "sim" else "robot_station.py"), *order["argv"]]
    sim.main() if order["kind"] == "sim" else RS.entry()


if __name__ == "__main__":                                        # the simulation's worker processes import this file: keep it light
    main()
