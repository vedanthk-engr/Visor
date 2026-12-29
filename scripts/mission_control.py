"""VISOR Mission Control: one window for everything. Simulation, rehearsal on the Mock rig and the real SO-101.

    python scripts/mission_control.py                       # the real arm when it is plugged in, else the simulation
    python scripts/mission_control.py --engine sim          # begin with the simulation (or mock / real)
    --no-viewer   without MuJoCo's own window      --browser   the browser instead of a window      --headless   server only (tests)

This program owns the window and MuJoCo's viewer and runs one engine behind them (visor/app/engines.py). The engine is changed in the
window; calibration tools open in a console window of their own. If the real arm cannot be connected, the simulation runs and the
window says why. Closing the window stops a run, folds the arm down, lets it go limp and ends everything."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from launch_v5 import free_port, get, post  # noqa: E402
from visor.app import engines as E  # noqa: E402
from visor.paths import load_config  # noqa: E402


class Launcher:
    def __init__(self, a):
        self.a, self.hw = a, load_config(a.config).get("hw", {})
        self.mode = dict(sim=a.camera_mode or "overhead_wrist", mock=a.camera_mode or "overhead_wrist", real=a.camera_mode or "overhead_wrist")
        self.child: subprocess.Popen | None = None
        self.procs: list[subprocess.Popen] = []
        self.spare: subprocess.Popen | None = None              # scripts/engine_host.py: loaded and waiting for the next change
        self.end = threading.Event()
        self.url = f"http://127.0.0.1:{a.port}"

    def log(self, s: str) -> None:
        print(f"[mission control] {s}", flush=True)

    def start(self, kind: str, note: str = "") -> subprocess.Popen:
        a, info = self.a, dict(kind=kind, note=note, port=self.hw.get("port"))
        env = dict(os.environ, VISOR_ENGINE=json.dumps(info), PYTHONUNBUFFERED="1")
        base = ["--port", str(a.port), "--camera-mode", self.mode[kind], "--config", a.config]
        what = ["--headless", "--autorun"] if kind == "sim" else ["--backend", kind, "--seed", str(a.seed), "--mock_seed", str(a.mock_seed)]
        cmd = ["-m", "visor.app"] if kind == "sim" else ["scripts/robot_station.py"]
        E.REASON.unlink(missing_ok=True)
        E.REQUEST.unlink(missing_ok=True)
        self.log(f"starting: {E.KINDS[kind]}, {self.mode[kind]}")
        p, self.spare = self.spare, None
        try:
            if p is None or p.poll() is not None:
                raise OSError
            p.stdin.write(json.dumps(dict(kind=kind, argv=[*what, *base], env=dict(VISOR_ENGINE=env["VISOR_ENGINE"]))) + "\n")
            p.stdin.close()
        except OSError:
            p = subprocess.Popen([sys.executable, *cmd, *what, *base], cwd=ROOT, env=env)
        threading.Thread(target=self.warm, args=(p,), daemon=True).start()
        return p

    def warm(self, child: subprocess.Popen) -> None:
        """When the engine works: load the next one, so that a change takes no loading time. Never during a run."""
        def placing() -> bool | None:
            try:
                s = get(self.url + "/api/status")
                return (s.get("station") or dict(phase="placing"))["phase"] == "placing" and s["state"] != "booting"
            except (OSError, ValueError):
                return None
        while not self.end.is_set() and child.poll() is None and not placing():
            self.end.wait(0.5)
        self.end.wait(1.0)
        try:
            import psutil
            if psutil.virtual_memory().available < 4e8:         # a full laptop: rather a slower change than a slower run
                return
        except ImportError:
            pass
        if self.end.is_set() or child.poll() is not None or self.spare is not None:
            return
        E.LOADED.unlink(missing_ok=True)
        self.spare = p = subprocess.Popen([sys.executable, "scripts/engine_host.py"], cwd=ROOT, env=dict(os.environ, PYTHONUNBUFFERED="1"), stdin=subprocess.PIPE,
                                          text=True)
        while not self.end.is_set() and self.spare is p and not E.LOADED.exists():
            if placing() is False:                              # a run begins: it gets the whole computer, load again afterwards
                self.spare = None
                p.kill()
                return self.warm(child)
            self.end.wait(0.3)

    def windows(self) -> None:
        """The window at once (it waits for the engine by itself), MuJoCo's viewer when the engine answers."""
        if not (self.a.headless or self.a.browser):
            threading.Thread(target=self.window, daemon=True).start()
        while not self.end.is_set():
            try:
                get(self.url + "/api/status")
                break
            except OSError:
                time.sleep(0.2)
        if self.end.is_set() or self.a.headless:
            return
        if not self.a.no_viewer:
            self.procs.append(subprocess.Popen([sys.executable, "scripts/arm_viewer.py", "--port", str(self.a.port), "--patience", "900"], cwd=ROOT))
        if self.a.browser:
            webbrowser.open(f"{self.url}/#{self.a.page}")

    def window(self) -> None:
        page = f"{self.url}/#{self.a.page}"
        p, t0 = subprocess.Popen([sys.executable, "-m", "visor.app", "--window", page], cwd=ROOT), time.time()
        self.procs.append(p)
        if p.wait() != 0 and time.time() - t0 < 15:
            self.log("no native window on this computer: opening the browser. Ctrl+C here ends everything")
            webbrowser.open(page)
            return
        self.log("window closed: ending")
        self.finish()

    def finish(self) -> None:
        """Ask the engine to end; a running arm folds down first."""
        self.end.set()
        for _ in range(20):
            c = self.child
            if c is None or c.poll() is not None:
                return
            try:
                if post(self.url + "/api/control", dict(cmd="quit")).get("ok"):
                    return
            except OSError:
                pass                                             # still starting
            time.sleep(1)

    def tool(self, req: dict) -> None:
        t = next(x for x in E.TOOLS if x["id"] == req["id"])
        self.log(f"tool: {t['name']} (in its own window)")
        subprocess.call([sys.executable, "scripts/run_tool.py", t["id"]], cwd=ROOT, creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))

    def run(self) -> int:
        a = self.a
        if free_port(a.port) != a.port:
            self.log(f"Port {a.port} is in use: another Mission Control is open. Use its window, or close it first.")
            return 1
        kind, note = a.engine, ""
        if kind == "auto":
            kind = "real" if E.port_there(self.hw) else "sim"
            note = "" if kind == "real" else f"The arm is not plugged in ({self.hw.get('port')} was not found), so this is the simulation. Plug the USB in, switch 12 V on and press Connect."
        threading.Thread(target=self.windows, daemon=True).start()
        crashes = 0
        while not self.end.is_set():
            self.child, t0 = self.start(kind, note), time.time()
            code = self._wait()
            note = ""
            if self.end.is_set() or code == 0:
                break
            if code == E.SWITCH:
                req = json.loads(E.REQUEST.read_text(encoding="utf-8"))
                if req["kind"] == "tool":
                    self.tool(req)
                else:
                    kind = req["engine"]
                    self.mode[kind] = req.get("camera_mode") or self.mode[kind]
                continue
            try:
                why = json.loads(E.REASON.read_text(encoding="utf-8"))["why"]
            except (OSError, ValueError, KeyError):
                why = f"it ended unexpectedly (code {code})"
            self.log(f"{E.KINDS[kind]} stopped: {why}")
            ran = time.time() - t0 > 60
            if kind != "sim":
                note = f"{E.KINDS[kind]}: {E.why(why)}" + (" If the arm is still stiff, hold it and switch the 12 V off." if ran and kind == "real" else "") + " This is the simulation."
                kind = "sim"
            else:
                crashes = 1 if ran else crashes + 1
                if crashes >= 3 or a.headless:
                    return code or 1
                note = "The simulation was started again after an error."
        return 0

    def _wait(self) -> int:
        while True:
            try:
                return self.child.wait(0.5)
            except subprocess.TimeoutExpired:
                continue
            except KeyboardInterrupt:                            # Ctrl+C reached the engine as well: it lets the arm go limp
                self.end.set()

    def close(self) -> None:
        self.end.set()
        if self.spare is not None and self.spare.poll() is None:
            self.spare.kill()
        if self.child is not None and self.child.poll() is None:
            try:
                self.child.wait(60)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                self.child.kill()
        for p in self.procs:
            if p.poll() is None:
                p.terminate()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", "--backend", dest="engine", choices=["auto", *E.KINDS], default="auto")
    ap.add_argument("--camera-mode", dest="camera_mode", choices=E.MODES, default=None, help="default: overhead_wrist, everywhere")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--mock_seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=940000)
    ap.add_argument("--page", default="operate")
    ap.add_argument("--no-viewer", action="store_true")
    ap.add_argument("--browser", action="store_true")
    ap.add_argument("--headless", action="store_true", help="server only (tests)")
    a = ap.parse_args()
    if os.name == "nt":                                          # the laptop must not fall asleep in the middle of a run
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001 | 0x00000002)
    m = Launcher(a)
    try:
        return m.run()
    except KeyboardInterrupt:
        return 0
    finally:
        m.close()


if __name__ == "__main__":
    c = main()
    sys.stdout.flush()
    os._exit(c)
