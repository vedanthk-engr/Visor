"""Robot station end to end on the Mock rig: Mission Control starts, stops and E-stops the arm (scripts/mission_control.py).

    python -m pytest tests/e2e/test_station.py -q
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

pw = pytest.importorskip("playwright.sync_api")
ROOT = Path(__file__).resolve().parents[2]
TRIALS: list[Path] = []                      # sessions made here, removed at the end


class App:
    def __init__(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.p = subprocess.Popen([sys.executable, "scripts/mission_control.py", "--backend", "mock", "--camera-mode", "overhead_only", "--headless", "--port", str(self.port)], cwd=ROOT)
        self.until(lambda: self.status().get("station", {}).get("ready"), 90)

    def status(self):
        try:
            return json.load(urllib.request.urlopen(self.base + "/api/status", timeout=5))
        except OSError:
            return {}

    def cmd(self, origin=None, **b):
        h = {"content-type": "application/json"} | ({"origin": origin} if origin else {})
        return json.load(urllib.request.urlopen(urllib.request.Request(self.base + "/api/control", json.dumps(b).encode(), h), timeout=5))

    def until(self, f, timeout=30):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if f():
                return
            time.sleep(0.02)
        raise AssertionError("timed out; status: " + json.dumps({k: v for k, v in self.status().items() if k in ("state", "message", "station")}))


@pytest.fixture(scope="module")
def app():
    keep = ROOT / "calib" / "mock" / "unlock.json"
    old, before = keep.read_bytes() if keep.exists() else None, set((ROOT / "results" / "v5" / "real").glob("*_mock_*.json"))
    keep.unlink(missing_ok=True)
    current = ROOT / "results" / "v5" / "trials" / "current.json"
    cur = current.read_bytes() if current.exists() else None
    a = App()
    yield a
    subprocess.run(["taskkill", "/PID", str(a.p.pid), "/T", "/F"], capture_output=True) if os.name == "nt" else a.p.terminate()
    a.p.wait(10)
    keep.write_bytes(old) if old is not None else keep.unlink(missing_ok=True)
    for f in set((ROOT / "results" / "v5" / "real").glob("*_mock_*.json")) - before:
        f.unlink()
    for d in TRIALS:
        shutil.rmtree(d, ignore_errors=True)
    if cur is not None:
        current.write_bytes(cur)


def test_work_the_arm_from_the_window(app):
    state, phase = lambda: app.status()["state"], lambda: app.status()["station"]["phase"]
    # the gates are on the server
    assert "Confirm" in app.cmd(cmd="start", speed="slow")["error"]
    assert "Unknown" in app.cmd(cmd="start", speed="warp", confirm="MOVE")["error"]          # the speed lock: test_station_real.py
    assert not app.cmd(cmd="stop")["ok"]
    with pytest.raises(urllib.error.HTTPError):
        app.cmd(origin="https://example.com", cmd="start", speed="slow", confirm="MOVE")
    assert phase() == "placing"
    with pw.sync_playwright() as p:
        b = p.chromium.launch(headless=True, args=["--use-angle=d3d11" if os.name == "nt" else "--use-gl=egl", "--ignore-gpu-blocklist"])
        g, errors = b.new_page(viewport=dict(width=1600, height=900)), []
        g.on("pageerror", lambda e: errors.append(str(e)))
        g.add_init_script("localStorage.setItem('visor-ui-4', JSON.stringify({state: {welcome: false}, version: 0}))")
        g.goto(app.base + "/#operate")
        shot = lambda n: g.screenshot(path=f"{os.environ['VISOR_SHOTS']}/station_{n}.png") if os.environ.get("VISOR_SHOTS") else None

        def press_start():
            g.get_by_test_id("start").click()
            g.get_by_test_id("arm-dialog").wait_for()
            shot("dialog")
            assert phase() == "placing"                                   # one click never moves the arm
            g.get_by_test_id("arm-go").click()
        g.wait_for_selector("[data-testid=station][data-ready=true]")
        time.sleep(1.0)
        shot("placing")
        # Stop during the hands-off time: nothing moves
        press_start()
        app.until(lambda: phase() == "countdown", 5)
        g.get_by_test_id("stop").click()
        app.until(lambda: phase() == "placing", 5)
        assert app.status()["message"] == "Not started"
        # E-STOP in the run
        press_start()
        app.until(lambda: state() == "running", 30)
        g.wait_for_function("window.__visor.live.decisions.length >= 2", timeout=30000)
        shot("running")
        g.keyboard.press("Shift+Space")
        app.until(lambda: phase() == "placing", 40)
        assert state() == "estop" and app.status()["station"]["clean"] == 0
        # after an E-STOP the next start works again; a complete run counts as clean
        press_start()
        app.until(lambda: phase() == "running", 20)
        app.until(lambda: phase() == "placing", 150)
        s = app.status()
        assert s["state"] == "done" and s["success"], s["message"]
        assert s["station"]["clean"] == 1
        time.sleep(0.5)
        shot("done")
        # Stop in the run
        press_start()
        app.until(lambda: state() == "running", 30)
        g.wait_for_function("window.__visor.live.decisions.length >= 1", timeout=30000)
        g.get_by_test_id("stop").click()
        app.until(lambda: phase() == "placing", 40)
        assert state() == "stopped" and app.status()["station"]["clean"] == 0
        # a short trial session from the Judge page: place, start, confirm the score, pause
        g.goto(app.base + "/#judge")
        g.get_by_test_id("judge-open-new").click()
        for i in g.locator(".jnum input").all():
            i.fill("1")
        g.get_by_test_id("judge-new-go").click()
        g.get_by_test_id("judge-start").wait_for(timeout=40000)
        trial = app.status()["station"]["trial"]
        TRIALS.append(ROOT / "results" / "v5" / "trials" / trial["session"])
        assert trial["total"] == 4 and app.status()["freeze"]                     # 1 standard, 1 changed, 1 pair
        g.get_by_test_id("judge-start").click()
        g.get_by_test_id("arm-go").click()
        app.until(lambda: phase() == "running", 20)
        g.get_by_test_id("judge-confirm").click(timeout=120000)
        app.until(lambda: phase() == "placing" and app.status()["station"]["trial"]["done"] == 1, 30)
        shot("trial")
        g.get_by_test_id("judge-leave").click()
        app.until(lambda: phase() == "placing" and app.status()["station"]["trial"] is None, 30)
        d = json.loads((TRIALS[0] / "session.json").read_text(encoding="utf-8"))
        assert [u["state"] for u in d["units"]] == ["done", "pending", "pending", "pending"]
        # the same window changes to the simulation, which plays by itself
        g.get_by_test_id("engine-sim").click()
        app.until(lambda: app.status().get("engine", {}).get("kind") == "sim" and state() == "running", 60)
        g.wait_for_selector("[data-testid=engine][data-kind=sim]")
        assert not errors
        b.close()
