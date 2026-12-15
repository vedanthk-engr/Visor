"""End-to-end test of Mission Control: the real runtime (simulation), the real browser UI, no hardware.

    python -m pytest tests/e2e -q            # ~2 minutes; needs `playwright install chromium`
"""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

pw = pytest.importorskip("playwright.sync_api")
ROOT = Path(__file__).resolve().parents[2]
WORKSPACES = ["operate", "twin", "planner", "model", "telemetry", "perception", "safety", "hardware", "replay", "results",
              "present", "styleguide"]


def _get(url):
    return json.load(urllib.request.urlopen(url, timeout=5))


class App:
    def __init__(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.p = subprocess.Popen([sys.executable, "-m", "visor.app", "--headless", "--port", str(self.port)], cwd=ROOT,
                                  creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)
        self.until(lambda: self.status()["state"] != "booting", 90)

    def status(self):
        try:
            return _get(self.base + "/api/status")
        except OSError:
            return dict(state="booting")

    def cmd(self, **b):
        r = urllib.request.Request(self.base + "/api/control", json.dumps(b).encode(), {"content-type": "application/json"})
        return json.load(urllib.request.urlopen(r, timeout=5))

    def until(self, f, timeout=30):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if f():
                return time.time() - t0
            time.sleep(0.02)
        raise AssertionError("timed out; status: " + json.dumps(self.status()))


@pytest.fixture(scope="module")
def app():
    a = App()
    yield a
    a.p.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
    try:
        a.p.wait(15)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(a.p.pid), "/T", "/F"], capture_output=True)
        else:
            a.p.kill()


@pytest.fixture(scope="module")
def page(app):
    with pw.sync_playwright() as p:
        b = p.chromium.launch(headless=True, args=["--use-angle=d3d11" if os.name == "nt" else "--use-gl=egl",
                                                   "--ignore-gpu-blocklist"])
        c = b.new_context(viewport=dict(width=1600, height=900), accept_downloads=True)
        g = c.new_page()
        g.errors = []
        g.on("pageerror", lambda e: g.errors.append(str(e)))
        g.goto(app.base)
        g.wait_for_function("window.__twin && window.__twin.ready", timeout=30000)
        yield g
        b.close()


def test_refuses_real_arm_and_test_seeds(app):
    assert not app.cmd(cmd="start", source="real")["ok"]
    if not (ROOT / "results" / "v3" / "summary.json").exists():
        assert not app.cmd(cmd="start", source="sim", seed=980001)["ok"]


def test_start_a_run_from_the_ui(app, page):
    page.get_by_placeholder("Random seed").fill("990012")
    page.get_by_test_id("start").click()
    app.until(lambda: app.status()["state"] == "running", 20)
    page.wait_for_function("window.__visor.live.decisions.length > 3", timeout=40000)
    assert app.status()["seed"] == 990012


def test_every_workspace_renders(page):
    for w in WORKSPACES:
        page.evaluate("(w) => { location.hash = '/' + w }", w)
        page.wait_for_function("document.querySelector('main').innerText.length > 20", timeout=15000)
        page.wait_for_timeout(500)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), w
    assert page.errors == []


def test_pause_stops_the_arm_and_resume_continues(app, page):
    page.evaluate("location.hash = '/operate'")
    app.cmd(cmd="pause")
    app.until(lambda: app.status()["state"] == "paused", 3)
    time.sleep(0.4)
    q = "Array.from(window.__visor.live.field(window.__visor.live.sample().b, 'q'))"
    a = page.evaluate(q)
    time.sleep(0.6)
    b = page.evaluate(q)
    assert max(abs(x - y) for x, y in zip(a, b)) < 0.01
    app.cmd(cmd="resume")
    app.until(lambda: app.status()["state"] == "running", 3)


def test_palette_opens_and_navigates(page):
    page.keyboard.press("Control+k")
    page.get_by_placeholder("Search").or_(page.locator(".palette input")).first.fill("Telemetry")
    page.keyboard.press("Enter")
    page.wait_for_function("location.hash.includes('telemetry')", timeout=3000)


def test_planner_crash_does_not_stop_the_world(app):
    app.cmd(cmd="_crash_planner")
    app.until(lambda: app.status()["perf"]["restarts"].get("planner", 0) >= 1, 10)
    s = app.status()
    assert s["perf"]["procs"]["world"] and s["perf"]["rtf"] > 0.9
    app.until(lambda: app.cmd(cmd="start", source="sim", condition="standard", seed=990001)["ok"], 60)
    app.until(lambda: app.status()["state"] == "running", 20)


def test_estop_from_the_keyboard_holds_the_arm(app, page):
    page.evaluate("location.hash = '/operate'")
    page.wait_for_function("window.__visor.live.decisions.length > 2", timeout=40000)
    page.locator("main").click(position=dict(x=5, y=5))
    page.keyboard.press("Shift+Space")
    assert app.until(lambda: app.status()["state"] == "estop", 3) < 0.5
    assert not app.cmd(cmd="resume")["ok"]


def test_replay_scrub_and_export_clip(app, page, tmp_path):
    runs = [r for r in _get(app.base + "/api/runs") if not r["live"] and r["bytes"] > 500_000]
    assert runs, "the first run was not recorded"
    page.evaluate("location.hash = '/replay'")
    page.locator("tr", has_text=str(runs[0]["seed"])).first.click()
    track = page.locator(".track").first
    track.wait_for(timeout=20000)
    box = track.bounding_box()
    page.mouse.click(box["x"] + box["width"] * 0.5, box["y"] + box["height"] / 2)
    page.wait_for_timeout(400)
    with page.expect_download(timeout=60000) as d:
        page.get_by_test_id("clip").click()
    f = tmp_path / d.value.suggested_filename
    d.value.save_as(f)
    assert f.stat().st_size > 20_000
    assert page.errors == []
