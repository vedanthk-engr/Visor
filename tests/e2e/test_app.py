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
import urllib.error
import urllib.request
from pathlib import Path

import pytest

pw = pytest.importorskip("playwright.sync_api")
ROOT = Path(__file__).resolve().parents[2]
WORKSPACES = ["operate", "twin", "planner", "model", "telemetry", "perception", "safety", "hardware", "replay", "results",
              "present", "settings", "styleguide", "judge", "theatre", "preflight", "whatif", "realdata"]
WRIST, OVER = "overhead_wrist", "overhead_only"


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
    if not (ROOT / "results" / "v4" / "summary.json").exists():
        assert not app.cmd(cmd="start", source="sim", seed=995201)["ok"]


def mode(page):
    return page.get_by_test_id("camera-mode").get_attribute("data-mode")


def idle(app):
    if app.status()["state"] in ("running", "paused", "starting"):
        app.cmd(cmd="stop")
    app.until(lambda: app.status()["state"] not in ("running", "paused", "starting", "booting"), 60)


def test_welcome_sheet_opens_once_and_from_help(page):
    w = page.get_by_test_id("welcome")
    w.wait_for(timeout=10000)
    assert "Overhead only" in w.inner_text()
    page.keyboard.press("Escape")
    w.wait_for(state="hidden")
    page.keyboard.press("?")
    page.get_by_role("button", name="What is VISOR?").click()
    w.wait_for()
    page.keyboard.press("Escape")
    page.reload()
    page.wait_for_function("window.__twin && window.__twin.ready", timeout=30000)
    assert w.count() == 0


def test_camera_mode_switches_by_mouse_and_key(app, page):
    assert mode(page) == app.status()["camera_mode"] == WRIST
    packs = app.status()["packs"]
    page.get_by_test_id(f"mode-{OVER}").click()
    app.until(lambda: app.status()["camera_mode"] == OVER, 60)
    page.wait_for_function("document.querySelector('[data-testid=camera-mode]').dataset.mode === 'overhead_only'")
    assert packs[OVER]["name"] in page.get_by_test_id("camera-mode").inner_text()
    page.get_by_test_id("wrist-off").first.wait_for(timeout=10000)      # an explanation, not an empty box
    page.locator("main").click(position=dict(x=5, y=5))
    page.keyboard.press("m")
    app.until(lambda: app.status()["camera_mode"] == WRIST, 60)
    page.wait_for_function("document.querySelector('[data-testid=camera-mode]').dataset.mode === 'overhead_wrist'")
    app.until(lambda: app.status()["state"] != "booting", 60)


def test_start_a_run_from_the_ui(app, page):
    page.get_by_label("Scene seed", exact=True).first.fill("990012")
    page.get_by_test_id("start").click()
    app.until(lambda: app.status()["state"] == "running", 20)
    page.wait_for_function("window.__visor.live.decisions.length > 3", timeout=40000)
    assert app.status()["seed"] == 990012


def test_camera_mode_is_locked_during_a_run(app, page):
    b = page.get_by_test_id(f"mode-{OVER}")
    assert b.is_disabled()
    page.locator("main").click(position=dict(x=5, y=5))
    page.keyboard.press("m")
    assert "between episodes" in page.locator("[data-sonner-toast]").first.inner_text(timeout=5000)
    assert not app.cmd(cmd="camera_mode", value=OVER)["ok"]             # and the server refuses it as well
    assert app.status()["camera_mode"] == WRIST
    page.get_by_test_id("wrist-panel").first.wait_for(timeout=10000)


def test_every_workspace_renders(page):
    for w in WORKSPACES:
        page.evaluate("(w) => { location.hash = '/' + w }", w)
        page.wait_for_function("document.querySelector('main').innerText.length > 20", timeout=15000)
        page.wait_for_timeout(500)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), w
    assert page.errors == []


def test_pause_stops_the_arm_and_resume_continues(app, page):
    page.evaluate("location.hash = '/operate'")
    idle(app)
    assert app.cmd(cmd="start", source="sim", condition="standard", seed=990013)["ok"]
    app.until(lambda: app.status()["state"] == "running", 30)
    page.wait_for_function("window.__visor.live.decisions.length > 2", timeout=40000)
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


def test_wrist_camera_drop_falls_back_and_tells(app, page):
    idle(app)
    page.evaluate("location.hash = '/operate'")
    assert app.cmd(cmd="start", source="sim", condition="standard", seed=990003)["ok"]
    app.until(lambda: app.status()["state"] == "running", 30)
    page.wait_for_function("window.__visor.live.decisions.length > 2", timeout=40000)
    assert app.cmd(cmd="wrist_fault", kind="drop")["ok"]
    b = page.get_by_test_id("fallback")
    b.wait_for(timeout=15000)
    assert "overhead camera" in b.inner_text()
    n = page.evaluate("window.__visor.live.decisions.length")
    page.wait_for_function(f"window.__visor.live.decisions.length > {n + 2}", timeout=30000)      # it keeps working
    assert app.status()["state"] == "running" and app.status()["camera_mode"] == OVER
    page.get_by_test_id("bell").click()
    assert "Cameras" in page.get_by_test_id("inbox").inner_text()
    page.keyboard.press("Escape")
    idle(app)
    app.cmd(cmd="camera_mode", value=WRIST)
    app.until(lambda: app.status()["camera_mode"] == WRIST and app.status()["state"] != "booting", 60)


def test_every_workspace_in_overhead_only(app, page):
    idle(app)
    assert app.cmd(cmd="camera_mode", value=OVER)["ok"]
    app.until(lambda: app.status()["camera_mode"] == OVER and app.status()["state"] != "booting", 60)
    assert app.cmd(cmd="start", source="sim", condition="standard", seed=990004)["ok"]
    app.until(lambda: app.status()["state"] == "running", 30)
    page.wait_for_function("window.__visor.live.decisions.length > 2", timeout=40000)
    test_every_workspace_renders(page)
    idle(app)
    app.cmd(cmd="camera_mode", value=WRIST)
    app.until(lambda: app.status()["camera_mode"] == WRIST and app.status()["state"] != "booting", 60)


def test_hardware_page_refuses_two_cameras_without_the_wrist_stream(app, page):
    idle(app)
    page.evaluate("location.hash = '/hardware'")
    page.get_by_role("button", name="Unplug the simulated wrist camera").click()
    page.get_by_text("no pictures").first.wait_for(timeout=5000)
    r = app.cmd(cmd="start", source="mock", condition="standard", seed=990006)
    assert not r["ok"] and "Overhead only" in r["error"]
    page.get_by_role("button", name="Use Overhead only").click()
    app.until(lambda: app.status()["camera_mode"] == OVER and app.status()["state"] != "booting", 60)
    page.get_by_role("button", name="Plug the simulated wrist camera in").click()
    app.until(lambda: not app.status()["wrist_unplugged"], 5)
    app.cmd(cmd="camera_mode", value=WRIST)
    app.until(lambda: app.status()["camera_mode"] == WRIST and app.status()["state"] != "booting", 60)


def test_mode_comparison_page(page):
    page.evaluate("location.hash = '/results'")
    page.get_by_text("The finale protocol, rehearsed once in simulation").first.wait_for(timeout=15000)      # v5 opens first
    page.get_by_role("radio", name="v4: camera modes").click()
    page.get_by_text("Two cameras or one").first.wait_for(timeout=15000)
    page.get_by_text("Reading the wrist picture").first.wait_for(timeout=5000)
    assert page.errors == []


def test_settings_change_units_and_survive_a_reload(page):
    page.evaluate("location.hash = '/settings'")
    page.get_by_role("radio", name="Radians").click()
    page.get_by_text("Git commit").wait_for(timeout=10000)
    page.reload()
    page.wait_for_function("window.__visor && window.__visor.live", timeout=30000)
    assert page.get_by_role("radio", name="Radians").get_attribute("aria-checked") == "true"
    page.get_by_role("button", name="Restore defaults").click()
    assert page.get_by_role("radio", name="Degrees").get_attribute("aria-checked") == "true"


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


# ── v5 workspaces ─────────────────────────────────────────────────────────────

def _go(page, ws):
    page.evaluate("(w) => { location.hash = '/' + w }", ws)
    page.wait_for_timeout(300)
    if page.locator(".scrim").count():                  # the first-run welcome sheet, when the test runs alone
        page.keyboard.press("Escape")
        page.wait_for_timeout(300)


def test_whatif_forks_a_decision(page):
    """What-If: run a fresh exploration from the UI (sim, practice seed) and get the chosen action plus rivals."""
    _go(page, "whatif")
    page.get_by_test_id("wi-seed").fill("1300007")
    page.get_by_test_id("wi-step").fill("3")
    page.get_by_test_id("wi-run").click()
    page.wait_for_function("(document.querySelector('.wi-head h2')?.innerText || '').includes('1300007')"
                           " || !!document.querySelector('.wi-err')", timeout=300000)
    assert not page.locator(".wi-err").count(), page.locator(".wi-err").inner_text()
    assert "decision 3" in page.locator(".wi-head h2").inner_text()
    assert page.locator("[data-testid=wi-card][data-chosen='1']").count() == 1
    assert page.get_by_test_id("wi-card").count() >= 2
    assert page.locator(".wi-card img").first.evaluate("i => i.naturalWidth > 0")
    assert page.errors == []
    for p in (ROOT / "results" / "v5" / "whatif").glob("1300007_*"):   # test artefact, not evidence
        p.unlink()


def test_whatif_refuses_test_seeds(app):
    r = urllib.request.Request(app.base + "/api/whatif/run", json.dumps(dict(seed=1100000, step=2)).encode(), {"content-type": "application/json"})
    out = json.load(urllib.request.urlopen(r, timeout=120))
    assert "error" in out and "test seeds" in out["error"]


def test_theatre_shows_a_live_run(app, page):
    _go(page, "theatre")
    page.get_by_test_id("theatre").wait_for(timeout=10000)
    if app.status()["state"] in ("running", "paused"):
        app.cmd(cmd="stop")
        app.until(lambda: app.status()["state"] not in ("running", "paused", "starting"), 30)
    assert app.cmd(cmd="start", seed=1300011, condition="standard")["ok"]
    app.until(lambda: app.status()["state"] == "running", 30)
    page.wait_for_function("document.querySelector('[data-testid=th-narration]').innerText.length > 10", timeout=60000)
    assert page.get_by_test_id("th-sorted").inner_text().strip()[0].isdigit()
    app.cmd(cmd="stop")
    assert page.errors == []


def test_preflight_runs_and_catches_a_fault(page):
    _go(page, "preflight")
    page.locator("select[aria-label='Rehearse a fault']").select_option("hot_servo")
    page.get_by_test_id("pf-run").click()
    page.wait_for_selector("[data-testid=pf-verdict][data-verdict='fail']", timeout=240000)
    assert page.locator("[data-level=fail]").count() >= 1
    assert page.errors == []


def test_judge_shows_a_session_scoreboard(page):
    """A 2-unit sim Judge session (Mock operator) written by scripts/judge_mode.py appears with its scoreboard."""
    name = f"e2e_judge_{int(time.time())}"
    r = subprocess.run([sys.executable, "scripts/judge_mode.py", "--backend", "sim", "--operator", "mock", "--base-seed", "1301000",
                        "--max-units", "2", "--no-video", "--sheets", "none", "--session", name], cwd=ROOT, capture_output=True, text=True, timeout=600)
    folder = ROOT / "results" / "v5" / "trials" / name
    try:
        assert r.returncode == 0, r.stderr[-800:]
        _go(page, "judge")
        page.wait_for_function("(n) => document.querySelector('main').innerText.includes(n)", arg=name, timeout=15000)
        page.locator("main select").first.select_option(name)
        page.wait_for_function("document.querySelector('main').innerText.match(/2\\s*\\/\\s*\\d+/)", timeout=15000)
        assert page.errors == []
    finally:
        import shutil
        shutil.rmtree(folder, ignore_errors=True)


def test_projector_text_and_contrast(page):
    """Settings: text size applies to Judge Mode, high contrast to the whole window; both are kept."""
    _go(page, "settings")
    pick = lambda group, name: page.get_by_role("radiogroup", name=group, exact=True).get_by_text(name, exact=True).click()
    pick("Projector text size", "150 %")
    pick("Contrast", "High")
    assert page.evaluate("document.documentElement.dataset.contrast") == "high"
    _go(page, "judge")
    page.locator(".judge").wait_for(timeout=15000)
    assert page.evaluate("getComputedStyle(document.querySelector('.judge')).zoom") == "1.5"
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    _go(page, "settings")
    pick("Projector text size", "Normal")
    pick("Contrast", "Normal")
    assert page.evaluate("document.documentElement.dataset.contrast") == "normal"
    assert page.errors == []


def test_safety_hold_banner_and_confirmation(page):
    """Mock run with a synthetic hand: the arm holds, the app says why, a confirmation is refused while the hand is there
    and accepted afterwards, and the run goes on. Counted as one safety hold."""
    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        port = so.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    p = subprocess.Popen([sys.executable, "scripts/run_real.py", "--backend", "mock", "--real", "--slow", "--app", "--port", str(port), "--camera-mode", OVER,
                          "--seed", "1300700", "--demo-hand", "16", "6"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        t0 = time.time()
        while time.time() - t0 < 90:
            try:
                if _get(base + "/api/guard").get("active"):
                    break
            except OSError:
                pass
            assert p.poll() is None, "run_real stopped"
            time.sleep(0.2)
        g = page.context.browser.new_page(viewport=dict(width=1366, height=768))
        errors = []
        g.on("pageerror", lambda e: errors.append(str(e)))
        g.add_init_script("localStorage.setItem('visor-ui-4', JSON.stringify({state: {welcome: false}, version: 0}))")
        g.goto(base + "/#safety")
        g.get_by_test_id("devices").wait_for(timeout=20000)
        g.get_by_test_id("hold").wait_for(timeout=90000)
        if g.get_by_test_id("hold-confirm").is_disabled():
            r = urllib.request.Request(base + "/api/guard/confirm", b"", method="POST")
            with pytest.raises(urllib.error.HTTPError):
                urllib.request.urlopen(r, timeout=5)
        g.wait_for_function("!document.querySelector('[data-testid=hold-confirm]').disabled", timeout=60000)
        g.get_by_test_id("hold-confirm").click()
        g.get_by_test_id("hold").wait_for(state="detached", timeout=20000)
        s = _get(base + "/api/guard")
        assert s["counts"]["safety_hold"] == 1 and s["safety_state"] == "ok" and s["holding"] == []
        assert errors == []
        g.close()
    finally:
        p.kill()
