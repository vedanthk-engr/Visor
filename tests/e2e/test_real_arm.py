"""Mission Control's "Real arm (watch only)" source, end to end, on the emulated servo bus (VISOR_ARM=demo).

    python -m pytest tests/e2e/test_real_arm.py -q
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_app import App, pw  # noqa: E402


@pytest.fixture(scope="module")
def app():
    os.environ["VISOR_ARM"] = "demo"
    try:
        a = App()
    finally:
        del os.environ["VISOR_ARM"]
    yield a
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(a.p.pid), "/T", "/F"], capture_output=True)
    else:
        a.p.terminate()


def test_watch_arm(app):
    with pw.sync_playwright() as p:
        b = p.chromium.launch(headless=True, args=["--use-angle=d3d11" if os.name == "nt" else "--use-gl=egl", "--ignore-gpu-blocklist"])
        g = b.new_page(viewport=dict(width=1600, height=900))
        errors = []
        g.on("pageerror", lambda e: errors.append(str(e)))
        g.add_init_script("localStorage.setItem('visor-ui-4', JSON.stringify({state: {welcome: false}, version: 0}))")
        g.goto(app.base + "/#operate")
        g.get_by_label("Source", exact=True).select_option("arm")
        g.get_by_test_id("start").click()
        app.until(lambda: app.status()["state"] == "running", 20)
        g.wait_for_selector("[data-testid=arm-banner][data-ok=true]")
        assert g.get_by_test_id("runstate").get_attribute("data-state") == "demo"      # never shown as a real arm
        g.wait_for_function("window.__visor.live.decisions.length >= 3", timeout=20000)
        val = lambda k: g.evaluate(f"window.__visor.live.value('{k}')")
        q = []
        for _ in range(40):
            q.append([val(f"q.{i}") for i in range(6)])
            time.sleep(0.1)
        n0 = g.evaluate("window.__visor.live.decisions.at(-1).step")
        time.sleep(3)
        n1 = g.evaluate("window.__visor.live.decisions.at(-1).step")
        span = np.degrees(np.ptp(np.array(q), axis=0))
        assert (span[:5] > 4).all(), span                          # every joint follows the bus
        assert abs(val("voltage.0") - 12.1) < 0.01
        assert n1 - n0 >= 4                                         # the model keeps deciding while the arm moves
        s = app.status()
        assert s["arm"]["ok"] and s["arm"]["demo"] and s["source"] == "arm"
        g.wait_for_selector("[data-testid=follow]")
        if d := os.environ.get("VISOR_SHOTS"):
            g.screenshot(path=f"{d}/arm_operate.png")
            g.goto(app.base + "/#hardware"); time.sleep(1.5)
            g.screenshot(path=f"{d}/arm_hardware.png")
            print("span deg", span.round(1), "decisions/s", (n1 - n0) / 3, "arm", s["arm"], "perf", s["perf"])
        assert app.cmd(cmd="estop")["ok"]
        app.until(lambda: "power switch" in app.status()["message"], 5)
        assert app.cmd(cmd="start", source="sim", condition="standard", seed=700001)["ok"]
        app.until(lambda: app.status()["state"] == "running", 20)
        assert app.status()["arm"] is None and not errors
        b.close()
