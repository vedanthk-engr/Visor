"""Screens the plain capture misses: a recorded run opened in Replay (every tab) and each step of the Present story.

    python scripts/ui_deep.py --port 8770 --out docs/images/v3/ui_rounds/round_2 [--size 1920x1080] [--only replay present results]
"""
import argparse
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8770)
ap.add_argument("--out", required=True)
ap.add_argument("--size", default="1920x1080")
ap.add_argument("--only", nargs="*", default=["replay", "present", "results"])
a = ap.parse_args()
w, h = map(int, a.size.split("x"))
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
errors = []
with sync_playwright() as p:
    b = p.chromium.launch(headless=True, args=["--use-angle=d3d11", "--ignore-gpu-blocklist"])
    page = b.new_page(viewport=dict(width=w, height=h))
    page.on("console", lambda m: errors.append(m.text[:300]) if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append("pageerror: " + str(e)[:500]))
    page.goto(f"http://127.0.0.1:{a.port}/")
    page.wait_for_function("window.__visor", timeout=20000)
    time.sleep(2)
    if "replay" in a.only:
        page.evaluate("location.hash = 'replay'")
        page.locator("[data-testid=runs] tbody tr").first.click()
        page.wait_for_selector("[data-testid=timeline]")
        time.sleep(2)
        bx = page.locator("[data-testid=timeline]").bounding_box()
        page.mouse.click(bx["x"] + 0.45 * bx["width"], bx["y"] + bx["height"] / 2)
        for tab in ("Twin", "Planner", "World model", "Telemetry"):
            page.locator("main").get_by_text(tab, exact=True).first.click()
            time.sleep(1.5)
            page.screenshot(path=str(out / f"replay_{tab.split()[0].lower()}_{a.size}.png"))
    if "present" in a.only:
        page.evaluate("location.hash = 'present'")
        page.wait_for_selector("section.beat", timeout=30000)
        for i in range(page.locator("section.beat").count()):
            page.evaluate("(i) => document.querySelectorAll('section.beat')[i].scrollIntoView({block: 'center'})", i)
            time.sleep(2.2)
            page.screenshot(path=str(out / f"present_{i}_{a.size}.png"))
    if "results" in a.only:
        page.evaluate("location.hash = 'results'")
        time.sleep(2)
        n = page.evaluate("(() => { const e = document.querySelector('.results'); let x = e; while (x && x.scrollHeight <= x.clientHeight + 4) x = x.parentElement; window.__s = x; return x ? Math.ceil(x.scrollHeight / x.clientHeight) : 1 })()")
        for i in range(min(n, 8)):
            page.evaluate("(i) => window.__s && (window.__s.scrollTop = i * window.__s.clientHeight)", i)
            time.sleep(0.7)
            page.screenshot(path=str(out / f"results_{i}_{a.size}.png"))
    b.close()
print("errors:", errors[:6])
