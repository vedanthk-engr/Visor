"""Screenshot every Mission Control workspace on a running server, with live data, and report browser errors.

    python scripts/ui_shots.py --port 8770 --out docs/images/v3/ui_rounds/round_1 [--size 1920x1080] [--only operate planner]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

WS = ["operate", "twin", "planner", "model", "telemetry", "perception", "safety", "hardware", "replay", "results", "present", "settings", "styleguide"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--out", default="docs/images/v3/ui_rounds/round_1")
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--only", nargs="*", default=WS)
    ap.add_argument("--seed", type=int, default=990005)
    ap.add_argument("--no_start", action="store_true")
    a = ap.parse_args()
    w, h = map(int, a.size.split("x"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True, args=["--use-angle=d3d11", "--ignore-gpu-blocklist"])
        page = b.new_page(viewport=dict(width=w, height=h))
        page.on("console", lambda m: errors.append(f"{m.type}: {m.text}"[:600]) if m.type in ("error", "warning") else None)
        page.on("pageerror", lambda e: errors.append("pageerror: " + str(e)[:900]))
        page.add_init_script("localStorage.getItem('visor-ui-4') || localStorage.setItem('visor-ui-4', JSON.stringify({state: {welcome: false}, version: 0}))")
        page.goto(f"http://127.0.0.1:{a.port}/")
        page.wait_for_function("window.__visor", timeout=20000)
        time.sleep(4)
        if not a.no_start:
            r = page.evaluate("(s) => fetch('/api/control',{method:'POST',headers:{'content-type':'application/json'},"
                              "body:JSON.stringify({cmd:'start',source:'sim',condition:'combined',seed:s,mode:'full'})}).then(r=>r.json())", a.seed)
            print("start:", json.dumps(r)[:300])
            time.sleep(14)
        for ws in a.only:
            n = len(errors)
            page.evaluate("(w) => { location.hash = w }", ws)
            time.sleep(3.5)
            page.screenshot(path=str(out / f"{ws}_{a.size}.png"))
            over = page.evaluate("document.documentElement.scrollWidth - innerWidth")
            print(f"{ws:11s} new errors {len(errors) - n}  page overflow {over}")
        b.close()
    for e in dict.fromkeys(errors):
        print("  ", e)


if __name__ == "__main__":
    main()
