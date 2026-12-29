"""Launch VISOR Mission Control.

    python -m visor.app                 # native window (pywebview) on top of a local uvicorn server
    python -m visor.app --browser       # open in the default browser instead
    python -m visor.app --headless      # server only (for screenshots / tests)

Started like this the app never drives the real arm. scripts/mission_control.py (Start_VISOR.bat) opens the window that
changes between this simulation, the Mock rig and the real arm (visor/app/engines.py).
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import urllib.request
import webbrowser


SPLASH = """<html><body style="margin:0;height:100vh;display:grid;place-items:center;background:#0a0c10;color:#e6edf3;font:15px Inter,Segoe UI,sans-serif">
<div style="text-align:center"><svg width="64" height="64" viewBox="0 0 24 24" fill="none" stroke="#38bdf8" stroke-width="2" stroke-linecap="round"><path d="M4 5l8 15 8-15"/></svg>
<h1 style="font-size:22px;margin:14px 0 6px">VISOR Mission Control</h1><div style="color:#8b949e">Loading the world model</div>
<div style="width:220px;height:3px;margin:20px auto;background:#1c2330;overflow:hidden;border-radius:2px"><i style="display:block;width:40%;height:100%;background:#38bdf8;animation:m 1s ease-in-out infinite alternate"></i></div></div>
<style>@keyframes m{from{transform:translateX(0)}to{transform:translateX(150%)}}</style></body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--browser", action="store_true")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--autorun", action="store_true", help="play one simulated scene after the other")
    ap.add_argument("--page", default="", help="workspace to open first, e.g. operate or judge")
    ap.add_argument("--window", default="", metavar="URL", help="only open a window on a Mission Control that another program serves")
    ap.add_argument("--theatre", action="store_true", help="also open the Imagination Theatre (full screen on a second display, if there is one)")
    from visor.modes import add_mode_arg
    add_mode_arg(ap)
    a = ap.parse_args()
    if a.window:
        import webview
        w = webview.create_window("VISOR Mission Control", html=SPLASH, width=1600, height=960, min_size=(1100, 700), maximized=True, background_color="#0a0c10")

        def when_ready():
            while True:
                try:
                    urllib.request.urlopen(a.window.split("#")[0] + "api/status", timeout=1).close()
                    break
                except OSError:
                    time.sleep(0.1)
            w.load_url(a.window)
        webview.start(when_ready)
        return

    import uvicorn
    from visor.app import engines
    from visor.app.server import create_app

    app = create_app(a.config, camera_mode=a.camera_mode)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=a.port, log_level="warning", timeout_graceful_shutdown=2))
    gw, req = app.state.gw, {}

    def leave(r: dict) -> dict:                  # scripts/mission_control.py takes over (another engine, a tool, the end)
        req.update(r)

        def out():
            if r["kind"] != "quit":
                engines.write_request(r)
            try:
                gw._end_recording()
            finally:
                sys.stdout.flush()
                os._exit(0 if r["kind"] == "quit" else engines.SWITCH)      # the workers watch this process and end with it
        threading.Timer(0.2, out).start()
        return dict(ok=True)
    gw.leave = leave
    gw.status["engine"] = engines.info()
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    url = f"http://127.0.0.1:{a.port}/"
    for _ in range(100):
        try:
            urllib.request.urlopen(url + "api/status", timeout=0.5)
            break
        except Exception:
            time.sleep(0.1)
    print(f"[visor.app] Mission Control at {url}")

    page, theatre = (f"#{a.page}" if a.page else ""), url + "#theatre?solo=1"

    if a.autorun:
        def autorun():
            while gw.status["state"] == "booting" and th.is_alive():
                time.sleep(0.2)
            time.sleep(1.0)
            if gw.status["state"] == "idle":     # the operator was not faster
                # seeds from a range that no training, validation or test uses
                gw.loop.call_soon_threadsafe(gw.command, dict(cmd="start", source="sim", condition="combined", seed=700000 + int(time.time()) % 10000, mode="full", autoplay=True))
        threading.Thread(target=autorun, daemon=True).start()
    if a.headless:
        while th.is_alive():
            th.join(0.5)
        if req and req["kind"] != "quit":
            engines.write_request(req)
            sys.stdout.flush()
            os._exit(engines.SWITCH)
        os._exit(0 if req else 1)
    if not a.browser:
        try:
            import webview
            webview.create_window("VISOR Mission Control", url + page, width=1600, height=960, min_size=(1100, 700), maximized=True)
            if a.theatre:
                S = list(webview.screens)
                if len(S) > 1:                   # projector: borderless on the second display
                    webview.create_window("VISOR Imagination Theatre", theatre, screen=S[1], fullscreen=True)
                else:
                    webview.create_window("VISOR Imagination Theatre", theatre, width=1280, height=720)
                print(f"[visor.app] Imagination Theatre on display {min(2, len(S))} of {len(S)}")
            webview.start()
            server.should_exit = True
            return
        except Exception as e:  # no WebView2 runtime etc.
            print(f"[visor.app] pywebview unavailable ({e!r}); opening browser")
    webbrowser.open(url + page)
    if a.theatre:
        webbrowser.open_new(theatre)
    try:
        th.join()
    except KeyboardInterrupt:
        server.should_exit = True


if __name__ == "__main__":
    main()
