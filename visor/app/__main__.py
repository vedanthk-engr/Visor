"""Launch VISOR Mission Control.

    python -m visor.app                 # native window (pywebview) on top of a local uvicorn server
    python -m visor.app --browser       # open in the default browser instead
    python -m visor.app --headless      # server only (for screenshots / tests)

The app never drives the real arm: the "real" source is refused by Session; real runs go through
scripts/run_real.py, which requires --real, a typed confirmation and starts in shadow mode.
"""
from __future__ import annotations

import argparse
import threading
import time
import urllib.request
import webbrowser


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--browser", action="store_true")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--page", default="", help="workspace to open first, e.g. operate or judge")
    ap.add_argument("--theatre", action="store_true", help="also open the Imagination Theatre (full screen on a second display, if there is one)")
    from visor.modes import add_mode_arg
    add_mode_arg(ap)
    a = ap.parse_args()

    import uvicorn
    from visor.app.server import create_app

    app = create_app(a.config, camera_mode=a.camera_mode)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=a.port, log_level="warning"))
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

    if a.headless:
        th.join()
        return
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
