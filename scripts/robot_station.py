"""The robot station behind Mission Control (visor/app/station.py): arm, cameras, trained models and the web server.

Started by scripts/mission_control.py; on its own it serves the page only:
    python scripts/robot_station.py --backend mock --port 8765      then open http://127.0.0.1:8765
The arm is limp until the operator presses Start in the window and confirms."""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import run_real as R  # noqa: E402
from visor.app import engines as E  # noqa: E402
from visor.modes import apply_mode, load_mode  # noqa: E402
from visor.paths import load_config, paths  # noqa: E402

_keep = []


def on_console_close(f) -> None:
    """Closing the black console window must not leave the arm powered without a program."""
    if os.name != "nt":
        return
    import ctypes
    typ = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_uint)

    def handler(event):
        if event in (2, 5, 6):                 # close, log-off, shutdown
            f()
        return 0
    _keep.append(typ(handler))
    ctypes.windll.kernel32.SetConsoleCtrlHandler(_keep[-1], 1)


def first_in_line() -> None:
    """The arm's control comes before browsers and other programs of the laptop (above normal, not real-time)."""
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x8000)


def preload() -> None:
    """Everything that takes seconds to import, in one thread; nothing is opened."""
    import torch  # noqa: F401
    import visor.models.ensemble  # noqa: F401
    import visor.planning.mpc  # noqa: F401
    import visor.app.external  # noqa: F401
    import visor.app.server  # noqa: F401
    import visor.app.station_trials  # noqa: F401
    import visor.hw.factory  # noqa: F401
    import visor.hw.preflight  # noqa: F401
    import visor.hw.safety_real  # noqa: F401
    import visor.hw.scene_check  # noqa: F401
    import visor.hw.wood  # noqa: F401
    import visor.safety.guard  # noqa: F401
    import visor.telemetry.agent_bridge  # noqa: F401
    import uvicorn  # noqa: F401
    try:
        import lerobot.robots.so_follower  # noqa: F401
    except ImportError:
        pass                                    # said when the real arm is asked for


def waiting(gw, calib_dir, a) -> None:
    """The window is there before the arm: say what is going on. The arm is limp, so leaving now is harmless."""
    u = R.read_unlock(calib_dir)

    def leave(req: dict) -> dict:
        if req["kind"] != "quit":
            E.write_request(req)
        threading.Timer(0.2, lambda: os._exit(0 if req["kind"] == "quit" else E.SWITCH)).start()
        return dict(ok=True)
    gw.leave = leave
    gw.push_status(source=a.backend, state="idle", message="", drive="slow", station=dict(
        phase="checking", ready=False, hint="connecting the arm and the cameras" if a.backend == "real" else "setting up the rehearsal rig",
        clean=min(int(u.get("clean_slow_episodes", 0)), R.UNLOCK_N), need=R.UNLOCK_N, speeds=[], loose=False, light="", trial=None,
        tally=dict(runs=0, success=0, cubes=0), override=False, wrist_view=False, preflight=None))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["real", "mock"], default="real")
    ap.add_argument("--camera-mode", dest="camera_mode", choices=E.MODES, default="overhead_wrist")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--mock_seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=940000)
    a = ap.parse_args()
    a.slow, a.any_layout, a.wrist_fault, a.live, a.wrist_s = True, True, None, True, 1.0
    t0 = time.time()
    if a.backend == "real":
        first_in_line()
    from launch_v5 import free_port
    if free_port(a.port) != a.port:
        raise SystemExit(f"Port {a.port} is in use: another Mission Control is open. Close it first (two programs cannot share the arm).")

    cfg = apply_mode(load_config(a.config), a.camera_mode)
    hw = cfg.get("hw", {})
    cfg["planner"].setdefault("wm_threads", 2)          # one arm, one planner: same numbers, a third less thinking time per call
    if a.backend == "real":
        from visor.hw.factory import Opening
        a.opening = Opening(cfg, ["overhead", "wrist"] if a.camera_mode == "overhead_wrist" else ["overhead"])
    print("[station] loading the trained models ...")
    preload()
    from visor.app import station as ST
    from visor.telemetry.bus import Bus
    ST.T0 = t0
    bus = Bus()
    gw = R.serve_app(a.config, bus, None, cfg, a.port)
    gw.status["engine"] = E.info()
    waiting(gw, Path(hw.get("calib_dir", "calib")) / ("mock" if a.backend == "mock" else ""), a)
    pack, cfg, wm, fallback = load_mode(cfg)
    gw.cfg = cfg
    print(f"[station] {pack.mode}, models: {pack.name}; connecting {'the arm and the camera' if a.backend == 'real' else 'the Mock rig'} ...")
    from visor.app.station import Keys, Station, WristView
    from visor.hw.camera_guard import camera_down
    from visor.safety.guard import start_terminal_keys
    be, calib_dir = R.build_backend(a, cfg)
    gw.safety = be.safety
    st = None
    try:
        check = wrist = None
        if a.backend == "real":
            from visor.hw.factory import open_usb_camera
            from visor.hw.scene_check import SceneCheck
            if be.fixed_base is None:
                raise SystemExit("The arm's base is not calibrated: run the touch calibration first (Hardware page).")
            check = SceneCheck.load(calib_dir, be.fixed_base, R.REST_Q)
        if a.backend == "real" and a.camera_mode == "overhead_only":
            try:
                wrist = WristView(gw, open_usb_camera(cfg, "wrist"), be.camera)
            except Exception as e:
                print(f"[station] no wrist picture: {e}")
        st = Station(be, gw, bus, cfg, wm, fallback, calib_dir, paths(cfg)["results"] / "real", a.backend, check,
                     camera_down(cfg.get("hw", {}), a.backend == "real"), seed=a.seed,
                     unlock=(R.read_unlock, R.record_slow_episode, R.UNLOCK_N), relocate=R.relocate, wrist=wrist, config=a.config)
        on_console_close(st._limp)
        start_terminal_keys(Keys(st))
        print("[station] ready. Work from the window; Space or Esc here stops the arm.")
        st.loop()
    finally:
        if st is not None:
            st.close()
            if st.wrist is not None:
                st.wrist.close()
        else:
            be.safety.stop(True, "station exit")
        if be.world is None:
            for c in (be.robot, be.camera, be.wrist):
                try:
                    c.disconnect()
                except Exception:
                    pass
    if st.request is not None and st.request["kind"] != "quit":
        E.write_request(st.request)
        return E.SWITCH
    return 0


def entry() -> None:
    E.REASON.parent.mkdir(exist_ok=True)
    E.REASON.unlink(missing_ok=True)
    code, text = 0, ""
    try:
        code = main()
    except KeyboardInterrupt:
        print("\n[station] stopped with Ctrl+C")
    except SystemExit as e:
        code, text = (e.code or 0, "") if isinstance(e.code, int) or e.code is None else (1, e.code)
    except Exception as e:
        import traceback
        traceback.print_exc()
        code, text = 1, f"{type(e).__name__}: {e}"
    if text:
        print(text)
        E.REASON.write_text(json.dumps(dict(why=text, t=time.time())), encoding="utf-8")
    sys.stdout.flush()
    os._exit(code)                 # the planner's helper threads would keep the program open


if __name__ == "__main__":
    entry()
