"""The robot station on an EMULATED real arm: the code path of the real SO-101 (no Mock shortcuts: wall-clock servo bus and
camera threads, live scene check, measured trial placement, freeze) with a hidden simulated world instead of motors.
Everything it writes goes to the folder given; nothing physical is opened.

    python tests/emulated_arm.py --folder <temporary folder> --port 8791

A second small server on port + 1 is the operator's hands: POST {"place": "ask"} lays the objects out as the open trial wants,
{"place": 940000} as a free scene, {"push": [i, dx, dy]} moves cube i, {"bus": false} pulls the servo cable, {"camera": false} the camera's."""
from __future__ import annotations

import argparse
import functools
import json
import os
import queue
import shutil
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


class World(threading.Thread):
    """Owns the hidden world and its pictures; runs at the clock's speed."""

    def __init__(self, two: bool = False):
        super().__init__(daemon=True)
        self.jobs, self.state, self.frame, self.target, self.on = queue.Queue(), None, None, None, False
        self.bus = self.camera = True
        self.two, self.wframe = two, None          # two: the wrist camera as well
        self.ready = threading.Event()
        self.seq = 0

    def run(self):
        import run_real as R
        from visor.finale.scenegen import NOMINAL_BASE
        from visor.hw.camera import MockCamera
        from visor.hw.mock_world import Gaps, MockWorld
        from visor.hw.robot import MockRobot
        from visor.sim.scene import Scene
        sc = Scene()
        sc.set_camera_side(True)
        w = MockWorld(Gaps.random(np.random.default_rng(0), level=1.0), sc, seed=0)
        rob, cam, wcam = MockRobot(w), MockCamera(w), MockCamera(w, camera="wrist")
        self.base, self.ik, self.w = tuple(NOMINAL_BASE), sc.ik, w
        q0 = np.clip(R.REST_Q, *np.array(w.scene.m.jnt_range[:6]).T)
        self.q0 = q0

        def place(cfg):
            from dataclasses import replace
            w.reset(replace(cfg, base=list(self.base)), q0)
            w.set_torque(False)
        self.place = place
        from visor.hw.camera_guard import sample_real
        place(sample_real(940000, "standard"))
        last = time.time()
        while True:
            while not self.jobs.empty():
                self.jobs.get()()
            if self.on and not w.torque_enabled:                 # motors start from where they are (goal_to_present)
                w._applied, w._queue[:] = w.scene.d.qpos[:6].copy(), []
            w.set_torque(self.on)
            if self.on and self.target is not None:
                w.command(self.target)
            now = time.time()
            w.advance(min(0.1, max(0.005, now - last)))
            last = now
            if self.bus:
                s = rob.read_state()
                s.t, s.torque_enabled, s.load = time.time(), self.on, 0.5 * s.load      # simulated servos saturate while they move, real ones do not
                self.state = s
            if self.camera:
                self.seq += 1
                f = cam._shoot()
                f.t, f.seq = time.time(), self.seq
                self.frame = f
                if self.two:
                    g = wcam._shoot()
                    g.t, g.seq = f.t, self.seq
                    self.wframe = g
            self.ready.set()
            time.sleep(max(0.0, 0.05 - (time.time() - now)))


class Robot:
    source = "real"

    def __init__(self, w):
        self.w, self.next = w, time.perf_counter()

    def connect(self):
        if not self.w.bus:
            raise RuntimeError("no motor answers")

    def disconnect(self): ...
    def set_torque_limits(self, f): ...
    def read_state(self): return self.w.state
    def send_joint_targets(self, q, max_speed=None):
        self.w.target = np.asarray(q, float).copy()
        return self.w.target.copy()

    def torque_on(self):
        self.w.target, self.w.on = self.w.state.q.copy(), True

    def torque_off(self): self.w.on = False
    def goal_to_present(self): self.w.target = self.w.state.q.copy()
    def wait_tick(self, dt):
        self.next = max(self.next + dt, time.perf_counter())
        time.sleep(max(0.0, self.next - time.perf_counter()))


class Camera:
    source = "real"

    def __init__(self, w): self.w, self.soft, self.exposure, self.locked_settings = w, None, -4.0, {}
    def connect(self):
        if not self.w.camera:
            raise RuntimeError("camera 2 could not be opened")

    def disconnect(self): ...
    def set_exposure(self, v): self.exposure = v
    def heartbeat(self): return self.w.frame.t
    @property
    def seq(self): return self.w.seq
    def read(self):
        f = self.w.frame
        if self.soft is None:
            return f
        from dataclasses import replace
        return replace(f, rgb=np.clip(f.rgb * self.soft, 0, 255).astype(np.uint8))


class Wrist(Camera):
    def heartbeat(self): return self.w.wframe.t
    def read(self): return self.w.wframe


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--port", type=int, default=8791)
    ap.add_argument("--camera-mode", dest="mode", choices=["overhead_only", "overhead_wrist"], default="overhead_only")
    ap.add_argument("--all-speeds", dest="all_speeds", action="store_true", help="Medium and Full without the clean slow runs")
    a = ap.parse_args()
    d = Path(a.folder).resolve()
    calib = d / "calib"
    if not calib.exists():
        shutil.copytree(ROOT / "calib" / "mock", calib)
        (calib / "unlock.json").unlink(missing_ok=True)
        (calib / "surface.yaml").write_text("margin: [0.04, 0.035, 0.155]\ncamera_opposite: true\n", encoding="utf-8")     # as on the real desk
    import robot_station as RS
    import run_real as R
    from visor.app import station_trials as T
    from visor.hw import factory, preflight
    from visor.hw.backend import HardwareBackend
    from visor.hw.calibrate import load_camera
    from visor.hw.safety_real import RealSafety
    from visor.hw.scene_check import SceneCheck
    from visor.finale import freeze as F
    from visor.finale.scenegen import Geometry
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    cfg["hw"]["calib_dir"], cfg["paths"]["results"] = str(calib), str(d / "results")
    cfg["hw"]["station_all_speeds"] = a.all_speeds      # the tests check the lock itself, whatever the operator set
    cfg["hw"]["grasp_aim"] = dict(cfg["hw"].get("grasp_aim") or {}, across_mm=0.0, gate_mm=9.0)     # the twin's fingers are centred
    (d / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    w = World(a.mode == "overhead_wrist")
    w.start()
    w.ready.wait(60)
    (calib / "base_pose.json").write_text(json.dumps(dict(base=list(w.base), method="touch")), encoding="utf-8")

    def build(x, c):
        cam, two = load_camera(calib), a.mode == "overhead_wrist"
        be = HardwareBackend(Robot(w), Camera(w), w.ik, cam, safety=RealSafety(Robot(w), w.ik, slow=True), world=None,
                             wrist=Wrist(w) if two else None, wrist_cam=w.w.scene.wrist_mount() if two else None)
        be.fixed_base, be.camera_opposite = list(w.base), True
        return be, calib
    R._build_backend = build
    R.check_wrist = lambda *k: None                                          # its pictures come at 20 per second, not 30
    SceneCheck.load = classmethod(lambda cls, c, base, q: cls(base, w.frame.rgb.copy(), load_camera(calib), w.q0))
    factory.open_usb_camera = lambda *k: (_ for _ in ()).throw(RuntimeError("emulated arm has no wrist picture"))
    preflight.write = lambda *k: None
    active = d / "real_active.json"                                          # never the project's own freeze
    T.FreezeGuard = functools.partial(F.FreezeGuard, active=active)
    T.freeze = lambda name, *k, **kw: F.freeze(name, *k, active=active, dest=d / "freezes" / name, **kw)
    os.environ["VISOR_SEED_REGISTRY"] = str(d / "seeds.json")
    T.claim_real_trials = functools.partial(T.claim_real_trials, active=active)
    T.RESULTS = d / "trials"
    T.RESULTS.mkdir(exist_ok=True)
    from visor.telemetry import bus as B
    rec = B.Recorder
    B.Recorder = lambda b, run_id, root=None: rec(b, run_id, root=str(d / "logs"))      # both recorders: not among the recordings of real runs
    from visor.app import external as X
    stream = X.StreamRecorder
    X.StreamRecorder = lambda root, *k: stream(d, *k)
    station = {}
    from visor.app import station as ST
    init = ST.Station.__init__

    def keep(self, *k, **kw):
        init(self, *k, **kw)
        station["st"] = self
    ST.Station.__init__ = keep

    class Hands(BaseHTTPRequestHandler):
        def log_message(self, *k): ...
        def do_POST(self):
            b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            from visor.hw.camera_guard import sample_real
            from visor.sim.randomize import SceneConfig
            if "place" in b:
                c = station["st"]._next if b["place"] == "ask" else sample_real(int(b["place"]), "standard")
                w.jobs.put(lambda: w.place(SceneConfig.from_dict(c.to_dict())))
            if "push" in b:
                i, dx, dy = b["push"]

                def push():
                    k = w.w.scene.cube_qadr[int(i)]
                    w.w.scene.d.qpos[k:k + 2] += [dx, dy]
                w.jobs.put(push)
            for k in ("bus", "camera"):
                if k in b:
                    setattr(w, k, bool(b[k]))
            sc = w.w.scene
            r = json.dumps(dict(sorted=int(sc.sorted_mask().sum()), torque=w.on, q=np.degrees(w.state.q).round(1).tolist())).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(r)
    threading.Thread(target=HTTPServer(("127.0.0.1", a.port + 1), Hands).serve_forever, daemon=True).start()
    del Geometry
    sys.argv = ["robot_station.py", "--backend", "real", "--port", str(a.port), "--config", str(d / "config.yaml"), "--camera-mode", a.mode]
    code = 1
    try:
        code = RS.main()
    except SystemExit as e:
        print(e)
    except Exception:
        import traceback
        traceback.print_exc()
    sys.stdout.flush()
    os._exit(code)


if __name__ == "__main__":
    main()
