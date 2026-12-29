"""Run VISOR on the physical SO-101 (or on Mock hardware standing in for it). Its parts also drive the arm in
scripts/mission_control.py (Start and Stop in the app) and scripts/judge_mode.py.

    python scripts/run_real.py --shadow                     # arm torque OFF; planner runs on the real camera,
                                                            # its commands go only to the twin in Mission Control
    python scripts/run_real.py --real --slow                # 30 % speed (velocity caps x0.3), typed confirmation
    python scripts/run_real.py --real                       # normal speed: unlocked only after 3 clean slow episodes
                                                            # (recorded in calib/unlock.json)
    add --backend mock to run the identical code path on Mock hardware (hidden sim-to-real gaps; nothing physical)
    --camera-mode overhead_wrist (default, two cameras) or overhead_only (one camera)
    add --app to serve Mission Control (http://127.0.0.1:8765) on this run's telemetry

Safety (hardware safety is absolute):
  * every command goes through RealSafety (joint limits, velocity/accel caps, geofence, load/temperature holds,
    watchdog, e-stop); the backend has no other path to the motors;
  * the real arm is connected with torque OFF; torque turns on only after the operator types MOVE;
  * shadow mode never turns torque on;
  * on exit (normal, Ctrl-C or error) the arm is stopped through the safety layer and torque is turned off.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visor.modes import add_mode_arg, apply_mode, load_mode  # noqa: E402
from visor.paths import load_config, paths  # noqa: E402

UNLOCK_N = 3
REST_Q = np.radians([-3.8, -107.9, 89.7, -102.8, 90.3, -8.5])      # arm folded, as in the calibration picture


# ---------------------------------------------------------------------- unlock bookkeeping
def unlock_file(calib_dir: Path) -> Path:
    return calib_dir / "unlock.json"


def read_unlock(calib_dir: Path) -> dict:
    p = unlock_file(calib_dir)
    return json.loads(p.read_text()) if p.exists() else dict(clean_slow_episodes=0, history=[])


def record_slow_episode(calib_dir: Path, summary: dict, safety_counts: dict) -> dict:
    """A slow episode is *clean* if it sorted every cube with no e-stop, no hard safety stop and no planner fault."""
    u = read_unlock(calib_dir)
    hard = {k: int(v) for k, v in safety_counts.items()
            if k in ("estop", "temperature_stop", "load_hold", "watchdog", "planner_fault", "comm_error") and v}
    clean = bool(summary.get("success")) and not hard
    u["history"].append(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), success=bool(summary.get("success")),
                             cubes=int(summary.get("cubes_correct", 0)), hard_safety=hard, clean=clean))
    u["clean_slow_episodes"] = int(u.get("clean_slow_episodes", 0)) + int(clean) if clean else 0  # consecutive
    u["unlocked"] = u["clean_slow_episodes"] >= UNLOCK_N
    unlock_file(calib_dir).parent.mkdir(parents=True, exist_ok=True)
    unlock_file(calib_dir).write_text(json.dumps(u, indent=1))
    return u


# ---------------------------------------------------------------------- shadow backend
class ShadowBackend:
    """Wraps a hardware backend: observations are real, commands are NOT sent (the arm holds with torque off).

    ``ctrl`` tracks the planner's commanded targets so the planned motion can be shown on the twin; the measured
    joints stay where the arm is. Used to check perception, calibration and planning on the real rig before motion.
    """

    def __init__(self, inner):
        self.inner = inner
        self.ctrl = inner.joints().copy()
        self.n_cmds = 0
        self.on_state = None

    def __getattr__(self, k):
        return getattr(self.inner, k)

    @property
    def scene(self):
        return self.inner.scene

    @property
    def safety(self):
        return self.inner.safety

    @property
    def time(self) -> float:
        return self.inner.time

    def step(self, target: np.ndarray) -> dict:
        tgt = np.asarray(target, float)
        if self.inner.safety is not None:      # what the safety layer WOULD do (no command is sent)
            evs = [e for e in (self.inner.safety.geofence(tgt),) if e]
        else:
            evs = []
        self.ctrl = tgt.copy()
        self.n_cmds += 1
        time.sleep(self.inner.dt)
        st = self.inner.robot.read_state()
        self.inner._st = st
        if self.on_state:
            self.on_state(st)
        return {"collision": False, "safety": evs, "shadow": True}

    def reset_episode(self, scfg, park_q) -> None:
        if self.inner.world is not None:            # mock: the operator lays out the scene; arm placed at park
            self.inner.reset_episode(scfg, park_q)
        self.ctrl = self.inner.joints().copy()


# ---------------------------------------------------------------------- set-up
def confirm(word: str, msg: str) -> None:
    print("\n=== REAL HARDWARE ===\n" + msg)
    if input(f"Type {word} to continue: ").strip() != word:
        print("Not confirmed: exiting without moving.")
        sys.exit(2)


def overhead_size() -> tuple:
    from visor.cameras import load_specs
    s = load_specs()["overhead"]
    return s.w, s.h


def check_wrist(be, seconds: float = 2.0, min_fps: float = 20.0) -> None:
    """overhead_wrist starts only with a live wrist stream; otherwise say what to do instead."""
    why = ""
    try:
        f0, t0, n, last, pics = be.wrist.read(), time.time(), 0, None, []
        if f0 is None:
            why = "sends no pictures"
        elif be.world is None:                               # real camera: rate, frozen picture, darkness
            while time.time() - t0 < seconds:
                f = be.wrist.read()
                if last is not None and f.seq != last:
                    n += 1
                    pics.append(f.rgb[::16, ::16].astype(float))
                last = f.seq
                time.sleep(0.004)
            if n / seconds < min_fps:
                why = f"sends only {n / seconds:.0f} pictures per second"
            elif max(np.abs(b - a).mean() for a, b in zip(pics, pics[1:])) < 1e-6:
                why = "repeats the same picture"
            elif pics[-1].mean() < 8:
                why = "sends black pictures"
        if not why:
            print("[run_real] wrist camera: live")
            return
    except Exception as e:
        why = f"cannot be read ({type(e).__name__})"
    if be.safety is not None:
        be.safety.stop(True, "wrist camera check")
    sys.exit(f"The wrist camera {why}: overhead_wrist does not start. Check the cable and scripts/hw_cameras.py --check, "
             "or run with --camera-mode overhead_only, which needs the overhead camera only.")


def build_backend(a, cfg):
    be, calib_dir = _build_backend(a, cfg)
    if cfg["camera_mode"] == "overhead_wrist":
        if getattr(a, "wrist_fault", None) is not None and be.world is not None:
            from visor.hw.camera import StreamFault           # rehearsal on Mock: unplug the wrist camera at this second
            be.wrist.fault = StreamFault("drop", a.wrist_fault)
        check_wrist(be, getattr(a, "wrist_s", 2.0))
    return be, calib_dir


def _build_backend(a, cfg):
    hw = cfg.get("hw", {})
    from visor.hw.calibrate import load_camera, load_wrist_camera
    if a.backend == "mock":
        from visor.hw.factory import make_mock_backend
        from visor.hw.mock_world import Gaps
        calib_dir = Path(hw.get("calib_dir", "calib")) / "mock"
        cam = load_camera(calib_dir) or "calibrate"
        if cam != "calibrate" and (int(cam["w"]), int(cam["h"])) != overhead_size():
            cam = "calibrate"                                               # calibrated with another camera (v3)
        gaps = Gaps.random(np.random.default_rng(a.mock_seed), level=1.0)   # the rig calibrated in calib/mock
        be = make_mock_backend(gaps, seed=a.mock_seed, with_depth=False, cam_params=cam, slow=a.slow,
                               wrist=cfg["camera_mode"] == "overhead_wrist",
                               wrist_cam=load_wrist_camera(calib_dir) or "calibrate")
        return be, calib_dir
    from visor.hw.factory import make_real_backend
    calib_dir = Path(hw.get("calib_dir", "calib"))
    cam = load_camera(calib_dir)
    if cam is None:
        sys.exit("No camera calibration in calib/ — run scripts/hw_calibrate.py intrinsics/table --real first.")
    if (int(cam["w"]), int(cam["h"])) != overhead_size():
        sys.exit("calib/ holds a calibration made at another picture size. Calibrate again: scripts/hw_calibrate.py "
                 "intrinsics --real, then table --real.")
    be = make_real_backend(cfg, cam, slow=a.slow, opening=getattr(a, "opening", None))
    if getattr(a, "live", False):                                         # the station measures it all the time while placing
        return be, calib_dir
    follow_camera(be, calib_dir, must=not a.any_layout)
    return be, calib_dir


def relocate(be, agent, check, calib_dir: Path) -> str:
    """During a hold: measure the overhead camera again and go on from there. "" or the reason why not."""
    from visor.hw.wood import follow
    rgb, q = be.camera.read().rgb, be.joints()
    cam, _, why = follow(Path(calib_dir), be.cam, rgb)
    if cam is None:
        return f"camera position unclear ({why}); take the hand away, or put the camera back"
    from visor.perception.rgb_estimator import RGBEstimator
    g = np.array([[x, y, 0.0] for x in (-0.2, 0.0, 0.2) for y in (0.0, 0.15)])
    mm = 1000 * float(np.linalg.norm(RGBEstimator(cam).ray_plane(RGBEstimator(be.cam).project(g), 0.0) - g, axis=1).max())
    if mm < 3:
        return "something is still in the picture"
    if check is not None:
        e = agent.est
        cubes = e.base_to_world(np.asarray(agent.last_obs.cube_pos)) if getattr(agent, "last_obs", None) is not None else np.zeros((0, 3))
        if check.strangers(rgb, cam, q, cubes, e.bins_world, min_px=1000):
            return "something is still on the table"
    be.cam = cam
    agent.est.set_camera(cam)
    be.guard.zone.move_camera(cam, rgb, q)
    print(f"[camera] was moved by {mm:.0f} mm on the table: measured again, going on")
    return ""


def wait_for_scene(be, check, calib_dir: Path):
    """Live window: objects may lie anywhere; ENTER starts only when the arm can reach them all and nothing else is there."""
    import cv2
    from visor.hw.placing import LiveScene
    from visor.hw.scene_check import draw
    title = "VISOR: put cubes and bins anywhere"
    print("A window opens: lay the cubes and bins anywhere, follow the arrows, press ENTER in the window when it says READY.")
    live, t_enter = LiveScene(be, check, calib_dir), None
    try:
        while True:
            s, key = live.now, cv2.waitKey(15)
            if s["error"] is not None:
                raise s["error"]
            if key in (ord("q"), 27):
                sys.exit("Stopped before the start.")
            if key == 13 and live.ready() and t_enter is None:
                t_enter = time.time()
            if t_enter is not None and live.now["t"] > t_enter + 1.0:    # one second for the hand to leave, then a new measurement
                if live.ready(t_enter + 1.0):
                    return live.take()
                t_enter = None
            cv2.imshow(title, draw(be.camera.read().rgb, s["r"], "starting: hands off" if t_enter is not None else s["msg"]))
    finally:
        live.close()
        cv2.destroyAllWindows()
        cv2.waitKey(1)


def follow_camera(be, calib_dir: Path, must: bool = True) -> None:
    """Real arm: the overhead camera's mount may sag a little; measure where it points now from the wood grain."""
    from visor.hw.wood import follow
    if be.world is not None:
        return
    time.sleep(0.5)
    cam, mm, why = follow(Path(calib_dir), be.cam, be.observe_camera()[0])
    if cam is None and not must:                          # the placing window tells the operator
        return
    if cam is None:
        if be.safety is not None:
            be.safety.stop(True, "camera check")
        sys.exit(f"The overhead camera does not look where it was calibrated ({why}). Is the table in view and lit? "
                 "Otherwise aim it again: python scripts/aim_camera.py, then --solve.")
    be.cam, be.cam_shift_mm = cam, mm
    print(f"[camera] {'position not checked: ' + why if why else f'moved {mm:.1f} mm since calibration, corrected'}")


def demo_hand(be, start: float, seconds: float) -> None:
    """Mock rehearsal of an intrusion: a synthetic hand and forearm reach into the overhead picture for a while."""
    from zone_eval import TONES, composite, hand_mask
    read = be.camera.read

    def with_hand():
        f = read()
        t = float(f.t) - start
        if 0 <= t <= seconds:
            rng = np.random.default_rng(7)
            depth = 0.42 * min(1.0, t / 0.8, (seconds - t) / 0.8)          # reaches in, stays, pulls back
            if depth > 0.04:
                m, _, _ = hand_mask(f.rgb.shape, rng, "right", depth, 1.0)
                f.rgb = composite(f.rgb, m, TONES["medium"], rng)
        return f
    be.camera.read = with_hand


def serve_app(cfg_path: str, bus, safety, cfg: dict | None = None, port: int = 8765):
    """Mission Control on this run's telemetry. The app can only watch and E-STOP."""
    import uvicorn
    from visor.app.external import ExternalGateway
    from visor.app.server import ROOT, create_app, pick_checkpoint
    cfg = cfg or load_config(cfg_path)
    gw = ExternalGateway(cfg, pick_checkpoint(cfg), ROOT, bus, safety)
    server = uvicorn.Server(uvicorn.Config(create_app(cfg_path, gateway=gw, camera_mode=cfg.get("camera_mode")), host="127.0.0.1", port=port,
                                           log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    print(f"[run_real] Mission Control at http://127.0.0.1:{port}/")
    return gw


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--shadow", action="store_true", help="planner on real observations, arm does not move")
    g.add_argument("--real", action="store_true", help="drive the arm (through the safety layer)")
    ap.add_argument("--slow", action="store_true", help="30 %% speed (required until unlocked)")
    ap.add_argument("--backend", choices=["real", "mock"], default="real")
    ap.add_argument("--mock_seed", type=int, default=0, help="Mock rig gap seed (must match calib/mock)")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--mode", default="full", choices=["full", "scripted"])
    ap.add_argument("--seed", type=int, default=940000, help="layout template seed (real protocol range 940000+)")
    ap.add_argument("--wrist_fault", type=float, default=None, metavar="S", help="Mock only: unplug the wrist camera after S seconds of an episode (0 = from the start)")
    ap.add_argument("--shadow_steps", type=int, default=12)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--any-layout", dest="any_layout", action="store_true", help="real arm: cubes and bins lie anywhere; a live window checks them")
    ap.add_argument("--app", action="store_true")
    ap.add_argument("--port", type=int, default=8765, help="port of Mission Control with --app")
    ap.add_argument("--demo-hand", dest="demo_hand", type=float, nargs=2, default=None, metavar=("START", "SECONDS"),
                    help="Mock only: a synthetic hand reaches into the overhead picture (exercises the exclusion zone)")
    ap.add_argument("--profile", choices=["demo", "medium", "trial"], default=None, help="venue speed profile (default: config safety.profile)")
    ap.add_argument("--no-guard", dest="no_guard", action="store_true", help="without the v5 stop devices / zone / force supervisor (not recommended)")
    add_mode_arg(ap)
    a = ap.parse_args()
    cfg = apply_mode(load_config(a.config), a.camera_mode)
    pack, cfg, wm, fallback = load_mode(cfg, models=a.mode == "full")      # refuses models of the other camera mode
    print(f"[run_real] camera mode {pack.mode}, models: {pack.name}")
    P = paths(cfg)
    if a.any_layout and a.backend != "real":
        sys.exit("--any-layout needs the real camera.")
    hw = cfg.get("hw", {})
    calib_dir = Path(hw.get("calib_dir", "calib")) / ("mock" if a.backend == "mock" else "")

    # ---- gating before anything connects
    if a.real and not a.slow:
        u = read_unlock(calib_dir)
        if not u.get("unlocked"):
            sys.exit(f"Normal speed is locked: {u.get('clean_slow_episodes', 0)}/{UNLOCK_N} consecutive clean slow "
                     f"episodes in {unlock_file(calib_dir)}. Run with --real --slow first.")
    if a.backend == "real":
        if a.shadow:
            confirm("SHADOW", "Shadow mode: the arm stays torque-OFF; only the camera and joint encoders are read.")
        else:
            confirm("MOVE", f"The arm WILL MOVE ({'slow 30 %' if a.slow else 'normal'} speed) through the safety layer."
                    "\nCheck: workspace clear of people, power switch (e-stop) within reach, cubes and bins placed "
                    "per the layout template, camera fixed and calibrated.")
    else:
        print(f"[run_real] backend=mock: Mock hardware with hidden gaps (seed {a.mock_seed}); nothing physical moves.")

    from visor.planning.mpc import VisorAgent
    from visor.hw.camera_guard import camera_down, describe, sample_real
    from visor.sim.randomize import sample_scene
    from visor.sim.scene import make_reach_check
    from visor.telemetry.agent_bridge import TelemetryBridge
    from visor.telemetry.bus import Bus, Recorder
    from visor.control.primitives import PARK_Q

    be, calib_dir = build_backend(a, cfg)
    if a.demo_hand:
        if be.world is None:
            sys.exit("--demo-hand is for the Mock rig only.")
        demo_hand(be, *a.demo_hand)
    bus = Bus()
    gw = serve_app(a.config, bus, be.safety, cfg, a.port) if a.app else None
    tag = "shadow" if a.shadow else ("slow" if a.slow else "normal")
    run_id = time.strftime("%Y%m%d_%H%M%S") + f"_{a.backend}_{tag}"
    if gw is not None:
        gw.push_status(drive=tag)                  # the app's big state indicator: SHADOW / SLOW / REAL (MOCK on Mock)
    results, check = [], None
    try:
        guard = None
        if a.real:
            be.safety.connect()                       # torque on (after the typed confirmation)
            if not a.no_guard:                        # v5: stop devices, exclusion zone, force supervisor, speed profile
                from visor.safety.guard import from_config, start_terminal_keys
                guard = from_config(be, cfg, calib_dir, a.profile, on_event=lambda e: print(f"[safety] {e}"))
                start_terminal_keys(guard)
                if gw is not None:
                    gw.guard = guard
                    gw.push_status(drive=tag, profile=guard.profile.name)
                print(f"[run_real] safety: profile {guard.profile.name} ({guard.profile.max_speed} rad/s), stop devices "
                      f"{guard.stop.status}, zone {'on' if guard.zone else 'off'}, force supervisor "
                      f"{'on' if guard.force else ('off (config safety.force.enabled: false)' if not ((cfg.get('safety') or {}).get('force') or {}).get('enabled', True) else 'OFF (no force_baseline.json: run scripts/preflight.py --force-calibrate)')}; "
                      "Space/Esc = stop, C = confirm a clear zone")
        agent_be = ShadowBackend(be) if a.shadow else be
        down = camera_down(cfg.get("hw", {}), a.backend == "real")      # camera hangs down: nothing close to the base
        for ep in range(a.episodes):
            seed = a.seed + ep
            chk = be.world.scene if be.world is not None else None
            scfg = sample_real(seed, "standard") if down else sample_scene(seed, "standard", make_reach_check(chk) if chk is not None else None)
            if a.any_layout:
                from visor.hw.placing import with_layout
                from visor.hw.scene_check import SceneCheck
                check = check or SceneCheck.load(calib_dir, be.fixed_base, REST_Q)
                r = wait_for_scene(be, check, calib_dir)
                scfg = with_layout(scfg, r)
            elif a.backend == "real":
                print(f"\nEpisode {ep}: place cubes/bins per layout template seed {seed} "
                      f"(docs/print/layout_templates.pdf).\n{describe(scfg)}")
                input("Press Enter when the scene is set and nobody is in the workspace...")
            if not a.any_layout:
                follow_camera(be, calib_dir)
            if getattr(be, "guard", None) is not None:   # the zone re-learns the empty workspace of this new scene
                if be.world is not None:
                    be.reset_episode(scfg, PARK_Q)          # Mock: the scene the operator has just laid out
                if be.world is None and be.guard.zone is not None:
                    be.guard.zone.est.set_camera(be.cam)    # position and crop as measured just now
                be.guard.new_scene(be.observe_camera()[0], be.joints())
            agent = VisorAgent(agent_be, cfg, wm, mode=a.mode, seed=seed)
            agent.fallback = fallback
            if be.world is None and guard is not None:
                guard.relocate = lambda ag=agent: relocate(be, ag, check, calib_dir)
            base_file = calib_dir / "base_pose.json"
            if base_file.exists() and a.shadow:          # arm cannot move in shadow; moving runs wiggle-calibrate
                agent.base_override = json.loads(base_file.read_text())["base"]
            if a.shadow:
                agent.pc = dict(agent.pc, max_plan_steps=a.shadow_steps)
            rec = Recorder(bus, run_id, root=str(Path("logs")))
            bus.set_header(source=("mock" if a.backend == "mock" else "real"), run_id=run_id, episode_id=ep)
            bridge = TelemetryBridge(agent, bus).attach()
            bridge.marker("episode_start", f"{a.backend} {tag} seed {seed}")
            if gw:
                gw.begin(f"{run_id}_{ep}", "mock" if a.backend == "mock" else "real", seed, a.mode, "standard")
            t0 = time.time()
            s = agent.run_episode(scfg, episode_id=ep)
            rec.close()
            if gw:
                gw.end(s)
            safety_counts = dict(be.safety.counts) if be.safety is not None else {}
            row = dict(episode=ep, seed=seed, tag=tag, backend=a.backend, success=bool(s["success"]),
                       cubes_correct=int(s["cubes_correct"]), wall_s=round(time.time() - t0, 1),
                       plan_steps=s["plan_steps"], latency_mean_ms=round(s["latency_mean_ms"], 1),
                       safety={k: int(v) for k, v in safety_counts.items() if v},
                       calib=s.get("calib", {}).get("source", "wiggle"), camera_mode=s["camera_mode"], fallback=s["fallback"],
                       profile=guard.profile.name if guard else None, guard=dict(guard.counts) if guard else None,
                       twin=s.get("twin"), collision_steps=s.get("collision_steps"))
            if a.shadow:
                row.update(shadow_commands=agent_be.n_cmds,
                           arm_moved_rad=float(np.max(np.abs(be.joints() - PARK_Q))) if be.world is not None else None)
            if a.real and a.slow:
                u = record_slow_episode(calib_dir, s, safety_counts)
                row["unlock"] = f"{u['clean_slow_episodes']}/{UNLOCK_N}" + (" UNLOCKED" if u["unlocked"] else "")
            results.append(row)
            print("[run_real]", json.dumps(row))
    finally:
        if be.safety is not None:
            be.safety.stop(True, "run_real exit")     # hold + torque off through the safety layer
        if be.world is None:                          # free the serial port and the cameras for the next program
            for c in (be.robot, be.camera, be.wrist):
                try:
                    c.disconnect()
                except Exception:
                    pass
        if getattr(be, "guard", None) is not None:
            be.guard.close()
        out = P["results"] / "real" / f"{run_id}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dict(run_id=run_id, args=vars(a), episodes=results), indent=1, default=str))
        print(f"[run_real] wrote {out}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:                         # Ctrl+C: the arm is limp already (finally above); do not wait for
        print("\n[run_real] stopped with Ctrl+C")     # the planner's helper thread, it would keep the program open
        sys.stdout.flush()
        os._exit(130)
