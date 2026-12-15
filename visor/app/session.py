"""Mission Control sessions: run one episode at a time on a background thread, publishing telemetry.

Sources: ``sim`` (pure twin), ``mock`` (Mock hardware through the real code path, hidden sim-to-real gaps),
``shadow`` (planner on camera observations, commands only to the twin, arm holds — see scripts/run_real.py),
``real`` (only via scripts/run_real.py --real: never started from the UI without the typed confirmation there),
``replay`` (re-publish a recorded run).
Pause / single-step / speed / e-stop act inside the agent's control-step callback, so they work identically on every
backend.
"""
from __future__ import annotations

import threading
import time
import traceback
from pathlib import Path

import numpy as np

from visor.telemetry import schema as S
from visor.telemetry.bus import Bus, Recorder


class Stopped(Exception):
    pass


class Session:
    def __init__(self, bus: Bus, cfg: dict, wm_path: str | None, root: Path):
        self.bus = bus
        self.cfg = cfg
        self.wm_path = wm_path
        self.root = root
        self.thread: threading.Thread | None = None
        self.paused = threading.Event()
        self.stop_flag = threading.Event()
        self.step_once = False
        self.speed = 1.0
        self.realtime = True
        self.status = dict(state="idle", source="sim", condition="combined", seed=None, mode="full", run_id="",
                           episode=None, message="")
        self.agent = None
        self.backend = None
        self._wm = None
        self._scene = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ helpers
    def wm(self):
        if self._wm is None and self.wm_path and Path(self.wm_path).exists():
            from visor.models.ensemble import WorldModelEnsemble
            self._wm = WorldModelEnsemble.load(self.wm_path)
        return self._wm

    def scene(self):
        if self._scene is None:
            from visor.sim.scene import Scene
            self._scene = Scene()
        return self._scene

    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    # ------------------------------------------------------------------ control
    def start(self, source="sim", condition="combined", seed=None, mode="full", speed=1.0, run_id=None,
              replay_run=None, gaps_level=1.0) -> dict:
        if self.running():
            return dict(ok=False, error="a session is already running (stop it first)")
        if source == "real":
            return dict(ok=False, error="real-arm execution starts only from scripts/run_real.py --real "
                                        "(typed confirmation + safety checks); use 'shadow' or 'mock' here")
        seed = int(seed) if seed not in (None, "", "random") else int(time.time()) % 10000 + 600000
        run_id = run_id or time.strftime("app_%Y%m%d_%H%M%S") + f"_{source}"
        self.stop_flag.clear()
        self.paused.clear()
        self.step_once = False
        self.speed = float(speed)
        self.status.update(state="starting", source=source, condition=condition, seed=seed, mode=mode, run_id=run_id,
                           episode=None, message="")
        target = self._run_replay if source == "replay" else self._run_episode
        args = (replay_run,) if source == "replay" else (source, condition, seed, mode, run_id, gaps_level)
        self.thread = threading.Thread(target=target, args=args, daemon=True, name="visor-session")
        self.thread.start()
        return dict(ok=True, run_id=run_id, seed=seed)

    def pause(self) -> None:
        self.paused.set()
        self.status["state"] = "paused"

    def resume(self) -> None:
        self.step_once = False
        self.paused.clear()
        self.status["state"] = "running"

    def single_step(self) -> None:
        """Run until the next decision, then pause."""
        self.step_once = True
        self.paused.clear()
        self.status["state"] = "stepping"

    def stop(self) -> None:
        self.stop_flag.set()
        self.paused.clear()

    def estop(self, source: str = "app") -> None:
        """Software e-stop: safety layer controlled stop + torque off (hardware paths), session halted."""
        ag, be = self.agent, self.backend
        if be is not None and getattr(be, "safety", None) is not None:
            be.safety.estop(source)
        if ag is not None:
            ag.safety.estop = True
            ag.safety.counts["estop"] = ag.safety.counts.get("estop", 0) + 1
        self.bus.publish(S.Marker(kind="estop", label=source, t=be.time if be is not None else 0.0))
        self.bus.publish(S.SafetyEvent(kind="estop", severity="stop", detail=source, t=be.time if be is not None else 0.0))
        self.stop()
        self.status.update(state="estopped", message=f"E-STOP ({source})")

    # ------------------------------------------------------------------ loops
    def _gate(self, agent) -> None:
        """Called every control step: pacing, pause, stop."""
        if self.stop_flag.is_set():
            raise Stopped()
        while self.paused.is_set():
            time.sleep(0.03)
            if self.stop_flag.is_set():
                raise Stopped()
        if self.realtime and self.speed > 0:
            be = agent.sc
            now = time.perf_counter()
            if self._t_wall0 is None:
                self._t_wall0, self._t_sim0 = now, be.time
            target = self._t_wall0 + (be.time - self._t_sim0) / self.speed
            if target > now:
                time.sleep(min(0.2, target - now))
            elif now - target > 0.5:        # fell behind (planning): re-anchor instead of racing
                self._t_wall0, self._t_sim0 = now, be.time

    def _run_episode(self, source, condition, seed, mode, run_id, gaps_level) -> None:
        from visor.planning.mpc import VisorAgent
        from visor.sim.randomize import sample_scene
        from visor.sim.scene import make_reach_check
        from visor.telemetry.agent_bridge import TelemetryBridge
        rec = None
        try:
            self.bus.set_header(source=source, run_id=run_id, episode_id=0)
            rec = Recorder(self.bus, run_id, root=str(self.root / "logs"))
            wm = self.wm() if mode == "full" else None
            if mode == "full" and wm is None:
                raise RuntimeError("no world-model checkpoint found; train first (scripts/train.py)")
            if wm is not None:
                self.bus.set_header(checkpoint_id=wm.checkpoint_id)
            if source == "sim":
                be = self.scene()
                scene_for_check = be
            else:   # mock (and shadow on the mock world)
                from visor.hw.factory import make_mock_backend
                from visor.hw.mock_world import Gaps
                gaps = Gaps.random(np.random.default_rng(seed), level=float(gaps_level))
                be = make_mock_backend(gaps, seed=seed, with_depth=True)
                be.safety.on_event = lambda e: self.bus.publish(S.SafetyEvent(kind=e.kind, severity=e.severity,
                                                                              joint=e.joint, value=e.value,
                                                                              limit=e.limit, detail=e.detail, t=e.t))
                scene_for_check = be.world.scene
            scfg = sample_scene(seed, condition, make_reach_check(scene_for_check))
            agent = VisorAgent(be, self.cfg, wm, mode=mode, seed=seed + 17)
            self.agent, self.backend = agent, agent.sc
            bridge = TelemetryBridge(agent, self.bus).attach()
            self._t_wall0 = None
            prev_plan = agent.on_plan

            def on_plan(ag, r):
                prev_plan(ag, r)
                self.status["step"] = r.step
                if self.step_once:
                    self.step_once = False
                    self.pause()
            agent.on_plan = on_plan
            prev_ctrl = agent.on_control_step

            def on_ctrl(ag):
                prev_ctrl(ag)
                self._gate(ag)
            agent.on_control_step = on_ctrl
            self.status.update(state="running", episode=dict(seed=seed, condition=condition, mode=mode))
            bridge.marker("episode_start", f"{source} {condition} seed {seed} {mode}")
            summ = agent.run_episode(scfg, episode_id=0)
            bridge.marker("episode_end", "success" if summ["success"] else f"{summ['cubes_correct']}/3 sorted")
            self.bus.publish(S.EpisodeSummary(t=agent.sc.time, seed=seed, condition=condition, mode=mode,
                                              success=bool(summ["success"]), cubes_correct=int(summ["cubes_correct"]),
                                              time_s=float(summ["sim_time_s"]), retries=int(summ["retries"]),
                                              surprises=int(summ["surprises"]), stalls=int(summ.get("stalls", 0)),
                                              estops=int(summ["estops"]), latency_mean_ms=float(summ["latency_mean_ms"]),
                                              latency_p95_ms=float(summ["latency_p95_ms"]),
                                              extra=dict(calib=summ.get("calib", {}))))
            self.status.update(state="done", message=f"{'SUCCESS' if summ['success'] else 'FAILED'}: "
                                                     f"{summ['cubes_correct']}/3 sorted in {summ['sim_time_s']:.0f} s")
        except Stopped:
            if self.status["state"] != "estopped":
                self.status.update(state="stopped", message="stopped by operator")
        except Exception as e:  # keep the app alive; show the error
            traceback.print_exc()
            self.status.update(state="error", message=repr(e))
        finally:
            if rec is not None:
                rec.close()

    def _run_replay(self, run: str) -> None:
        from visor.telemetry.replay import Replay
        try:
            rp = Replay(self.root / "logs" / run)
            self.status.update(state="running", message=f"replaying {run} ({len(rp)} messages)")
            for m in rp.messages:
                if self.stop_flag.is_set():
                    break
                while self.paused.is_set() and not self.stop_flag.is_set():
                    time.sleep(0.03)
                m.source = "replay"
                self.bus.publish(m)
                if isinstance(m, S.JointState):
                    time.sleep(0.05 / max(self.speed, 0.05))
            self.status.update(state="done", message=f"replay of {run} finished")
        except Exception as e:
            traceback.print_exc()
            self.status.update(state="error", message=repr(e))
