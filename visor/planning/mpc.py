"""VISOR closed loop (v3: fused world model, one observation per decision, pipelined planning, expert proposals):
observe -> generate candidates -> predict with the world model -> score
-> (CEM refine) -> execute 8 of 16 steps -> compare prediction vs reality (surprise) -> replan.

Modes
  full      world-model scoring + surprise replanning + uncertainty penalty (the VISOR system)
  random    prediction-disabled baseline: same candidate generator, picks a random candidate
  scripted  detector + analytic IK + hand-written rules (no world model), extra baseline
"""
from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

import mujoco
import numpy as np

from visor.control.primitives import HOVER_Z, JAW_OPEN, PARK_Q, ChunkBuilder
from visor.control.safety import SafetyFilter
from visor.data.dataset import CUBE_DIM, ROBOT_DIM, state_ext, state_wrist, state_from_obs
from visor.perception.state_estimator import StateEstimator
from visor.perception.wiggle_calib import run_wiggle
from visor.planning.candidates import Candidate, CandidateGenerator
from visor.planning import nudge
from visor.planning.explain import explain
from visor.planning.scorer import progress, score
from visor.perception.state_estimator import Observation
from visor.cameras import mode_of
from visor.perception.wrist_health import StreamHealth
from visor.profile import V4
from visor.robot_spec import SPEC
from visor.sim.randomize import NOMINAL_BASE, SceneConfig
from visor.sim.scene import Scene
from visor.hw.backend import SimBackend, StreamSimBackend

ROOT = Path(__file__).resolve().parents[2]


def load_surprise_threshold(default: float = 0.02, path: str | None = None) -> float:
    """Surprise threshold (m): explicit file, else results/v3, else the frozen v1 value."""
    cands = [Path(path)] if path else [ROOT / "results" / "v3" / "surprise_threshold.json",
                                       ROOT / "results" / "v1" / "surprise_threshold.json"]
    for p in cands:
        if p.exists():
            return float(json.loads(p.read_text())["threshold_m"])
    return default


@dataclass
class StepRecord:
    """Everything the visualiser needs about one planning step."""
    step: int
    obs: object
    cands: list
    scores: dict | None
    chosen: Candidate
    pred_state8: np.ndarray | None
    pred_state16: np.ndarray | None
    top: list = field(default_factory=list)       # [(candidate, score, pred_state16)] best first
    surprise: float = 0.0
    surprise_flag: bool = False
    latency_ms: float = 0.0
    phase: str = ""
    pipelined: bool = False                       # the decision was planned ahead while the previous chunk executed
    pause_ms: float = 0.0                         # wall time between the end of the previous chunk and this one


def make_estimator(backend):
    """RealEstimator everywhere: identical to the v1 depth estimator when the camera gives depth (sim, Mock), RGB-only
    silhouette fitting otherwise (real USB camera). On real hardware the colour calibration (calib/colors.yaml) is used."""
    from visor.perception.real_estimator import RealEstimator
    colors = None
    if V4 and SPEC.name == "so101" and not getattr(backend, "use_depth", True):
        from visor.perception.rgb_estimator import RGBEstimator       # v4: colour pictures only, like the real webcam
        return RGBEstimator(backend.camera_params(), NOMINAL_BASE, ik=backend.ik)
    if getattr(backend, "source", "sim") == "real":
        import yaml
        p = Path("calib/colors.yaml")
        if p.exists():
            colors = yaml.safe_load(p.read_text(encoding="utf-8")).get("colors")
    return RealEstimator(backend.camera_params(), NOMINAL_BASE, colors=colors)


class VisorAgent:
    def __init__(self, scene, cfg: dict, wm=None, mode: str = "full", logger=None,
                 use_surprise: bool = True, use_uncertainty: bool = True, gt_state: bool = False,
                 seed: int = 0, nominal_base: bool = False):
        """``scene``: a :class:`Scene` (pure sim, wrapped in a SimBackend) or any backend from :mod:`visor.hw.backend`
        (Mock hardware, real SO-101) — the agent code is identical for all of them."""
        from visor.hw.backend import HardwareBackend, StreamHardwareBackend
        if isinstance(scene, HardwareBackend) and cfg["planner"].get("early_look", False) and \
                (cfg.get("upgrades") or {}).get("early_look_hw", False):
            scene = StreamHardwareBackend(scene)          # v5 Stage 2: early looks on the Mock / real arm too
        self.early = bool(cfg["planner"].get("early_look", False)) and (isinstance(scene, Scene)
                                                                       or hasattr(scene, "look_early"))
        if isinstance(scene, Scene):
            self.sc = StreamSimBackend(scene) if self.early else SimBackend(scene)
        else:
            self.sc = scene
        from visor.hw.backend import HardwareBackend
        self.cfg = cfg
        self.sc.use_depth = bool((cfg.get("perception") or {}).get("depth", True))
        if V4 and self.sc.use_depth and getattr(self.sc, "scene", None) is not None:
            self.sc.scene.want_depth = True
        self.camera_mode = mode_of(cfg)
        if self.camera_mode == "overhead_wrist" and (not hasattr(self.sc, "observe_wrist")
                                                     or (isinstance(getattr(self.sc, "inner", self.sc), HardwareBackend) and self.sc.wrist is None)):
            raise ValueError("overhead_wrist needs a backend with a wrist camera")
        self.wrist = None             # wrist perception (overhead_wrist): created per episode
        self.wrist_frame = None
        self.health = StreamHealth(float((cfg.get("perception") or {}).get("wrist_stale_ms", 500)) / 1000)
        hb = (cfg.get("perception") or {}).get("wrist_deadline_ms")      # v5 Stage 3: heartbeat with a deadline
        self.hb_deadline = float(hb) / 1000 if hb else None
        self.fallback = None          # (cfg, world model) of overhead_only, used when the wrist camera fails
        self.fallback_info = None
        self.on_event = None          # callback(agent, kind, dict): mode_fallback, release_gate, grasp_check...
        self.events: list = []
        wm = self._fuse(wm, cfg)
        self.wm = wm
        self.mode = mode
        self.logger = logger
        self.use_surprise = use_surprise and mode == "full"
        self.use_uncertainty = use_uncertainty
        self.gt_state = gt_state
        self.nominal_base = nominal_base
        self.rng = np.random.default_rng(seed)
        pc = cfg["planner"]
        self.pc = pc
        self.builder = ChunkBuilder(self.sc.ik, H=cfg["model"]["horizon"], vmax=cfg["control"].get("chunk_vmax", 1.6))
        self.gen = CandidateGenerator(self.builder, n=pc["n_candidates"])
        self.safety = SafetyFilter(self.sc.ik, max_joint_speed=cfg["control"]["max_joint_speed"],
                                   min_tip_z=cfg["control"]["min_tip_z"], workspace=cfg["control"]["workspace"],
                                   max_joint_accel=cfg["control"].get("max_joint_accel"))
        self.on_control_step = None   # callback(agent) after every control step
        self.on_start = None          # callback(agent, best, info, obs, StepRecord) before the chosen chunk executes
        self.on_plan = None           # callback(agent, StepRecord) after every decision
        self.on_decided = None        # callback(agent, StepRecord) right after a decision, before its chunk executes (must return at once)
        self.on_final = None          # callback(agent, obs) after the last look of an episode (display only)
        self.perturb = None           # dict(step=..) to displace a cube mid-grasp (demo)
        self.max_looks = 12           # fold-away looks per episode (0: nothing executes, so folding away is pointless)
        self.base_override = None     # real rig: base pose (world x, y, yaw) from calib/base_pose.json (skips the wiggle)
        self.disturber = None         # Stage 8: visor.sim.disturb.Disturber acting on the simulated world
        self.n_obs = 0
        self.bins_moved = 0
        self.recorder = None          # on-policy data recording (DAgger-style data aggregation)
        self.on_decision = None  # optional callback(agent, best, info, obs, g) before a chunk executes
        self.explore_eps = 0.0        # data collection only: execute a random candidate with this probability
        up = cfg.get("upgrades", {}) or {}
        self.nudge_on = bool(up.get("nudge", False)) and mode == "full"
        self.touch_veto = float(up.get("touch_veto_prob", 0.6))
        self._load_side_models(cfg)
        from visor.control.ik import IKSolver   # upgrade J: precomputed top-down IK table (latency)
        IKSolver.enable_table(bool(up.get("ik_table", False)))
        self.value, self.value_w = None, float(up.get("value_weight", 1.0))
        if up.get("value", False):        # upgrade B: learned value of the predicted +16 state
            from visor.models.value_head import ValueHead
            self.value = ValueHead.load(up.get("value_ckpt", "checkpoints/v3/value.pt"))
        from visor.planning.stall import StallDetector
        self.stall = StallDetector(active=bool(up.get("stall", False)))
        self.expert_w = float(up.get("expert_weight", 0.0))
        self.expert_on = mode == "scripted" or bool(up.get("expert_proposals", False))     # P1
        self.stall.cube_steps = int(up.get("stall_cube_steps", 15))
        self.relax = float(up.get("stall_contact_relax", 0.2))
        self.unjam_on = bool(up.get("unjam", True))
        self.no_early = tuple(k for k in ("grasp", "release") if k not in (cfg["planner"].get("early_after") or []))
        self.pipeline = bool(up.get("pipeline", False)) and mode == "full" and not self.early
        # v5 (Stage 2): with early looks on, still plan ahead during the chunks after which no early look is taken
        # (grasp, release): the fresh look then only checks the decision planned ahead instead of planning from scratch
        self.pipe_fresh = bool(up.get("pipeline_fresh", False)) and mode == "full" and self.early
        self.surprise_fresh_once = bool(up.get("surprise_fresh_once", False))
        self._cam_ms = 0.0            # camera capture time of the current decision (sim/Mock render; real: frame copy)
        self.realtime = False         # True in the live runtime: plan ahead on a thread while the chunk executes
        self._pool: ThreadPoolExecutor | None = None
        # physical arm (v5.1): its slower speed profiles stretch a move over more control steps, and nothing waits for a
        # simulation. The look therefore begins with the same part of the path left as in the twin (or earlier if look +
        # decision take longer), and the world model checks and plans ahead at every speed, not at full speed only.
        rig = getattr(self.sc, "inner", None)
        self.threaded = bool(getattr(self.sc, "threaded", False)) and rig is not None and getattr(rig, "source", "") == "real"
        self.any_speed = self.threaded and bool(up.get("world_model_any_speed", False))
        self.adaptive_lead = self.threaded and bool(up.get("adaptive_lead", False))
        self.realtime = self.realtime or self.any_speed
        if self.adaptive_lead and "place" not in self.no_early:
            self.no_early += ("place",)       # seen while it still falls, a cube looks unsorted and is picked out again
        ga = (cfg.get("hw") or {}).get("grasp_aim") or {}
        rig = rig if rig is not None else self.sc
        self.regrasp = False
        if ga and isinstance(rig, HardwareBackend) and rig.source == "real":
            self.gen.aim = float(ga.get("across_mm", 0.0)) / 1000
            self.gen.spread = float(ga["spread_mm"]) / 1000 if ga.get("spread_mm") else None
            self.gen.gate = float(ga["gate_mm"]) / 1000 if ga.get("gate_mm") else None
            self.regrasp = bool(ga.get("regrasp", True))
        self._think: list[float] = []     # ms of the last looks + decisions
        self.lead_steps = self.LOOK_AHEAD
        if self.expert_on:
            from visor.data.expert import ScriptedExpert
            self.expert = ScriptedExpert(self.gen, failure_rate=0.0, explore_rate=0.0, rng=self.rng)
            self.expert.recover_from_hover = True

    # ------------------------------------------------------------------ models and camera mode
    @staticmethod
    def _fuse(wm, cfg: dict):
        if wm is not None and cfg.get("planner", {}).get("fused", True) and hasattr(wm, "members") \
                and type(wm).__name__ == "WorldModelEnsemble":
            from visor.models.fused import FusedEnsemble
            wm = getattr(wm, "_fused", None) or FusedEnsemble(wm, threads=int(cfg["planner"].get("wm_threads", 1)))
            wm.ens._fused = wm                # one ONNX session per loaded ensemble
        return wm

    def _load_side_models(self, cfg: dict) -> None:
        """Touch classifier and surprise thresholds that belong to the active model set."""
        up, pack = cfg.get("upgrades", {}) or {}, cfg.get("pack")
        self.touch, self.conformal = None, None
        if up.get("touch", False):
            from visor.perception.touch import TouchSensor
            p = up.get("touch_ckpt", "checkpoints/v3/touch.pt")
            self.touch = TouchSensor.load("checkpoints/frozen/v3/touch.pt" if p == "auto" else p)
        if up.get("conformal", False):       # upgrade E: per-phase conformal surprise thresholds
            from visor.planning.conformal import ConformalThresholds
            self.conformal = ConformalThresholds.load(*([f"{pack}/conformal.json"] if pack else []))
        from visor.planning.event_calibration import EventCalibration
        self.ev_cal = EventCalibration.load(f"{pack}/events.json") if pack else None       # v4: calibrated event probabilities
        self.veto_p = float(self.ev_cal.veto if self.ev_cal is not None and up.get("collision_veto", True) else 1.0)
        raw = up.get("veto_raw_p")          # v5 Stage 3: veto on the raw collision head when no calibration exists
        if self.ev_cal is None and raw and up.get("collision_veto", True):
            from visor.hw.backend import HardwareBackend
            hw = isinstance(getattr(self.sc, "inner", self.sc), HardwareBackend)
            if up.get("veto_scope", "hw") == "all" or hw:
                self.veto_p = float(raw)
        self.veto_cost = float(up.get("veto_cost", 4.0))
        # v5 Stage 3: a reach / descend the collision head calls risky runs at half speed, so a touch of a wall stays light
        self.careful_p = float(up.get("careful_p", 1.0))
        self.n_careful = 0
        self.hold_wait_s = float(up.get("hold_wait_s", 0.0))     # v5: longest wait for the operator during a safety hold
        # v5 Stage 7: Twin Divergence Monitor on the real / Mock arm (an ideal twin replays every command sent)
        self.twin = None
        tw_mm = up.get("twin_surprise_mm")
        self.twin_mm = float(tw_mm) if tw_mm else None
        if up.get("twin_lockstep"):
            from visor.hw.backend import HardwareBackend
            inner = getattr(self.sc, "inner", self.sc)
            if isinstance(inner, HardwareBackend):
                from visor.hw.twin import TwinShadow
                if getattr(inner, "twin", None) is None:
                    inner.twin = TwinShadow()
                self.twin = inner.twin
        self.wrist_net = None
        self.threshold = load_surprise_threshold(path=f"{pack}/surprise_threshold.json" if pack else None)

    def event(self, kind: str, **info) -> None:
        e = dict(kind=kind, t=float(self.sc.time), **info)
        self.events.append(e)
        if self.on_event:
            self.on_event(self, kind, e)

    def _fall_back(self, reason: str, age_s: float | None = None) -> None:
        """The wrist camera is lost: go on with the overhead camera and the models trained for it."""
        self.wrist = self.wrist_frame = None
        age = self.health.age(float(self.sc.time)) if age_s is None else age_s
        self.fallback_info = dict(reason=reason, age_ms=round(1000 * age))
        self.camera_mode = "overhead_only"
        if self.fallback is not None:
            cfg, wm = self.fallback
            self.cfg = dict(cfg, camera_mode="overhead_only")
            self.pc = cfg["planner"]
            if self.mode == "full":
                self.wm = self._fuse(wm, cfg)
            self._load_side_models(cfg)
        self.event("mode_fallback", to="overhead_only", checkpoint=getattr(self.wm, "checkpoint_id", None) if self.wm is not None else None, **self.fallback_info)

    def _look_wrist(self, obs, g) -> None:
        """Take the newest wrist picture; check the stream; let the wrist branch refine ``obs`` (Stage 4)."""
        t_cam = time.perf_counter()
        self.wrist_frame = f = self.sc.observe_wrist()
        self._cam_ms += (time.perf_counter() - t_cam) * 1000
        if not self.health.update(float(self.sc.time), f):
            self._fall_back(self.health.reason)
            return
        if self.wrist is None:
            return
        sp = float(np.linalg.norm(g - self._g_prev[1]) / max(0.05, self.sc.time - self._g_prev[0])) if self._g_prev else 0.0
        self._g_prev = (float(self.sc.time), np.asarray(g, float).copy())
        self.wrist.look(obs, f.rgb, float(self.sc.ctrl[5]), min(sp, 0.5), getattr(self.est, "sigma", None))
        self.est.last_held = int(np.flatnonzero(obs.held)[0]) if obs.held.any() else -1
        for i in np.flatnonzero(obs.cube_visible & (np.asarray(obs.extra.get("age", np.zeros(3))) > 0)):
            self.est.last_cube_world[i] = self.est.base_to_world(obs.cube_pos[i])      # seen only from the wrist: remember it
            self.est.age[i] = 0
        for e in self.wrist.log:
            self.event(e["kind"], **{k: v for k, v in e.items() if k != "kind"})

    def _release_gate(self, best, info: dict, obs, g, prev_best):
        """Let go of a cube only where it will land inside a bin: otherwise choose among re-centred candidates."""
        wf = self.wrist
        q = np.asarray(self.sc.ctrl, float).copy()
        v = wf.gate(best, obs, q)
        if v is None:
            return best, info
        rec = dict(verdict=v["verdict"], clear_mm=v["clear_mm"], bin=v["bin"], cube=v["cube"], wrist=v["seen"])
        if v["verdict"] == "inside" or self._gate_tries >= 4:
            self.event("release_gate", action="open" if v["verdict"] == "inside" else "open anyway", **rec)
            self._gate_tries = 0
            best.why = f"release gate: lands inside, {v['clear_mm']:.0f} mm free" if v["verdict"] == "inside" else "release gate: no better place found"
            return best, info
        self._gate_tries += 1
        h, b = v["cube"], best.bin if best.bin >= 0 else v["bin"]
        b = b if b >= 0 else h
        new, n0 = [], len(info["cands"])
        for kind, k in (("place", 4), ("carry", 4)):
            for t in range(k):
                e = self.rng.normal(0, 0.003, 2) if t else np.zeros(2)
                c = Candidate(kind, h, b, dict(dx=float(e[0] - v["off"][0]), dy=float(e[1] - v["off"][1]), dz=0.0, speed=0.9), source="gate")
                new.append(self.gen.build(c, q, obs))
        ok = []
        for c in new:
            w = wf.gate(c, obs, q)
            ok.append(w is None or w["verdict"] == "inside")
        new = [c for c, o in zip(new, ok) if o]
        if not new:
            new = [self.gen.build(Candidate("lift", h, -1, dict(dz=0.01, speed=1.0), source="gate"), q, obs)]
        for i, c in enumerate(new):
            c.id = n0 + i
        k = 0
        if self.mode == "full" and info.get("scores") is not None:
            pred, sc_ = self._evaluate(new, state_from_obs(obs, g), obs, prev_best)
            k = int(np.argmax(sc_["score"]))
            S = info["scores"]
            S = {a: np.concatenate([S[a], sc_[a]]) for a in S if a != "terms"} | dict(terms={
                t: np.concatenate([S["terms"][t], np.broadcast_to(sc_["terms"].get(t, 0.0), len(new))]) for t in S["terms"]})
            info = dict(info, scores=S, pred8=pred["state8"][k], pred16=pred["state16"][k])
            info["top"] = [(new[k], float(sc_["score"][k]), pred["state16"][k], pred["state8"][k])] + list(info["top"])[:4]
        info = dict(info, cands=info["cands"] + new)
        new[k].why = f"release gate: would land {v['verdict']} ({v['clear_mm']:.0f} mm), re-centred"
        self.event("release_gate", action=new[k].kind, **rec)
        return new[k], info

    # ------------------------------------------------------------------ perception
    def observe(self, fresh: bool = False):
        sc = self.sc
        q = sc.joints()
        g = sc.ik.fk(q[:5])[0]
        if self.gt_state:
            from visor.data.expert import gt_observation
            return gt_observation(sc.scene), g
        t_cam = time.perf_counter()
        rgb, depth = sc.observe_camera()  # always a fresh camera frame (``fresh`` kept for logging clarity)
        self._cam_ms += (time.perf_counter() - t_cam) * 1000
        self.n_obs += 1
        if (fresh or self.n_obs % 5 == 0) and hasattr(self.est, "track_bins"):
            moved = self.est.track_bins(rgb, depth)   # a bin moved by someone: accepted only from a complete view
            if moved:
                self.bins_moved += len(moved)
                self.safety.set_bins(self.est.world_to_base(np.c_[self.est.bins_world, np.zeros(3)])[:, :2])
        touch = None
        if self.touch is not None:
            rs = sc.robot_state() if hasattr(sc, "robot_state") else None
            if rs is not None:
                touch = self.touch.probs(rs.q[5], sc.ctrl[5], rs.qd[5], rs.load[5], g[2])
        obs = self.est.observe(rgb, depth, q, sc.ctrl[5], g, touch=touch, touch_veto=self.touch_veto)
        if self.camera_mode == "overhead_wrist":
            self._look_wrist(obs, g)
        self.last_obs = obs
        return obs, g

    LOOK_AHEAD = 2          # control steps of the running chunk that are still to come when the next look is taken

    def set_lead(self, t_obs: float = 0.0, t_plan: float = 0.0) -> None:
        """Real arm: how many control steps of the next chunk are still to come when the look at its end is taken."""
        if not self.adaptive_lead:
            return
        if t_obs + t_plan > 0:
            self._think = (self._think + [t_obs + t_plan])[-8:]
        s = self._speed_scale() * (0.9 if self._speed_scale() < 0.999 else 1.0)
        need = int(np.ceil((max(self._think[-4:]) if self._think else 0.0) / 50.0))
        same = int(round(self.LOOK_AHEAD / s))                       # as far along the path as in the simulation
        most = max(self.LOOK_AHEAD, int(self.pc["execute_steps"] / s) // 2)
        self.lead_steps = self.sc.LAG = int(np.clip(max(same, need), self.LOOK_AHEAD, most))

    def observe_ahead(self):
        """Look while the last 100 ms of the chunk still execute, then move the robot state forward by the commands
        that are already on their way. Look + decision fit into those 100 ms, so the arm does not stop between chunks,
        and still every decision is based on a real look."""
        twin = self.twin.snap() if self.twin is not None and self.threaded else None
        snap = self.sc.look_early()
        try:
            obs, g = self.observe()
        finally:
            self.sc.look_done()
        self._look = (obs, g, twin)                    # as seen, for the comparison with the twin
        dq = self.sc.ctrl - snap
        if np.abs(dq).max() < 1e-6:
            return obs, g
        q = np.asarray(obs.joints, float) + dq
        g2 = self.sc.ik.fk(q[:5])[0]
        pos = obs.cube_pos.copy()
        pos[obs.held] += g2 - g                        # a held cube travels with the gripper
        obs = replace(obs, joints=q, cube_pos=pos)
        self.last_obs = obs
        return obs, g2

    def _guard(self):
        """The safety guard of the hardware / Mock backend, if one is attached."""
        return getattr(getattr(self.sc, "inner", self.sc), "guard", None)

    def _wait_hold(self) -> bool:
        """v5: while the guard holds the arm (hand in the zone, force), wait instead of planning moves nobody executes.
        True if there was a hold; the caller then starts again from a fresh look. The hold itself ends only the way the
        guard allows it (1 s clear + the operator's confirmation)."""
        guard = self._guard()
        if self.hold_wait_s <= 0 or guard is None or not guard.holding:
            return False
        t0, jaw = float(self.sc.time), float(self.sc.ctrl[5])
        self.event("safety_wait", causes=sorted(guard.holding))
        while guard.holding and guard.safety.state == "hold" and self.sc.time - t0 < self.hold_wait_s:
            self._exec(np.repeat(np.asarray(self.sc.ctrl, float)[None], 4, 0))
            self.observe()                                   # the zone monitor needs pictures to see that it is clear
        self.event("safety_resume" if not guard.holding else "safety_wait_timeout", waited_s=round(float(self.sc.time) - t0, 1))
        q = np.asarray(self.sc.joints(), float).copy()
        q[5] = jaw                                           # same jaw command as before: a carried cube is gripped again
        self.sc.ctrl = q
        return True

    def _speed_scale(self) -> float:
        """Hardware slow mode (RealSafety.slow): < 1. Chunks are then time-stretched instead of being clamped."""
        sf = getattr(self.sc, "safety", None)
        v = getattr(sf, "speed_scale", 1.0) if sf is not None else 1.0
        return float(v() if callable(v) else v)

    def _exec(self, targets: np.ndarray) -> list[str]:
        events = []
        s = self._speed_scale() * (0.9 if self._speed_scale() < 0.999 else 1.0)  # margin under the cap
        if s < 0.999 and len(targets):
            # slow mode: same path, 1/s more control steps (the safety layer's velocity cap is never the limiter)
            full = np.concatenate([np.asarray(self.sc.ctrl, float)[None], np.asarray(targets, float)], 0)
            tt = np.arange(1, int(np.ceil(len(targets) / s)) + 1) * s
            tt = np.minimum(tt, len(targets))
            targets = np.stack([np.array([np.interp(t, np.arange(len(full)), full[:, j]) for j in range(6)])
                                for t in tt])
        for t in targets:
            safe, ev = self.safety.filter(self.sc.ctrl, t)
            events += ev
            if self.recorder is not None:
                self.recorder.before(self if getattr(self.recorder, "real", False) else self.sc.scene)
            info = self.sc.step(safe)
            if self.recorder is not None:
                self.recorder.after(safe, info)
            self.ctrl_steps += 1
            if self.hb_deadline is not None and self.camera_mode == "overhead_wrist" and hasattr(self.sc, "wrist_heartbeat"):
                age = self.sc.wrist_heartbeat()          # every control step: no waiting for the next look
                if age is not None and age > self.hb_deadline:
                    self._fall_back(f"no new wrist picture for {1000 * age:.0f} ms (heartbeat)", age)
            if self.perturb is not None:
                self._maybe_perturb()
            if self.disturber is not None and self.sc.scene is not None:
                self.disturber.on_step(self.sc.scene)
            if self.on_control_step:
                self.on_control_step(self)
        return events

    def _maybe_perturb(self) -> None:
        """Demo: when the gripper is descending onto a cube, push that cube 4 cm away."""
        p = self.perturb
        if p.get("done") or self.sc.scene is None:
            return
        sc = self.sc.scene
        g = sc.grasp_pos()
        cp = sc.cube_pos()
        d = np.linalg.norm(cp[:, :2] - g[:2], axis=1)
        i = int(np.argmin(d))
        if d[i] < 0.012 and g[2] < 0.045 and not sc.held()[i] and sc.ctrl[5] > 0.3:
            ang = self.rng.uniform(0, 2 * math.pi)
            a = sc.cube_qadr[i]
            new = cp[i, :2] + 0.045 * np.array([math.cos(ang), math.sin(ang)])
            sc.d.qpos[a:a + 2] = new
            sc.d.qvel[sc.cube_dadr[i]:sc.cube_dadr[i] + 6] = 0
            mujoco.mj_forward(sc.m, sc.d)
            p["done"] = True
            p["at_ctrl_step"] = self.ctrl_steps
            p["cube"] = i

    # ------------------------------------------------------------------ episode
    def reset(self, scfg: SceneConfig) -> dict:
        sc = self.sc
        sc.reset_episode(scfg, PARK_Q)
        if self.disturber is not None and sc.scene is not None:
            self.disturber.on_reset(sc.scene)
        self.n_obs = 0
        self.bins_moved = 0
        self.safety.reset()
        sc.ik.reset_history()             # v3: episodes must not depend on what ran before them in this process
        self.ctrl_steps = 0
        self.health.reset()
        self.events = []
        self.est = make_estimator(sc)
        rgb, depth = sc.observe_camera()
        self.est.detect_bins(rgb, depth)
        guard = self._guard()
        if guard is not None:
            guard.set_base(None)             # the arm may have moved: wide arm margin until the wiggle has finished
        self.est.seed_cubes(rgb, depth)      # arm parked: full views of every cube before anything occludes them
        cal = dict(ok=False)
        fixed = self.base_override if self.base_override is not None else getattr(sc, "fixed_base", None)
        if fixed is not None:            # fixed_base: a clamped real arm whose base was measured by touch (visor/hw/touch.py)
            cal = dict(ok=True, base=list(map(float, fixed)), source="calib file")
            self.est.set_base_pose(cal["base"])
        elif not self.nominal_base and not self.gt_state:
            cal = run_wiggle(sc, self.est, self.safety, self.builder,
                             step_cb=(lambda t: self.on_control_step(self)) if self.on_control_step else None)
            if cal["ok"]:
                self.est.set_base_pose(cal["base"])
        if guard is not None:
            guard.set_base(cal["base"] if cal["ok"] else (NOMINAL_BASE if self.nominal_base else None))
        cal["true_base"] = list(scfg.base)
        if cal.get("ok"):
            cal["trans_err_mm"] = 1000 * math.hypot(cal["base"][0] - scfg.base[0], cal["base"][1] - scfg.base[1])
            cal["yaw_err_deg"] = abs(math.degrees(cal["base"][2] - scfg.base[2]))
        self.calib = cal
        # work pose above the middle of the workspace (~ where the wiggle ends: well covered by the data)
        self.work_q = np.r_[sc.ik.solve_robust(np.array([0.0, -0.19, 0.09]), 0.0, None)[0], SPEC.jaw_open]
        self.safety.set_bins(self.est.world_to_base(np.c_[self.est.bins_world, np.zeros(3)])[:, :2]
                             if self.est.bins_world is not None else np.zeros((3, 2)))
        if self.expert_on:
            self.expert.reset()
        self.wrist, self._g_prev, self._gate_tries = None, None, 0
        if self.camera_mode == "overhead_wrist":
            from visor.planning.wrist_fusion import WristFusion
            rms = float(cal.get("rms", 0.002))
            net = Path(self.cfg.get("pack") or "") / "wrist.onnx"
            if self.wrist_net is None and not getattr(sc, "camera_opposite", False) and (self.cfg.get("wrist") or {}).get("held_head", "network") == "network" and net.exists():
                from visor.perception.wrist_net import WristNetRunner
                self.wrist_net = WristNetRunner(net)
            self.wrist = WristFusion(sc.wrist_mount(), sc.ik, self.cfg.get("wrist"), float(np.clip(2 * rms, 0.001, 0.006)),
                                     latency=0.03 if getattr(sc, "source", "sim") == "real" else 0.0, net=self.wrist_net)
        return cal

    def _evaluate(self, cs: list, s_now: np.ndarray, obs, prev_best) -> tuple[dict, dict]:
        """World-model predictions and scores for candidates ``cs`` from state ``s_now``."""
        A = np.stack([c.chunk for c in cs]) - obs.joints[None, None, :]
        if self.wm.mcfg.get("wrist_feats"):
            s_in = state_wrist(obs, s_now[6:9], self.sc.ik.fk(np.asarray(obs.joints)[:5])[1])
        else:
            s_in = state_ext(obs, s_now[6:9]) if self.wm.mcfg.get("perc_feats") else s_now
        pred = self.wm.predict(np.repeat(s_in[None], len(cs), 0), A)
        if self.ev_cal is not None:
            pred = dict(pred, events=self.ev_cal(pred["events"]))
        commit = None
        if prev_best is not None and prev_best.cube >= 0:
            commit = np.array([1.0 if (c.cube == prev_best.cube and (c.bin == prev_best.bin or c.bin < 0
                                                                      or prev_best.bin < 0)) else 0.0 for c in cs])
        W = self.pc["weights"]
        left = np.flatnonzero(~obs.sorted_mask)
        if self.stall.active and len(left) and not obs.held.any() and all(i in self.stall.bored_cube for i in left):
            # every cube that is left has stalled: the model predicts a wall contact for the only grasps there are. A
            # light contact beats hovering for ever, so it counts less for a while (the safety filter is unchanged).
            W = dict(W, collision=W["collision"] * self.relax)
        sc_ = score(s_now, pred, W, ~obs.sorted_mask, self.use_uncertainty, commit)
        if self.value is not None:
            v = self.value(pred["state16"]) - self.value(s_now[None])[0]
            sc_["value"] = v
            sc_["score"] = sc_["score"] + self.value_w * v
            sc_["terms"]["value"] = self.value_w * v
        if self.expert_w and any(c.source == "expert" for c in cs):     # P1: small prior for the expert's proposal
            e = self.expert_w * np.array([c.source == "expert" for c in cs], float)
            sc_["score"] = sc_["score"] + e
            sc_["terms"]["expert_prior"] = e
        if self.veto_p < 1.0:       # v4: a calibrated, likely collision is never chosen while there is another choice
            bad = pred["events"][:, 2] > self.veto_p
            if bad.any():
                v = np.where(bad, -self.veto_cost * (self.relax if self.stall.active else 1.0), 0.0)
                sc_["score"] = sc_["score"] + v
                sc_["terms"]["veto"] = v
        pen = self.stall.penalties(cs)
        if pen.any():   # upgrade C: boredom penalty on the (kind, cube) that stalled
            sc_["score"] = sc_["score"] - pen
            sc_["terms"]["boredom"] = -pen
        return pred, sc_

    def _expert_candidates(self, obs, q_cmd, first_id: int) -> list[Candidate]:
        """P1: the scripted controller's next chunk and two perturbations, as ordinary candidates. The same three are
        added in the prediction-disabled baseline, so the ablation compares choice rules, not candidate sets."""
        if not self.expert_on:
            return []
        c, _ = self.expert.act(obs, q_cmd, q_meas=obs.joints)
        if c.kind == "grasp" and not self.gen.on_target(obs, obs.joints):
            return []
        c.source = "expert"
        out = [c]
        if c.kind not in ("grasp", "release", "home"):
            for _ in range(2):
                p = dict(c.params)
                p["dx"] = float(p.get("dx", 0.0) + self.rng.normal(0, 0.003))
                p["dy"] = float(p.get("dy", 0.0) + self.rng.normal(0, 0.003))
                p["speed"] = float(np.clip(p.get("speed", 0.9) + self.rng.normal(0, 0.08), 0.5, 1.0))
                v = self.gen.build(Candidate(c.kind, c.cube, c.bin, p), q_cmd, obs)
                v.source = "expert_var"
                out.append(v)
        for k, x in enumerate(out):
            x.id = first_id + k
        return out

    def plan(self, obs, g, prev_best, q_cmd: np.ndarray | None = None, s_now: np.ndarray | None = None):
        """Return (chosen candidate, StepRecord fields). ``q_cmd`` / ``s_now`` default to the current command and the
        observed state; the pipelined planner passes the predicted ones."""
        q_cmd = self.sc.ctrl.copy() if q_cmd is None else q_cmd
        s_now = state_from_obs(obs, g) if s_now is None else s_now
        if self.mode == "scripted":
            c, _ = self.expert.act(obs, q_cmd, perc_obs=obs if self.expert.explore_rate > 0 else None,
                                   q_meas=obs.joints)
            c.id, c.source = 0, "expert"
            return c, dict(cands=[c], scores=None, pred8=None, pred16=None, top=[])
        cands = self.gen.generate(obs, q_cmd, self.rng, prev_best)
        cands += self._expert_candidates(obs, q_cmd, len(cands))
        if self.mode == "random":
            c = cands[int(self.rng.integers(len(cands)))]
            return c, dict(cands=cands, scores=None, pred8=None, pred16=None, top=[])
        all_c, all_pred, all_sc = [], [], []

        def evaluate(cs):
            pred, sc_ = self._evaluate(cs, s_now, obs, prev_best)
            all_c.extend(cs)
            all_pred.append(pred)
            all_sc.append(sc_)
        evaluate(cands)
        for it in range(self.pc["cem_iters"]):
            tot = np.concatenate([x["score"] for x in all_sc])
            elites = [all_c[k] for k in np.argsort(-tot)[: self.pc["cem_elite"]]]
            new = self.gen.resample(elites, obs, q_cmd, self.rng, n=16, scale=0.5 / (it + 1))
            if not new:
                break
            for k, c in enumerate(new):
                c.id = len(all_c) + k
            evaluate(new)
        cat = lambda key: np.concatenate([p[key] for p in all_pred])
        scores = {k: np.concatenate([x[k] for x in all_sc]) for k in all_sc[0] if k != "terms"}
        tnames = sorted({t for x in all_sc for t in x["terms"]})
        scores["terms"] = {t: np.concatenate([np.broadcast_to(x["terms"].get(t, 0.0), x["score"].shape)
                                              for x in all_sc]) for t in tnames}
        s8, s16 = cat("state8"), cat("state16")
        best = int(np.argmax(scores["score"]))
        order = np.argsort(-scores["score"])
        top = [(all_c[k], float(scores["score"][k]), s16[k], s8[k]) for k in order[:5]]
        if self.explore_eps > 0 and self.rng.random() < self.explore_eps:
            best = int(self.rng.integers(len(all_c)))
        ex = [k for k, c in enumerate(all_c) if c.source == "expert"]
        return all_c[best], dict(cands=all_c, scores=scores, pred8=s8[best], pred16=s16[best], top=top,
                                 unc=scores["uncertainty"][best], expert=ex[0] if ex else -1, p_coll=float(cat("events")[best, 2]))

    # ------------------------------------------------------------------ pipelining (plan k+1 while chunk k executes)
    def _predicted_obs(self, obs, pred8: np.ndarray) -> Observation:
        """The observation the world model expects after the executed segment (+8 steps)."""
        c = pred8[ROBOT_DIM:ROBOT_DIM + 21].reshape(3, CUBE_DIM)
        held = np.zeros(3, bool)
        if c[:, 3].max() > 0.5:
            held[int(np.argmax(c[:, 3]))] = True
        pos = c[:, :3].astype(float)
        in_bin = np.zeros((3, 3), bool)
        for i in range(3):
            for j in range(3):
                in_bin[i, j] = (not held[i]) and bool(np.all(np.abs(pos[i, :2] - obs.bin_xy[j]) < 0.032)) \
                    and pos[i, 2] < 0.03
        return Observation(joints=pred8[:6].astype(float), cube_pos=pos, cube_yaw=obs.cube_yaw.copy(),
                           cube_visible=obs.cube_visible.copy(), held=held, in_bin=in_bin, bin_xy=obs.bin_xy.copy(),
                           extra=dict(obs.extra))

    def _plan_ahead(self, best, info, obs, chunk):
        t0 = time.perf_counter()
        po = self._predicted_obs(obs, info["pred8"])
        g = self.sc.ik.fk(po.joints[:5])[0]
        q = np.asarray(chunk[self.pc["execute_steps"] - 1], float).copy()
        c, inf = self.plan(po, g, best, q_cmd=q)
        return dict(cand=c, info=inf, obs=po, g=g, q_cmd=q, ms=(time.perf_counter() - t0) * 1000)

    def _accept_ahead(self, ahead, obs, g, prev_best):
        """Use the planned-ahead decision only if the world is where the model said it would be; its chunk is then
        rebuilt on the fresh observation and re-predicted, so geometry and logs never rely on a guess."""
        po = ahead["obs"]
        if (po.held != obs.held).any() or (po.sorted_mask != obs.sorted_mask).any():
            return None
        if np.linalg.norm(ahead["g"] - g) > 0.008 or np.abs(ahead["q_cmd"] - self.sc.ctrl).max() > 0.06:
            return None
        c = ahead["cand"]
        free = ~obs.held & ~obs.sorted_mask
        err = np.linalg.norm(po.cube_pos - obs.cube_pos, axis=1)
        if (err[free] > 0.012).any() or (c.cube >= 0 and free[c.cube] and err[c.cube] > 0.008):
            return None
        q = self.sc.ctrl.copy()
        new = Candidate(c.kind, c.cube, c.bin, dict(c.params), c.chunk, c.id, c.source)
        if c.kind != "perturb":
            self.gen.build(new, q, obs)
        s_now = state_from_obs(obs, g)
        pred, sc_ = self._evaluate([new], s_now, obs, prev_best)
        if pred["events"][0, 2] > min(0.5, self.veto_p):            # a predicted collision on the fresh state: plan again
            return None
        info = dict(ahead["info"], pred8=pred["state8"][0], pred16=pred["state16"][0], p_coll=float(pred["events"][0, 2]))
        info["cands"] = [new if x is c else x for x in info["cands"]]
        return new, info

    def surprise_metric(self, pred8: np.ndarray, obs, g) -> float:
        """Max cube position error (m) between predicted (+8) and observed state, + held mismatch."""
        actual = state_from_obs(obs, g)
        pc = pred8[ROBOT_DIM:ROBOT_DIM + 21].reshape(3, CUBE_DIM)
        ac = actual[ROBOT_DIM:ROBOT_DIM + 21].reshape(3, CUBE_DIM)
        err = np.linalg.norm(pc[:, :3] - ac[:, :3], axis=1)
        if self.any_speed:
            # real arm: the model times a move as in the simulation, a slowed-down arm is ahead of or behind that. A cube
            # that sits in the gripper as predicted is no surprise, wherever along its way the gripper is
            in_hand = (pc[:, 3] > 0.5) & (ac[:, 3] > 0.5)
            rel = np.linalg.norm((pc[:, :3] - pred8[6:9]) - (ac[:, :3] - actual[6:9]), axis=1)
            err = np.where(in_hand, np.minimum(err, rel), err)
        held_mismatch = np.abs(pc[:, 3] - ac[:, 3])
        return float(np.max(err + 0.03 * held_mismatch))

    def run_episode(self, scfg: SceneConfig, episode_id: int = 0) -> dict:
        t_wall = time.time()
        t_robot = float(self.sc.time) if float(self.sc.time) > 1e6 else 0.0       # real arm: the clock of day, not 0 at the start
        cal = self.reset(scfg)
        self.n_careful = 0
        if self.twin is not None:
            with self.twin.lock:
                self.twin.ready, self.twin.history, self.twin.last = False, [], None
        sc = self.sc
        exe = self.pc["execute_steps"]
        prev_best = None
        slow = 0
        n_surprise = 0
        latencies = []
        retries = 0
        last_pred = None
        fresh = False
        self.set_lead()
        any_speed, queued = self.any_speed, 0
        history = []
        ckpt = getattr(self.wm, "checkpoint_id", None) if self.wm is not None else None
        if self.logger:
            self.logger.start_episode(episode_id)
        steps_done = 0
        n_observe = 0
        n_verify = 0
        ahead = None                     # planned-ahead decision (dict or Future)
        pipe = dict(used=0, discarded=0)
        pauses, t_free = [], None        # wall time from the end of a chunk to the start of the next one
        pauses_arm = []                  # the same without camera capture (sim/Mock render; a real camera's grab thread)
        pending = None                   # log record waiting for the outcome (the next observation)
        expert_stat = dict(available=0, chosen=0, variant=0, overridden=0)
        self.unseen_count = np.zeros(3, int)
        prev_held = np.zeros(3, bool)
        cam_mode = self.camera_mode
        nudges = np.zeros(3, int)
        self.stall.reset()
        force_look = False
        jam, n_unjam, last_target, last_flip = 0, 0, -1, False
        self.gen.reset()
        for step in range(self.pc["max_plan_steps"]):
            t_obs = time.perf_counter()
            self._cam_ms = 0.0
            # after a surprise the arm moves at half the planned speed. An arm that a speed profile already slows down is
            # slowed only as far as that (below half speed: not at all, it looks again and decides anew)
            hush = min(1.0, max(0.5, 0.5 / self._speed_scale())) if any_speed else 0.5
            early = self.early and slow == 0 and not fresh and prev_best is not None \
                and prev_best.kind not in self.no_early
            lead = self.lead_steps              # of the chunk that is ending
            obs, g = self.observe_ahead() if early else self.observe(fresh=fresh)
            if self._wait_hold():
                pipe["discarded"] += ahead is not None
                last_pred, ahead, t_free, prev_best, pending = None, None, None, None, None
                obs, g = self.observe(fresh=True)
            t_obs = (time.perf_counter() - t_obs) * 1000
            t_log = time.perf_counter()
            if pending is not None:
                self.logger.log(self._log_record(*pending, obs))
                pending = None
            t_log = (time.perf_counter() - t_log) * 1000
            t_pre0 = time.perf_counter()
            if hasattr(ahead, "result"):
                ahead = ahead.result()
            fresh = False
            # surprise monitor: prediction made at the previous step for +8 vs what we see now
            surprise, sflag = 0.0, False
            if last_pred is not None:
                surprise = self.surprise_metric(last_pred, obs, g)
                thr = self.conformal.threshold(state_from_obs(obs, g)) if self.conformal is not None \
                    else self.threshold
                sflag = self.use_surprise and surprise > thr
            twin_dv = None
            if self.twin is not None:              # v5: the twin replayed the commands of the last chunk; compare, re-seed
                if early and self.threaded:        # asking the queueing arm for its joints would wait for the end of the move
                    seen, g0, at = self._look
                    q_now = np.asarray(self.sc.inner.robot.read_state().q, float)
                    pos = seen.cube_pos.copy()
                    pos[seen.held] += self.sc.ik.fk(q_now[:5])[0] - g0
                    twin_dv = self.twin.check(seen.joints, seen, at=at, seed=(q_now, replace(seen, joints=q_now, cube_pos=pos)))
                else:
                    twin_dv = self.twin.check(self.sc.joints(), obs)
                if twin_dv is not None and self.twin_mm is not None and not sflag and self.use_surprise \
                        and twin_dv["cube_max_mm"] > self.twin_mm:
                    sflag = True                   # the table did not do what physics says it should: look again, replan
                    self.event("twin_divergence", cube_mm=twin_dv["cube_max_mm"], link_mm=twin_dv["link_max_mm"])
            if sflag:
                n_surprise += 1
                slow = 2 if hush < 0.999 else 0
                if early or not self.surprise_fresh_once:      # v5: a fresh look needs no second fresh look
                    obs, g = self.observe(fresh=True)  # force a fresh observation, then replan immediately
                pipe["discarded"] += ahead is not None
                ahead = None
            if obs.sorted_mask.all():
                if obs.cube_visible.all() or n_verify >= 4 or self.gt_state:
                    break
                # v3: never finish on memory alone (a cube hidden by the gripper may lie on the rim): fold away, look
                n_verify += 1
                for _ in range(4):
                    self._exec(self.builder.home(self.sc.ctrl.copy())[:exe])
                    if self.observe(fresh=True)[0].cube_visible.all():
                        break
                last_pred, ahead, t_free, prev_best = None, None, None, None
                history.append(dict(step=step, kind="verify", cube=-1, bin=-1, surprise=0.0, surprise_flag=False,
                                    latency_ms=0.0))
                steps_done = step + 1
                continue
            # active perception (fixed rule, identical in every mode): an unsorted cube that is neither
            # held nor seen for 10 observations (or unseen right after a failed grasp) -> fold the arm out of
            # the camera view, look again, and come back to the work pose instead of acting on a stale memory.
            unseen = (~obs.cube_visible) & (~obs.held) & (~obs.sorted_mask)
            self.unseen_count = np.where(unseen, self.unseen_count + 1, 0)
            failed_grasp = (self.sc.ctrl[5] < 0 and obs.joints[5] < SPEC.jaw_empty and not obs.held.any())
            if self.mode == "full" and self.stall.update(
                    float(progress(state_from_obs(obs, g)[None], ~obs.sorted_mask)[0]),
                    (prev_best.kind, prev_best.cube, prev_best.bin) if prev_best is not None else None):
                history.append(dict(step=step, kind="stall", cube=-1, bin=-1, surprise=0.0, surprise_flag=False,
                                    latency_ms=0.0))
                if self.expert_on and self.stall.active and self.expert.target in self.stall.bored_cube:
                    free = [i for i in range(3) if not obs.sorted_mask[i] and i not in self.stall.bored_cube]
                    if free:            # the expert's proposal turns to another cube as well
                        self.expert.target = min(free, key=lambda i: np.linalg.norm(obs.cube_pos[i][:2] - g[:2]))
                        self.expert.attempt_open = False
                force_look = self.stall.active and not obs.held.any() and self.stall.want_look()
            if (self.unseen_count >= 10).any() or (failed_grasp and unseen.any() and not (self.regrasp and self.wrist is not None)) or force_look:
                force_look = False
                n_observe += 1
                if n_observe <= self.max_looks:
                    for _ in range(3):  # fold the arm out of the camera view
                        self._exec(self.builder.home(self.sc.ctrl.copy())[:exe])
                    self.observe(fresh=True)  # fresh look with nothing occluded (updates cube memory and bins)
                    for _ in range(3):  # back to the work pose (an in-distribution state for the world model)
                        self._exec(self.builder.build(self.sc.ctrl.copy(), [(self.work_q, 8)])[:exe])
                    self.unseen_count[:] = 0
                    last_pred, ahead, t_free = None, None, None
                    history.append(dict(step=step, kind="observe", cube=-1, bin=-1, surprise=0.0,
                                        surprise_flag=False, latency_ms=0.0))
                    steps_done = step + 1
                    continue
            # un-jam (fixed rule, identical in every mode): the gripper has been > 15 mm away from its commanded height for
            # two decisions, so something blocks it (a finger on a wall, or a wall clamped together with a cube). Pushing
            # on never helped: let go, rise, and take the next grasp from another side.
            lag = abs(float(self.sc.ik.fk(self.sc.ctrl[:5])[0][2] - g[2]))
            jam = jam + 1 if lag > 0.015 else 0
            if self.unjam_on and jam >= 2:
                jam = 0
                n_unjam += 1
                tgt = prev_best.cube if prev_best is not None and prev_best.cube >= 0 else (last_target if last_target >= 0 else None)
                if tgt is not None:
                    self.gen.grasp_failed(obs, tgt, last_flip)
                q = np.asarray(obs.joints, float).copy()
                if obs.held.any() or self.sc.ctrl[5] < 0.1:
                    self._exec(self.builder.open_gripper(q, JAW_OPEN)[:exe])
                    q = self.sc.ctrl.copy()
                self._exec(self.builder.lift(q, z=HOVER_Z + 0.01, speed=1.0)[:exe])
                last_pred, ahead, t_free, prev_best = None, None, None, None
                prev_held[:] = False
                history.append(dict(step=step, kind="unjam", cube=-1, bin=-1, surprise=0.0, surprise_flag=False,
                                    latency_ms=0.0))
                steps_done = step + 1
                continue
            # real arm: the jaw has closed on nothing. Closing again at the same place never helped (4 times in a row on
            # 29 Dec): rise with the jaw opening, look from above, and take the cube from another side.
            # (Without a wrist camera the folded-away look above does this.)
            if self.regrasp and failed_grasp and prev_best is not None and prev_best.kind == "grasp":
                tgt = int(np.argmin(np.where(obs.sorted_mask, 9.0, np.linalg.norm(obs.cube_pos[:, :2] - g[:2], axis=1))))
                self.gen.grasp_failed(obs, tgt, last_flip)
                self.event("empty_grasp", cube=tgt)
                if hasattr(ahead, "result"):
                    ahead.result()
                self._exec(self.builder.retreat(self.sc.ctrl.copy())[:exe])
                last_pred, ahead, t_free, prev_best = None, None, None, None
                prev_held[:] = False
                history.append(dict(step=step, kind="regrasp", cube=tgt, bin=-1, surprise=0.0, surprise_flag=False,
                                    latency_ms=0.0))
                steps_done = step + 1
                continue
            if prev_held.any() and not obs.held.any() and not obs.sorted_mask[prev_held].all() \
                    and not np.asarray(obs.extra.get("falling", np.zeros(3, bool)))[prev_held].any():
                retries += 1  # lost a cube that was not placed correctly -> will retry
            prev_held = obs.held.copy()
            t0 = time.perf_counter()
            t_pre = (t0 - t_pre0) * 1000
            got = self._accept_ahead(ahead, obs, g, prev_best) if ahead is not None and slow == 0 \
                and not self.stall.bored else None
            if ahead is not None:
                pipe["used" if got else "discarded"] += 1
            piped = got is not None
            best, info = got if piped else self.plan(obs, g, prev_best)
            t_plan = (time.perf_counter() - t0) * 1000
            if self.wrist is not None:
                if self.wrist.on["release_gate"]:
                    best, info = self._release_gate(best, info, obs, g, prev_best)
                if self.wrist.notes:
                    best.why = "; ".join(self.wrist.notes + ([best.why] if best.why else []))
            if self.nudge_on and best.kind in ("reach", "descend", "grasp") and best.cube >= 0 and nudges[best.cube] < 4 \
                    and slow == 0 and nudge.needed(self.gen, obs, best.cube):
                path = nudge.plan(self.builder, obs, best.cube, sc.ctrl.copy())
                if path is not None:             # no finger pair fits around the chosen cube: free it first
                    if hasattr(ahead, "result"):
                        ahead.result()
                    nudges[best.cube] += 1
                    self.event("nudge", cube=int(best.cube), n=int(nudges[best.cube]))
                    self._exec(path)
                    last_pred, ahead, t_free, prev_best = None, None, None, None
                    prev_held[:] = False
                    history.append(dict(step=step, kind="nudge", cube=best.cube, bin=-1, surprise=0.0, surprise_flag=False,
                                        latency_ms=0.0))
                    steps_done = step + 1
                    continue
            lat = ahead["ms"] if piped else (time.perf_counter() - t0) * 1000
            ahead = None
            latencies.append(lat)
            if info.get("expert", -1) >= 0:
                expert_stat["available"] += 1
                expert_stat["chosen" if best.source == "expert" else "variant" if best.source == "expert_var"
                            else "overridden"] += 1
            chunk = best.chunk
            if (slow == 0 and self.careful_p < 1.0 and best.kind in ("reach", "descend", "look")
                    and float(info.get("p_coll") or 0.0) > self.careful_p):
                slow = 1
                hush = 0.5
                self.n_careful += 1
                self.event("careful", move=best.kind, cube=int(best.cube), p=round(float(info["p_coll"]), 3))
            was_slow = slow > 0
            if slow > 0:  # surprise: execute at half speed
                q0 = sc.ctrl.copy()
                full = np.concatenate([q0[None], chunk], 0)
                tt = np.arange(1, exe + 1) * hush
                chunk = np.stack([np.array([np.interp(t, np.arange(len(full)), full[:, j]) for j in range(6)]) for t in tt])
                slow -= 1
            if self.on_decision is not None:  # analysis hook: scene is still in the pre-execution state
                self.on_decision(self, best, info, obs, g)
            t_post = (time.perf_counter() - t0) * 1000 - t_plan
            t_gap = None
            if t_free is not None:
                gap = t_gap = (time.perf_counter() - t_free) * 1000     # the last ``LOOK_AHEAD`` steps were still executing
                pauses.append(max(0.0, gap - 50.0 * lead) if early else max(0.0, gap - 50.0 * queued))
                pauses_arm.append(max(0.0, gap - self._cam_ms - (50.0 * lead if early else 0.0)))
            if (self.pipeline or (self.pipe_fresh and best.kind in self.no_early)) and not was_slow and (any_speed or self._speed_scale() > 0.999):
                if self.realtime:
                    if self._pool is None:
                        self._pool = ThreadPoolExecutor(1, thread_name_prefix="plan-ahead")
                    ahead = self._pool.submit(self._plan_ahead, best, info, obs, chunk)
                else:
                    ahead = self._plan_ahead(best, info, obs, chunk)
            self.timing = dict(observe=round(t_obs, 1), plan=round(lat, 1), lead=round(50.0 * lead if early else 0.0), pause=round(pauses[-1], 1) if pauses else 0.0,
                               made=time.time())
            ev = []
            sent = 0
            if self.on_start:                 # live view: send the first target, then publish, then go on
                ev, sent = self._exec(chunk[:1]), 1
                self.on_start(self, best, info, obs, StepRecord(
                    step=step, obs=obs, cands=info["cands"], scores=info["scores"], chosen=best,
                    pred_state8=info["pred8"], pred_state16=info["pred16"], top=info["top"], surprise=surprise,
                    surprise_flag=sflag, latency_ms=lat, phase=best.describe(), pipelined=piped,
                    pause_ms=pauses[-1] if pauses else 0.0))
            if self.on_decided:
                self.on_decided(self, StepRecord(
                    step=step, obs=obs, cands=info["cands"], scores=info["scores"], chosen=best, pred_state8=info["pred8"],
                    pred_state16=info["pred16"], top=info["top"], surprise=surprise, surprise_flag=sflag, latency_ms=lat,
                    phase=best.describe(), pipelined=piped, pause_ms=pauses[-1] if pauses else 0.0))
            self.set_lead(t_obs, t_pre + t_plan + t_post)
            _scn0 = getattr(sc, "scene", None) or getattr(getattr(sc, "world", None), "scene", None)
            n_c0 = len(getattr(_scn0, "contact_kind", []))
            ev = ev + self._exec(chunk[sent:exe])
            n_contacts = len(getattr(_scn0, "contact_kind", [])) - n_c0     # contact steps during this chunk (analysis)
            t_free = time.perf_counter()
            queued = len(sc._q) if self.threaded else 0     # still to be executed: the arm is not waiting yet
            steps_done = step + 1
            # a slowed chunk does not match its 8-step prediction, so skip the surprise check after it
            last_pred = info["pred8"] if (self.mode == "full" and not was_slow and (any_speed or self._speed_scale() > 0.999)) else None
            prev_best = best
            if best.cube >= 0:
                last_target = best.cube
                if best.kind in ("reach", "descend", "look"):
                    last_flip = best.params.get("yaw_flip", 0) > 0.5
            rec = StepRecord(step=step, obs=obs, cands=info["cands"], scores=info["scores"], chosen=best,
                             pred_state8=info["pred8"], pred_state16=info["pred16"], top=info["top"],
                             surprise=surprise, surprise_flag=sflag, latency_ms=lat, phase=best.describe(),
                             pipelined=piped, pause_ms=pauses[-1] if pauses else 0.0)
            history.append(dict(step=step, kind=best.kind, cube=best.cube, bin=best.bin, surprise=surprise,
                                surprise_flag=sflag, latency_ms=lat, source=best.source, pipelined=piped,
                                observe_ms=t_obs, pause_ms=pauses[-1] if pauses else 0.0, early=bool(early),
                                log_ms=round(t_log, 2), plan_wall_ms=round(t_plan, 2), paused=t_gap is not None,
                                contacts=n_contacts, camera_ms=round(self._cam_ms, 2), pause_arm_ms=round(pauses_arm[-1], 2) if t_gap is not None else 0.0,
                                pre_ms=round(t_pre, 2), post_ms=round(t_post, 2), twin=twin_dv))
            if self.on_plan:
                self.on_plan(self, rec)
            if self.logger:
                pending = (rec, scfg, episode_id, ckpt, chunk[:exe], ev, retries, float(sc.time))
        if hasattr(ahead, "result"):
            ahead.result()
        if pending is not None:
            self.logger.log(self._log_record(*pending, self.observe()[0]))
        # finish: go home
        if not self.cfg.get("_skip_home"):
            self._exec(self.builder.home(sc.ctrl.copy())[:16])
        gt_sorted, final = sc.gt_sorted(), None
        if gt_sorted is None:   # real hardware: final perceived state (confirmed by the operator in eval_real.py)
            final = self.observe(fresh=True)[0]
            gt_sorted = final.sorted_mask
        end = {}
        if sc.scene is not None:       # scoring / failure analysis only (simulation ground truth)
            cp, bx = sc.scene.cube_pos(), sc.scene.bin_xy()
            final = self.observe(fresh=True)[0]
            end = dict(cube_rel_bin_mm=(1000 * np.c_[cp[:, :2] - bx, cp[:, 2]]).round(1).tolist(),
                       gt_sorted=gt_sorted.tolist(), perceived_sorted=final.sorted_mask.tolist(),
                       perceived_err_mm=(1000 * np.linalg.norm(sc.scene.world_to_base(cp) - final.cube_pos, axis=1)
                                         ).round(1).tolist(), gt_in_bin=sc.scene.in_bin().tolist())
        if self.on_final:
            self.on_final(self, final if final is not None else self.observe(fresh=True)[0])
        summary = dict(type="episode_summary", end=end, episode_id=episode_id, seed=scfg.seed, condition=scfg.condition,
                       scene_config_id=scfg.config_id(), mode=self.mode, checkpoint_id=ckpt,
                       success=bool(gt_sorted.all()), cubes_correct=int(gt_sorted.sum()),
                       plan_steps=steps_done, sim_time_s=float(sc.time) - t_robot, retries=retries,
                       estops=int(self.safety.counts["estop"]), collisions=sc.n_collisions(),
                       camera_mode=cam_mode, fallback=self.fallback_info, events=self.events,
                       surprises=n_surprise, observe_actions=n_observe, stalls=self.stall.n_stalls, unjams=n_unjam, bins_moved=self.bins_moved,
                       disturbance=(self.disturber.info if self.disturber is not None else None), latency_mean_ms=float(np.mean(latencies)) if latencies else 0.0,
                       latency_p95_ms=float(np.percentile(latencies, 95)) if latencies else 0.0,
                       pipeline=pipe, pause_mean_ms=float(np.mean(pauses)) if pauses else 0.0,
                       pause_p95_ms=float(np.percentile(pauses, 95)) if pauses else 0.0, expert=expert_stat,
                       pause_arm_mean_ms=float(np.mean(pauses_arm)) if pauses_arm else 0.0,
                       pause_arm_p95_ms=float(np.percentile(pauses_arm, 95)) if pauses_arm else 0.0,
                       collision_steps=sc.n_collisions(), calib=cal, wall_s=time.time() - t_wall, history=history)
        _scn = getattr(sc, "scene", None) or getattr(getattr(sc, "world", None), "scene", None)
        summary["contact_forces"] = [round(float(f), 2) for f in getattr(_scn, "contact_forces", [])]   # v5 taxonomy
        summary["contact_link"] = [bool(x) for x in getattr(_scn, "contact_link", [])]
        summary["contact_kind"] = list(getattr(_scn, "contact_kind", []))
        summary["careful_moves"] = int(self.n_careful)
        if self.twin is not None:
            summary["twin"] = self.twin.summary()
        summary["contact_load"] = [round(float(x), 3) for x in getattr(_scn, "contact_load", [])]
        summary["decision_ms"] = [round(float(x), 2) for x in latencies]
        from visor.finale.taxonomy import classify_episode
        summary["safety"] = classify_episode(summary)          # v5 taxonomy: operator_estop / safety_hold / contact / collision
        if self.logger:
            self.logger.log({k: v for k, v in summary.items() if k != "history"})
            self.logger.close()
        return summary

    def _log_record(self, rec: StepRecord, scfg, episode_id, ckpt, executed, events, retries, t_sim, after_obs):
        """Returns a builder that the logger runs on its writer thread (nothing here touches the simulation)."""
        return lambda: self._build_record(rec, scfg, episode_id, ckpt, executed, events, retries, t_sim, after_obs)

    def _build_record(self, rec: StepRecord, scfg, episode_id, ckpt, executed, events, retries, t_sim, after_obs):
        obs = rec.obs
        cands = []
        for k, c in enumerate(rec.cands):
            d = c.to_log()
            if rec.scores is not None:
                d.update(score=rec.scores["score"][k], dprogress=rec.scores["dprogress"][k],
                         P_grasp=rec.scores["p_grasp"][k], P_place=rec.scores["p_place"][k],
                         P_collision=rec.scores["p_collision"][k], P_drop=rec.scores["p_drop"][k],
                         uncertainty=rec.scores["uncertainty"][k])
            cands.append(d)
        pred = None
        if rec.pred_state16 is not None:
            pc = rec.pred_state16[ROBOT_DIM:ROBOT_DIM + 21].reshape(3, CUBE_DIM)
            pred = dict(cube_pos_16=pc[:, :3], held_16=pc[:, 3], in_correct_bin_16=pc[:, 4],
                        gripper_16=rec.pred_state16[6:9])
        return dict(episode_id=episode_id, scene_config_id=scfg.config_id(), condition=scfg.condition,
                    checkpoint_id=ckpt, mode=self.mode, step=rec.step, sim_time=t_sim,
                    observed_state=dict(joints=obs.joints, cube_pos=obs.cube_pos, held=obs.held,
                                        visible=obs.cube_visible, sorted=obs.sorted_mask, bins=obs.bin_xy),
                    candidates=cands, chosen_candidate_id=rec.chosen.id, chosen=rec.chosen.to_log(),
                    predicted_state_summary=pred, executed_actions=executed,
                    actual_state_after=dict(cube_pos=after_obs.cube_pos, held=after_obs.held,
                                            sorted=after_obs.sorted_mask),
                    explanation=explain(rec.cands, rec.scores, rec.chosen.id, self.pc["weights"],
                                        self.use_uncertainty, self.mode),
                    prediction_error=rec.surprise, surprise_flag=rec.surprise_flag, latency_ms=rec.latency_ms,
                    pipelined=rec.pipelined, pause_ms=rec.pause_ms, safety_events=sorted(set(events)), retries=retries)
