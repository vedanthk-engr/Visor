"""VISOR closed loop: observe -> generate candidates -> predict with the world model -> score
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
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from visor.control.primitives import PARK_Q, ChunkBuilder
from visor.control.safety import SafetyFilter
from visor.data.dataset import CUBE_DIM, ROBOT_DIM, state_from_obs
from visor.perception.state_estimator import StateEstimator
from visor.perception.wiggle_calib import run_wiggle
from visor.planning.candidates import Candidate, CandidateGenerator
from visor.planning.explain import explain
from visor.planning.scorer import progress, score
from visor.robot_spec import SPEC
from visor.sim.randomize import NOMINAL_BASE, SceneConfig
from visor.sim.scene import Scene
from visor.hw.backend import SimBackend

ROOT = Path(__file__).resolve().parents[2]


def load_surprise_threshold(default: float = 0.02, path: str | None = None) -> float:
    """Surprise threshold (m): explicit file, else results/v2, else the frozen v1 value."""
    cands = [Path(path)] if path else [ROOT / "results" / "v2" / "surprise_threshold.json",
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


def make_estimator(backend):
    """RealEstimator everywhere: identical to the v1 depth estimator when the camera gives depth (sim, Mock), RGB-only
    silhouette fitting otherwise (real USB camera). On real hardware the colour calibration (calib/colors.yaml) is used."""
    from visor.perception.real_estimator import RealEstimator
    colors = None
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
        self.sc = SimBackend(scene) if isinstance(scene, Scene) else scene
        self.cfg = cfg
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
        self.threshold = load_surprise_threshold()
        self.on_control_step = None   # callback(agent) after every control step
        self.on_plan = None           # callback(agent, StepRecord) after every decision
        self.perturb = None           # dict(step=..) to displace a cube mid-grasp (demo)
        self.base_override = None     # real rig: base pose (world x, y, yaw) from calib/base_pose.json (skips the wiggle)
        self.disturber = None         # Stage 8: visor.sim.disturb.Disturber acting on the simulated world
        self.n_obs = 0
        self.bins_moved = 0
        self.recorder = None          # on-policy data recording (DAgger-style data aggregation)
        self.on_decision = None  # optional callback(agent, best, info, obs, g) before a chunk executes
        self.explore_eps = 0.0        # data collection only: execute a random candidate with this probability
        up = cfg.get("upgrades", {}) or {}
        self.touch, self.touch_veto = None, float(up.get("touch_veto_prob", 0.6))
        if up.get("touch", False):
            from visor.perception.touch import TouchSensor
            self.touch = TouchSensor.load(up.get("touch_ckpt", "checkpoints/v2/touch.pt"))
        from visor.control.ik import IKSolver   # upgrade J: precomputed top-down IK table (latency)
        IKSolver.enable_table(bool(up.get("ik_table", False)))
        self.conformal = None
        if up.get("conformal", False):   # upgrade E: per-phase conformal surprise thresholds
            from visor.planning.conformal import ConformalThresholds
            self.conformal = ConformalThresholds.load()
        self.value, self.value_w = None, float(up.get("value_weight", 1.0))
        if up.get("value", False):        # upgrade B: learned value of the predicted +16 state
            from visor.models.value_head import ValueHead
            self.value = ValueHead.load(up.get("value_ckpt", "checkpoints/v2/value.pt"))
        from visor.planning.stall import StallDetector
        self.stall = StallDetector(active=bool(up.get("stall", False)))
        if mode == "scripted":
            from visor.data.expert import ScriptedExpert
            self.expert = ScriptedExpert(self.gen, failure_rate=0.0, explore_rate=0.0, rng=self.rng)
            self.expert.recover_from_hover = True

    # ------------------------------------------------------------------ perception
    def observe(self, fresh: bool = False):
        sc = self.sc
        q = sc.joints()
        g = sc.ik.fk(q[:5])[0]
        if self.gt_state:
            from visor.data.expert import gt_observation
            return gt_observation(sc.scene), g
        rgb, depth = sc.observe_camera()  # always a fresh camera frame (``fresh`` kept for logging clarity)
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
        self.last_obs = obs
        return obs, g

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
        self.ctrl_steps = 0
        self.est = make_estimator(sc)
        rgb, depth = sc.observe_camera()
        self.est.detect_bins(rgb, depth)
        self.est.seed_cubes(rgb, depth)      # arm parked: full views of every cube before anything occludes them
        cal = dict(ok=False)
        if self.base_override is not None:
            cal = dict(ok=True, base=list(map(float, self.base_override)), source="calib file")
            self.est.set_base_pose(cal["base"])
        elif not self.nominal_base and not self.gt_state:
            cal = run_wiggle(sc, self.est, self.safety, self.builder,
                             step_cb=(lambda t: self.on_control_step(self)) if self.on_control_step else None)
            if cal["ok"]:
                self.est.set_base_pose(cal["base"])
        cal["true_base"] = list(scfg.base)
        if cal.get("ok"):
            cal["trans_err_mm"] = 1000 * math.hypot(cal["base"][0] - scfg.base[0], cal["base"][1] - scfg.base[1])
            cal["yaw_err_deg"] = abs(math.degrees(cal["base"][2] - scfg.base[2]))
        self.calib = cal
        # work pose above the middle of the workspace (~ where the wiggle ends: well covered by the data)
        self.work_q = np.r_[sc.ik.solve_robust(np.array([0.0, -0.19, 0.09]), 0.0, None)[0], SPEC.jaw_open]
        self.safety.set_bins(self.est.world_to_base(np.c_[self.est.bins_world, np.zeros(3)])[:, :2]
                             if self.est.bins_world is not None else np.zeros((3, 2)))
        if self.mode == "scripted":
            self.expert.reset()
        return cal

    def plan(self, obs, g, prev_best):
        """Return (chosen candidate, StepRecord fields)."""
        q_cmd = self.sc.ctrl.copy()
        s_now = state_from_obs(obs, g)
        if self.mode == "scripted":
            c, _ = self.expert.act(obs, q_cmd, q_meas=obs.joints)
            c.id = 0
            return c, dict(cands=[c], scores=None, pred8=None, pred16=None, top=[])
        cands = self.gen.generate(obs, q_cmd, self.rng, prev_best)
        if self.mode == "random":
            c = cands[int(self.rng.integers(len(cands)))]
            return c, dict(cands=cands, scores=None, pred8=None, pred16=None, top=[])
        unsorted_now = ~obs.sorted_mask
        all_c, all_pred, all_sc = [], [], []

        def evaluate(cs):
            A = np.stack([c.chunk for c in cs]) - obs.joints[None, None, :]
            S = np.repeat(s_now[None], len(cs), 0)
            pred = self.wm.predict(S, A)
            commit = None
            if prev_best is not None and prev_best.cube >= 0:
                commit = np.array([1.0 if (c.cube == prev_best.cube and (c.bin == prev_best.bin or c.bin < 0
                                                                          or prev_best.bin < 0)) else 0.0 for c in cs])
            sc_ = score(s_now, pred, self.pc["weights"], unsorted_now, self.use_uncertainty, commit)
            if self.value is not None:
                v = self.value(pred["state16"]) - self.value(s_now[None])[0]
                sc_["value"] = v
                sc_["score"] = sc_["score"] + self.value_w * v
                sc_["terms"]["value"] = self.value_w * v
            pen = self.stall.penalties(cs)
            if pen.any():   # upgrade C: boredom penalty on the (kind, cube) that stalled
                sc_["score"] = sc_["score"] - pen
                sc_["terms"]["boredom"] = -pen
            return pred, sc_

        pred, sc_ = evaluate(cands)
        all_c += cands
        all_pred.append(pred)
        all_sc.append(sc_)
        for it in range(self.pc["cem_iters"]):
            tot = np.concatenate([s["score"] for s in all_sc])
            elite_idx = np.argsort(-tot)[: self.pc["cem_elite"]]
            elites = [all_c[k] for k in elite_idx]
            new = self.gen.resample(elites, obs, q_cmd, self.rng, n=16, scale=0.5 / (it + 1))
            if not new:
                break
            for k, c in enumerate(new):
                c.id = len(all_c) + k
            p2, s2 = evaluate(new)
            all_c += new
            all_pred.append(p2)
            all_sc.append(s2)
        cat = lambda key: np.concatenate([p[key] for p in all_pred])
        scores = {k: np.concatenate([s[k] for s in all_sc]) for k in all_sc[0] if k != "terms"}
        tnames = sorted({t for s in all_sc for t in s["terms"]})
        scores["terms"] = {t: np.concatenate([np.broadcast_to(s["terms"].get(t, 0.0), s["score"].shape)
                                              for s in all_sc]) for t in tnames}
        s8, s16 = cat("state8"), cat("state16")
        best = int(np.argmax(scores["score"]))
        order = np.argsort(-scores["score"])
        top = [(all_c[k], float(scores["score"][k]), s16[k], s8[k]) for k in order[:5]]
        if self.explore_eps > 0 and self.rng.random() < self.explore_eps:
            best = int(self.rng.integers(len(all_c)))
        return all_c[best], dict(cands=all_c, scores=scores, pred8=s8[best], pred16=s16[best], top=top,
                                 unc=scores["uncertainty"][best])

    def surprise_metric(self, pred8: np.ndarray, obs, g) -> float:
        """Max cube position error (m) between predicted (+8) and observed state, + held mismatch."""
        actual = state_from_obs(obs, g)
        pc = pred8[ROBOT_DIM:ROBOT_DIM + 21].reshape(3, CUBE_DIM)
        ac = actual[ROBOT_DIM:ROBOT_DIM + 21].reshape(3, CUBE_DIM)
        err = np.linalg.norm(pc[:, :3] - ac[:, :3], axis=1)
        held_mismatch = np.abs(pc[:, 3] - ac[:, 3])
        return float(np.max(err + 0.03 * held_mismatch))

    def run_episode(self, scfg: SceneConfig, episode_id: int = 0) -> dict:
        t_wall = time.time()
        cal = self.reset(scfg)
        sc = self.sc
        exe = self.pc["execute_steps"]
        prev_best = None
        slow = 0
        n_surprise = 0
        latencies = []
        retries = 0
        last_pred = None
        fresh = False
        history = []
        ckpt = getattr(self.wm, "checkpoint_id", None) if self.wm is not None else None
        if self.logger:
            self.logger.start_episode(episode_id)
        steps_done = 0
        n_observe = 0
        self.unseen_count = np.zeros(3, int)
        prev_held = np.zeros(3, bool)
        self.stall.reset()
        force_look = False
        for step in range(self.pc["max_plan_steps"]):
            obs, g = self.observe(fresh=fresh)
            fresh = False
            # surprise monitor: prediction made at the previous step for +8 vs what we see now
            surprise, sflag = 0.0, False
            if last_pred is not None:
                surprise = self.surprise_metric(last_pred, obs, g)
                thr = self.conformal.threshold(state_from_obs(obs, g)) if self.conformal is not None \
                    else self.threshold
                sflag = self.use_surprise and surprise > thr
            if sflag:
                n_surprise += 1
                slow = 2
                obs, g = self.observe(fresh=True)  # force a fresh observation, then replan immediately
            if obs.sorted_mask.all():
                break
            # active perception (fixed rule, identical in every mode): an unsorted cube that is neither
            # held nor seen for 10 observations (or unseen right after a failed grasp) -> fold the arm out of
            # the camera view, look again, and come back to the work pose instead of acting on a stale memory.
            unseen = (~obs.cube_visible) & (~obs.held) & (~obs.sorted_mask)
            self.unseen_count = np.where(unseen, self.unseen_count + 1, 0)
            failed_grasp = (self.sc.ctrl[5] < 0 and self.sc.joints()[5] < SPEC.jaw_empty and not obs.held.any())
            if self.mode == "full" and self.stall.update(
                    float(progress(state_from_obs(obs, g)[None], ~obs.sorted_mask)[0]),
                    (prev_best.kind, prev_best.cube, prev_best.bin) if prev_best is not None else None):
                history.append(dict(step=step, kind="stall", cube=-1, bin=-1, surprise=0.0, surprise_flag=False,
                                    latency_ms=0.0))
                force_look = self.stall.active and not obs.held.any() and self.stall.want_look()
            if (self.unseen_count >= 10).any() or (failed_grasp and unseen.any()) or force_look:
                force_look = False
                n_observe += 1
                if n_observe <= 12:
                    for _ in range(3):  # fold the arm out of the camera view
                        self._exec(self.builder.home(self.sc.ctrl.copy())[:exe])
                    self.observe(fresh=True)  # fresh look with nothing occluded (updates cube memory and bins)
                    for _ in range(3):  # back to the work pose (an in-distribution state for the world model)
                        self._exec(self.builder.build(self.sc.ctrl.copy(), [(self.work_q, 8)])[:exe])
                    self.unseen_count[:] = 0
                    last_pred = None
                    history.append(dict(step=step, kind="observe", cube=-1, bin=-1, surprise=0.0,
                                        surprise_flag=False, latency_ms=0.0))
                    steps_done = step + 1
                    continue
            if prev_held.any() and not obs.held.any() and not obs.sorted_mask[prev_held].all():
                retries += 1  # lost a cube that was not placed correctly -> will retry
            prev_held = obs.held.copy()
            t0 = time.perf_counter()
            best, info = self.plan(obs, g, prev_best)
            lat = (time.perf_counter() - t0) * 1000
            latencies.append(lat)
            chunk = best.chunk
            was_slow = slow > 0
            if slow > 0:  # surprise: execute at half speed
                q0 = sc.ctrl.copy()
                full = np.concatenate([q0[None], chunk], 0)
                tt = np.arange(1, exe + 1) * 0.5
                chunk = np.stack([np.array([np.interp(t, np.arange(len(full)), full[:, j]) for j in range(6)]) for t in tt])
                slow -= 1
            if self.on_decision is not None:  # analysis hook: scene is still in the pre-execution state
                self.on_decision(self, best, info, obs, g)
            ev = self._exec(chunk[:exe])
            steps_done = step + 1
            # a slowed chunk does not match its 8-step prediction, so skip the surprise check after it
            last_pred = info["pred8"] if (self.mode == "full" and not was_slow and self._speed_scale() > 0.999) else None
            prev_best = best
            rec = StepRecord(step=step, obs=obs, cands=info["cands"], scores=info["scores"], chosen=best,
                             pred_state8=info["pred8"], pred_state16=info["pred16"], top=info["top"],
                             surprise=surprise, surprise_flag=sflag, latency_ms=lat, phase=best.describe())
            history.append(dict(step=step, kind=best.kind, cube=best.cube, bin=best.bin, surprise=surprise,
                                surprise_flag=sflag, latency_ms=lat))
            if self.on_plan:
                self.on_plan(self, rec)
            if self.logger:
                self.logger.log(self._log_record(rec, scfg, episode_id, ckpt, chunk[:exe], ev, retries))
        # finish: go home
        if not self.cfg.get("_skip_home"):
            self._exec(self.builder.home(sc.ctrl.copy())[:16])
        gt_sorted = sc.gt_sorted()
        if gt_sorted is None:   # real hardware: final perceived state (confirmed by the operator in eval_real.py)
            gt_sorted = self.observe(fresh=True)[0].sorted_mask
        summary = dict(type="episode_summary", episode_id=episode_id, seed=scfg.seed, condition=scfg.condition,
                       scene_config_id=scfg.config_id(), mode=self.mode, checkpoint_id=ckpt,
                       success=bool(gt_sorted.all()), cubes_correct=int(gt_sorted.sum()),
                       plan_steps=steps_done, sim_time_s=float(sc.time), retries=retries,
                       estops=int(self.safety.counts["estop"]), collisions=sc.n_collisions(),
                       surprises=n_surprise, observe_actions=n_observe, stalls=self.stall.n_stalls, bins_moved=self.bins_moved,
                       disturbance=(self.disturber.info if self.disturber is not None else None), latency_mean_ms=float(np.mean(latencies)) if latencies else 0.0,
                       latency_p95_ms=float(np.percentile(latencies, 95)) if latencies else 0.0,
                       calib=cal, wall_s=time.time() - t_wall, history=history)
        if self.logger:
            self.logger.log({k: v for k, v in summary.items() if k != "history"})
            self.logger.close()
        return summary

    def _log_record(self, rec: StepRecord, scfg, episode_id, ckpt, executed, events, retries) -> dict:
        sc = self.sc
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
        after_obs, g = self.observe()
        return dict(episode_id=episode_id, scene_config_id=scfg.config_id(), condition=scfg.condition,
                    checkpoint_id=ckpt, mode=self.mode, step=rec.step, sim_time=sc.time,
                    observed_state=dict(joints=obs.joints, cube_pos=obs.cube_pos, held=obs.held,
                                        visible=obs.cube_visible, sorted=obs.sorted_mask, bins=obs.bin_xy),
                    candidates=cands, chosen_candidate_id=rec.chosen.id, chosen=rec.chosen.to_log(),
                    predicted_state_summary=pred, executed_actions=executed,
                    actual_state_after=dict(cube_pos=after_obs.cube_pos, held=after_obs.held,
                                            sorted=after_obs.sorted_mask),
                    explanation=explain(rec.cands, rec.scores, rec.chosen.id, self.pc["weights"],
                                        self.use_uncertainty, self.mode),
                    prediction_error=rec.surprise, surprise_flag=rec.surprise_flag, latency_ms=rec.latency_ms,
                    safety_events=sorted(set(events)), retries=retries)
