"""Bridge: VisorAgent callbacks -> telemetry bus (JointState, Frame, PerceptionState, Decision, Outcome, markers).

Attach with ``TelemetryBridge(agent, bus).attach()``; works for every backend (sim, mock, real) because it only uses
the agent, its backend and its estimator. Frames are rendered/captured every ``frame_every`` control steps.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from visor.data.dataset import CUBE_DIM, ROBOT_DIM
from visor.perception.wrist_estimator import LANDING
from visor.profile import V4
from visor.telemetry import schema as S
from visor.telemetry.live import joint_msg, picture_msg

TERM_NAMES = ("progress", "grasp", "place", "collision", "drop", "uncertainty", "commit", "value", "stall", "info")


def _r(x, n=4):
    return [round(float(v), n) for v in np.asarray(x).ravel()]


def score_terms(agent, scores: dict, k: int) -> dict:
    """Signed contribution of every score term for candidate k (what the planner actually added up)."""
    if scores is None:
        return {}
    if "terms" in scores:                          # upgrade I: the scorer reports its own breakdown
        return {t: round(float(v[k]), 4) for t, v in scores["terms"].items()}
    w = agent.pc["weights"]
    out = dict(progress=w["progress"] * scores["dprogress"][k], grasp=w["grasp"] * scores["p_grasp"][k],
               place=w["place"] * scores["p_place"][k], collision=-w["collision"] * scores["p_collision"][k],
               drop=-w["drop"] * scores["p_drop"][k],
               uncertainty=-w["uncertainty"] * scores["uncertainty"][k] if agent.use_uncertainty else 0.0)
    return {t: round(float(v), 4) for t, v in out.items()}


class TelemetryBridge:
    def __init__(self, agent, bus, frame_every: int = 2, jpeg_quality: int = 75, frame_size=(480, 360),
                 n_futures: int = 3, wrist: bool = True):
        self.agent = agent
        self.bus = bus
        self.frame_every = frame_every
        self.q = jpeg_quality
        self.size = frame_size
        self.n_futures = n_futures
        self.wrist = wrist
        self.k = 0
        self.step = -1
        self.last_pred8 = None
        self.prev_held = np.zeros(3, bool)
        self.last_overlay: dict = {}
        self._prev_cb = None
        self._prev_plan = None
        self.last_rgb: dict = {}       # newest pictures the agent itself has taken (nothing is captured twice)
        # physical arm: asking the queueing backend for its state would first execute the queue, i.e. stop the arm for the
        # display. The rig below it is read instead, and decisions are published by a thread while the arm moves.
        from visor.hw.backend import HardwareBackend, StreamHardwareBackend
        be = agent.sc.inner if isinstance(agent.sc, StreamHardwareBackend) else agent.sc          # (shadow mode has a wrapper of its own)
        self.rig = be if isinstance(be, HardwareBackend) and be.source == "real" else None
        self.feed = getattr(be, "feed", None)          # visor.telemetry.live.LiveFeed: state and pictures without the control loop
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="telemetry") if self.rig is not None else None
        self._late = None

    # ------------------------------------------------------------------ wiring
    def attach(self) -> "TelemetryBridge":
        self._prev_cb, self._prev_plan = self.agent.on_control_step, self.agent.on_plan

        def on_ctrl(agent):
            if self._prev_cb:
                self._prev_cb(agent)
            self.on_control_step(agent)

        def on_plan(agent, rec):
            if self._prev_plan:
                self._prev_plan(agent, rec)
            self.on_plan(agent, rec)
        self.agent.on_control_step = on_ctrl
        if self.rig is not None:               # the decision is shown when it is taken, not after it has been carried out
            self.agent.on_decided = self._decided
        else:
            self.agent.on_plan = on_plan
        self.agent.on_final = self._final
        self.agent.on_event = self.on_event
        return self

    def _decided(self, agent, rec) -> None:
        self.wait()
        self._late = self._pool.submit(self.on_plan, agent, rec)

    def wait(self) -> None:
        """Until the last decision is published. A mistake in the display must not end a run of the arm: it is only reported."""
        f, self._late = self._late, None
        if f is not None and f.exception() is not None:
            print(f"[telemetry] decision not shown: {f.exception()!r}")

    def _final(self, agent, obs) -> None:
        self.wait()
        self.publish_perception(agent, obs, self.step, final=True)
        if self._pool is not None:
            self._pool.shutdown(wait=False)

    def on_event(self, agent, kind: str, e: dict) -> None:
        """Camera mode events of the agent (fallback, release gate, grasp check) become markers."""
        if kind == "mode_fallback":
            self.bus.publish(S.ModeEvent(t=e["t"], step=self.step, to=e["to"], reason=str(e["reason"]),
                                         age_ms=float(e["age_ms"]), checkpoint=str(e.get("checkpoint") or "")))
            self.marker("mode_fallback", f"wrist camera {e['reason']}: overhead only")
        elif kind == "release_gate" and e["action"] != "open":
            self.marker("release_gate", f"would land {e['verdict']}: {e['action']}")
        elif kind == "nudge":
            self.marker("nudge", f"cube{e['cube']}: no room for the fingers, dragged free")
        elif kind == "empty_grasp":
            self.marker("empty_grasp", f"cube{e['cube']}: closed on nothing, once more from another side")
        elif kind == "grasp_check":
            self.marker("grasp_check", str(e["verdict"]))

    def marker(self, kind: str, label: str = "") -> None:
        self.bus.publish(S.Marker(kind=kind, label=label, step=self.step, t=self.agent.sc.time))

    # ------------------------------------------------------------------ 20 Hz
    def on_control_step(self, agent) -> None:
        be = agent.sc
        if self.rig is not None:
            self._real_step(agent)
            return
        st = be.robot_state()
        msg = S.JointState(t=float(st.t), step=self.step, q=_r(st.q), qd=_r(st.qd), q_cmd=_r(be.ctrl), load=_r(st.load),
                           current=_r(st.current, 3), temperature=_r(st.temperature, 1), voltage=_r(st.voltage, 2))
        tw = getattr(agent, "twin_q", None)       # real/shadow mode: the twin's expected pose
        if tw is not None:
            msg.twin_q = _r(tw)
            p1, _ = be.ik.fk(np.asarray(tw)[:5])
            p2, _ = be.ik.fk(st.q[:5])
            msg.twin_divergence_mm = round(float(np.linalg.norm(p1 - p2) * 1000), 2)
        self.bus.publish(msg)
        self.k += 1
        if self.k % self.frame_every == 0:
            self.publish_frames(agent)

    def _real_step(self, agent) -> None:
        """Without a feed (scripts/run_real.py) the control loop still publishes, but only what the rig already holds."""
        if self.feed is not None:
            self.feed.step, self.feed.overlay = self.step, self.last_overlay
            return
        st = self.rig.robot_state()
        self.bus.publish(joint_msg(st, self.step, self.rig.ctrl))
        self.k += 1
        if self.k % self.frame_every:
            return
        for cam, dev in (("overhead", self.rig.camera), ("wrist", self.rig.wrist if agent.camera_mode == "overhead_wrist" else None)):
            if dev is None:
                continue
            try:
                f = dev.read()
            except Exception:
                continue
            if f is not None:
                self.bus.publish(picture_msg(cam, f.rgb, f.t, f.t, self.step, 640 if cam == "overhead" else 480, self.q, self.last_overlay if cam == "overhead" else None))

    def publish_frames(self, agent) -> None:
        be = agent.sc
        t = be.time
        if V4 and not getattr(be, "use_depth", True):
            self._publish_webcams(agent, t)
            return
        if getattr(be, "scene", None) is not None and hasattr(be.scene, "render") and be.source == "sim":
            rgb = be.scene.render("overhead", 640, 480)
        else:
            rgb, _ = be.observe_camera()
        small = cv2.resize(rgb, self.size, interpolation=cv2.INTER_AREA)
        jpg = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, self.q])[1]
        self.bus.publish(S.Frame(t=t, step=self.step, camera="overhead", jpeg=jpg.tobytes(), w=self.size[0],
                                 h=self.size[1], overlay=self.last_overlay))
        if self.wrist and getattr(be, "scene", None) is not None:
            w = be.scene.render("wrist_cam", 240, 180)
            jw = cv2.imencode(".jpg", cv2.cvtColor(w, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, self.q])[1]
            self.bus.publish(S.Frame(t=t, step=self.step, camera="wrist", jpeg=jw.tobytes(), w=240, h=180))

    def _publish_webcams(self, agent, t: float) -> None:
        """v4: the pictures of the active cameras, as the agent's own cameras deliver them."""
        be = agent.sc
        sim = getattr(be, "source", "") == "sim"          # the twin: an extra look must not touch the agent's frame queue
        shots = dict(overhead=(lambda: be.scene.observe_camera()[0]) if sim else (lambda: be.observe_camera()[0]))
        if agent.camera_mode == "overhead_wrist":
            shots["wrist"] = be.scene.observe_wrist if sim else (lambda: getattr(be.observe_wrist(), "rgb", None))
        for cam, take in shots.items():
            rgb = take()
            if rgb is None:
                continue
            h, w = rgb.shape[:2]
            W = self.size[0] if cam == "overhead" else min(w, 480)
            H = round(W * h / w)
            img = rgb if (w, h) == (W, H) else cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)
            jpg = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, self.q])[1]
            self.bus.publish(S.Frame(t=t, step=self.step, camera=cam, jpeg=jpg.tobytes(), w=W, h=H,
                                     overlay=self.last_overlay if cam == "overhead" else {}))

    @staticmethod
    def _twin(agent) -> dict:
        tw = getattr(agent, "twin", None)
        last = tw.last if tw is not None else None
        return dict(twin_link_mm=list(last["link_mm"]), twin_cube_mm=list(last["cube_mm"])) if last else {}

    # ------------------------------------------------------------------ per decision
    def on_plan(self, agent, rec) -> None:
        self.step = rec.step
        be = agent.sc
        t = be.time
        obs = rec.obs
        self.publish_perception(agent, obs, rec.step)
        # ---- outcome of the previous prediction
        if self.last_pred8 is not None:
            pc = self.last_pred8[ROBOT_DIM:ROBOT_DIM + 21].reshape(3, CUBE_DIM)[:, :3]
            self.bus.publish(S.Outcome(t=t, step=rec.step, predicted_cubes=[_r(p) for p in pc],
                                       actual_cubes=[_r(p) for p in obs.cube_pos],
                                       prediction_error_m=round(float(rec.surprise), 5),
                                       threshold_m=round(float(agent.threshold), 5), surprise=bool(rec.surprise_flag),
                                       phase=rec.phase, **self._twin(agent)))
            if rec.surprise_flag:
                self.marker("surprise", f"prediction error {rec.surprise * 1000:.0f} mm")
        self.last_pred8 = rec.pred_state8
        # ---- decision
        sc_ = rec.scores
        cands = []
        g0 = _r(be.ik.fk(obs.joints[:5])[0])
        for k, c in enumerate(rec.cands):
            d = S.Candidate(id=int(c.id), kind=c.kind, cube=int(c.cube), bin=int(c.bin))
            if sc_ is not None:
                d.score = round(float(sc_["score"][k]), 4)
                d.terms = score_terms(agent, sc_, k)
                d.p_grasp, d.p_place = round(float(sc_["p_grasp"][k]), 3), round(float(sc_["p_place"][k]), 3)
                d.p_collision, d.p_drop = round(float(sc_["p_collision"][k]), 3), round(float(sc_["p_drop"][k]), 3)
                d.uncertainty = round(float(sc_["uncertainty"][k]), 5)
                d.source = getattr(c, "source", "generator")
                d.params = {k_: round(float(v_), 4) for k_, v_ in (c.params or {}).items()
                            if isinstance(v_, (int, float, np.floating))}
                if c.chunk is not None:
                    d.path = [g0] + [_r(be.ik.fk(np.asarray(c.chunk[j])[:5])[0]) for j in (3, 7, 11, 15)]
                if "value" in sc_:
                    d.value = round(float(sc_["value"][k]), 3)
            cands.append(d)
        order = np.argsort([-c.score for c in cands]) if sc_ is not None else np.arange(len(cands))
        chosen = int(rec.chosen.id)
        runner = next((cands[i].id for i in order if cands[i].id != chosen), -1)
        futures = []
        g_now = be.ik.fk(obs.joints[:5])[0]
        for (c, sco, s16, s8) in (rec.top[: self.n_futures] if rec.top else []):
            traj = [obs.cube_pos, s8[ROBOT_DIM:ROBOT_DIM + 21].reshape(3, CUBE_DIM)[:, :3],
                    s16[ROBOT_DIM:ROBOT_DIM + 21].reshape(3, CUBE_DIM)[:, :3]]
            futures.append(S.Future(candidate_id=int(c.id), score=round(float(sco), 4),
                                    cube_traj=[[_r(p) for p in ct] for ct in traj],
                                    gripper_traj=[_r(g_now), _r(s8[6:9]), _r(s16[6:9])],
                                    joint_traj=[_r(q, 3) for q in np.asarray(c.chunk)[::3]]))
        if not futures and rec.chosen.chunk is not None:
            futures.append(S.Future(candidate_id=chosen, score=0.0,
                                    joint_traj=[_r(q, 3) for q in np.asarray(rec.chosen.chunk)[::3]]))
        reason = getattr(rec, "reason", "") or self._reason(agent, rec, cands, chosen, runner)
        ev = {}
        if sc_ is not None:
            kk = next(i for i, c in enumerate(cands) if c.id == chosen) if any(c.id == chosen for c in cands) else 0
            ev = dict(grasp=cands[kk].p_grasp, place=cands[kk].p_place, collision=cands[kk].p_collision,
                      drop=cands[kk].p_drop)
        self.bus.publish(S.Decision(t=t, step=rec.step, candidates=cands, chosen=chosen, runner_up=int(runner),
                                    reason=reason, futures=futures, events=ev,
                                    uncertainty=cands[kk].uncertainty if sc_ is not None else 0.0,
                                    latency_ms=round(float(rec.latency_ms), 1), mode=agent.mode, phase=rec.phase,
                                    why=getattr(rec.chosen, "why", "") or "",
                                    pipelined=bool(rec.pipelined), timing=dict(getattr(agent, "timing", {}))))
        # ---- overlay for the camera panel: detections + projected imagined cube paths (pixel coords)
        self.last_overlay = self._overlay(agent, obs, futures)
        # ---- markers
        if obs.held.any() and not self.prev_held.any():
            self.marker("grasp", rec.phase)
        if self.prev_held.any() and not obs.held.any():
            self.marker("place" if obs.sorted_mask.sum() > 0 else "drop", rec.phase)
        self.prev_held = obs.held.copy()

    def publish_perception(self, agent, obs, step: int, final: bool = False) -> None:
        age = getattr(agent, "unseen_count", np.zeros(3, int))
        cubes = [S.CubeEstimate(pos=_r(obs.cube_pos[i]), yaw=round(float(obs.cube_yaw[i]), 3),
                                visible=bool(obs.cube_visible[i]), held=bool(obs.held[i]),
                                sorted=bool(obs.sorted_mask[i]), age=int(age[i]),
                                sigma_mm=float(obs.extra.get("sigma_mm", [2.0] * 3)[i]) if obs.extra else 2.0)
                 for i in range(3)]
        est = getattr(agent, "est", None)
        self.bus.publish(S.PerceptionState(t=agent.sc.time, step=step, cubes=cubes, bins=[_r(b) for b in obs.bin_xy],
                                           base_pose=_r(est.base) if est is not None else [],
                                           contact=str(obs.extra.get("contact", "none")) if obs.extra else "none", final=final))
        self.publish_wrist(agent, obs, step)

    def publish_wrist(self, agent, obs, step: int) -> None:
        wf = getattr(agent, "wrist", None)
        w = obs.extra.get("wrist") if obs.extra else None
        if wf is None or w is None or wf.last is None:
            return
        W, f = wf.last, agent.wrist_frame
        self.bus.publish(S.WristState(
            t=agent.sc.time, step=step, visible=[bool(v) for v in w["visible"]],
            offset_mm=[_r(1000 * o, 1) for o in np.asarray(w["offset"])], sigma_mm=_r(1000 * np.asarray(w["sigma"]), 2),
            shift_mm=_r(w["shift_mm"], 2), used=[bool(v) for v in w["used"]], held=_r(w["held"], 2),
            rim=LANDING[W.rim] if W.rim >= 0 else "", clear_mm=round(float(W.clear_mm), 1), target=int(W.target),
            age_ms=round(1000 * max(0.0, agent.sc.time - f.t), 1) if f is not None else 0.0,
            latency_ms=round(float(W.ms), 1), notes=list(wf.notes), outlines=wf.est.outlines(W), axis=wf.est.axis_uv(),
            pos=[_r(p) if v else [] for p, v in zip(W.pos, W.visible)], overhead=[_r(p) for p in w.get("overhead", [])]))

    def _reason(self, agent, rec, cands, chosen, runner) -> str:
        from visor.planning.explain import explain
        if rec.scores is not None:
            return explain(rec.cands, rec.scores, rec.chosen.id, agent.pc["weights"], agent.use_uncertainty,
                           agent.mode)["reason"]
        if rec.scores is None:
            return f"{agent.mode}: {rec.chosen.describe()}"
        c = next((x for x in cands if x.id == chosen), None)
        r = next((x for x in cands if x.id == runner), None)
        if c is None or r is None:
            return rec.chosen.describe()
        diff = {k: c.terms.get(k, 0) - r.terms.get(k, 0) for k in c.terms}
        top = max(diff, key=lambda k: diff[k]) if diff else "score"
        return (f"{rec.chosen.describe()}: beats runner-up ({r.kind} {'cube%d' % r.cube if r.cube >= 0 else ''}"
                f"{' bin%d' % r.bin if r.bin >= 0 else ''}) by {c.score - r.score:.2f}, mostly {top} ({diff.get(top, 0):+.2f})")

    def _overlay(self, agent, obs, futures) -> dict:
        est = getattr(agent, "est", None)
        if est is None or not hasattr(est, "project"):
            return {}
        sx, sy = self.size[0] / est.cam["w"], self.size[1] / est.cam["h"]

        def px(p_base):
            pw = est.base_to_world(np.asarray(p_base, float))
            uv = est.project(pw)
            return [round(float(uv[..., 0] * sx), 1), round(float(uv[..., 1] * sy), 1)]
        dets = [dict(cube=i, uv=px(obs.cube_pos[i]), visible=bool(obs.cube_visible[i]), held=bool(obs.held[i]))
                for i in range(3)]
        bins = [dict(bin=j, uv=px(np.r_[obs.bin_xy[j], 0.0])) for j in range(3)]
        paths = []
        for f in futures:
            for i in range(3):
                pts = [px(ct[i]) for ct in f.cube_traj]
                if len(pts) > 1 and np.linalg.norm(np.subtract(pts[-1], pts[0])) > 2:
                    paths.append(dict(candidate=f.candidate_id, cube=i, uv=pts, score=f.score))
        return dict(dets=dets, bins=bins, paths=paths)
