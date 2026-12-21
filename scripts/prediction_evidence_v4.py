"""Future-prediction evidence: imagined futures vs what physically happens.

At planning decisions in held-out (validation-seed, not test) scenes we snapshot the simulator, then
*execute several of the candidates the planner imagined* (the chosen one and alternatives) from that exact
state, record the true outcome, and restore. This compares the world model's prediction for each candidate
against reality, including counterfactual candidates that were never executed in the episode itself.

Per camera mode. In overhead_wrist the same snapshots also compare the cube positions before and after the wrist
camera's correction, and the model's error with both.

Outputs:
  results/v4/prediction_evidence_<mode>.json          aggregate counterfactual accuracy
  docs/images/v4/prediction_<mode>_correct.png        a decision where divergent futures were predicted correctly
  docs/images/v4/prediction_<mode>_incorrect.png      the worst miss (largest error / confident wrong event)

python scripts/prediction_evidence_v4.py [--scenes 14] [--camera-mode overhead_only]
"""
import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from visor.data.dataset import CUBE_DIM, ROBOT_DIM, events_in_window, state_ext, state_from_obs, state_wrist
from visor.data.expert import gt_observation
from visor.modes import add_mode_arg, apply_mode, load_mode
from visor.planning.mpc import VisorAgent
from visor.sim.randomize import sample_scene
from visor.sim.scene import Scene, make_reach_check

EV = ["grasp", "place", "collision", "drop"]
COLORS = ["#ffffff", "#36c5f0", "#f2a33a", "#b07cff", "#7bd88f"]
SEED0 = 870000  # validation range, never a test seed


TOUCH = {"model": None, "cm": np.zeros((4, 4), int)}


def run_candidate(agent, chunk):
    """Execute a 16-step chunk through the safety filter; return true states (+8, +16) and events."""
    sc = agent.sc
    held, inb, coll = [sc.held().copy()], [sc.in_bin().copy()], []
    out = {}
    for k, t in enumerate(chunk):
        safe, _ = agent.safety.filter(sc.ctrl, t)
        info = sc.step(safe)
        if TOUCH["model"] is not None and sc.ctrl[5] < 0.0:   # contact type while the jaw is commanded closed
            rs = sc.robot_state()
            p = TOUCH["model"].probs(rs.q[5], sc.ctrl[5], rs.qd[5], rs.load[5], sc.ik.fk(sc.joints()[:5])[0][2])
            TOUCH["cm"][sc.scene.jaw_contact_type(), int(np.argmax(p))] += 1
        coll.append(bool(info.get("collision", False)) if isinstance(info, dict) else False)
        held.append(sc.held().copy())
        inb.append(sc.in_bin().copy())
        if k + 1 in (8, 16):
            o = gt_observation(sc)
            out[k + 1] = state_from_obs(o, sc.ik.fk(sc.joints()[:5])[0])
    ev = events_in_window(np.array(held), np.array(inb), np.array(coll), 0, h=len(chunk))
    return out, ev


def cubes(S):
    return S[ROBOT_DIM:ROBOT_DIM + 21].reshape(3, CUBE_DIM)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=14)
    ap.add_argument("--per_decision", type=int, default=4, help="candidates executed per decision")
    ap.add_argument("--every", type=int, default=1, help="analyse every n-th decision")
    add_mode_arg(ap)
    a = ap.parse_args()
    from visor.paths import load_config
    from visor.perception.touch import TouchSensor
    pack, cfg, wm, _ = load_mode(apply_mode(load_config("config.yaml"), a.camera_mode))
    mode = pack.mode
    cfg["_skip_home"] = True
    TOUCH["model"] = TouchSensor.load(str(pack.file("touch.pt")))
    vh = None                                            # the value head is switched off in v3
    sc = Scene()
    rc = make_reach_check(sc)
    conds = ["standard", "layout", "lighting", "surface", "base_relocation", "combined"]
    cfg = dict(cfg, planner=dict(cfg["planner"], early_look=False))     # counterfactuals start from the decision state
    cases = []  # one row per executed candidate
    decisions = []

    for n in range(a.scenes):
        seed = SEED0 + n
        scfg = sample_scene(seed, conds[n % len(conds)], rc)
        agent = VisorAgent(sc, cfg, wm, mode="full", seed=seed)
        counter = {"k": 0}

        def hook(ag, best, info, obs, g, scfg=scfg):
            counter["k"] += 1
            if counter["k"] % a.every or not info.get("top"):
                return
            # distinct alternatives: chosen first, then the best-scoring candidate of each other (kind, cube)
            picks, seen = [best], {(best.kind, best.cube, best.bin)}
            order = np.argsort(-info["scores"]["score"])
            for k in order:
                c = info["cands"][k]
                key = (c.kind, c.cube, c.bin)
                if key not in seen:
                    seen.add(key)
                    picks.append(c)
                if len(picks) >= a.per_decision:
                    break
            s_now = state_from_obs(obs, g)
            A = np.stack([c.chunk for c in picks]) - obs.joints[None, None, :]
            R = sc.ik.fk(np.asarray(obs.joints)[:5])[1]
            s_in = state_wrist(obs, g, R) if wm.mcfg.get("wrist_feats") else state_ext(obs, g)      # what the planner feeds the model
            pred = wm.predict(np.repeat(s_in[None], len(picks), 0), A)
            if ag.ev_cal is not None:
                pred = dict(pred, events=ag.ev_cal(pred["events"]))
            idx = {id(c): int(np.flatnonzero([cc is c for cc in info["cands"]])[0]) for c in picks}
            snap = sc.snapshot()
            saf = (ag.safety.estop, dict(ag.safety.counts))  # the only mutable safety-filter state
            sp = sc.specs["overhead"]
            img = sc.lens["overhead"](sc.render(sp.mj_name, sp.w, sp.h))      # the webcam picture without noise: matches est.project
            true_now = state_from_obs(gt_observation(sc), sc.ik.fk(sc.joints()[:5])[0])
            # same candidates predicted from the TRUE simulator state: isolates dynamics error from perception error
            before = (obs.extra.get("wrist") or {}).get("overhead")
            if before is not None:                              # the same decision without the wrist camera's corrections
                b = s_in.copy()
                b[ROBOT_DIM:ROBOT_DIM + 21].reshape(3, CUBE_DIM)[:, :3] = before
                pred_b = wm.predict(np.repeat(b[None], len(picks), 0), A)
            t_full = np.concatenate([true_now, s_in[36:]])
            pred_gt = wm.predict(np.repeat(t_full[None], len(picks), 0), np.stack([c.chunk for c in picks]) - true_now[None, None, :6])
            perc_err_mm = float(1000 * np.linalg.norm(cubes(s_now)[:, :3] - cubes(true_now)[:, :3], axis=1).max())
            held_mismatch = bool((cubes(s_now)[:, 3] > 0.5).tolist() != (cubes(true_now)[:, 3] > 0.5).tolist())
            dec = dict(scene=n, seed=seed, condition=scfg.condition, step=counter["k"], img=img, rows=[],
                       est=lite(ag.est), base_true=scfg.base)
            for j, c in enumerate(picks):
                sc.restore(snap)
                ag.safety.estop, ag.safety.counts = saf[0], dict(saf[1])
                true, ev = run_candidate(ag, c.chunk)
                pc, tc, c0 = cubes(pred["state16"][j]), cubes(true[16]), cubes(true_now)
                moved = (np.linalg.norm(tc[:, :3] - c0[:, :3], axis=1) > 0.005) | \
                        (np.linalg.norm(pc[:, :3] - c0[:, :3], axis=1) > 0.005)
                err = np.linalg.norm(pc[:, :3] - tc[:, :3], axis=1)
                p_ev = pred["events"][j]
                tmov = np.linalg.norm(tc[:, :3] - c0[:, :3], axis=1) > 0.005  # truly moving (test-set definition)
                err_gt = np.linalg.norm(cubes(pred_gt["state16"][j])[:, :3] - tc[:, :3], axis=1)
                extra = {}
                if before is not None:
                    e_b = np.linalg.norm(cubes(pred_b["state16"][j])[:, :3] - tc[:, :3], axis=1)
                    used = np.asarray(obs.extra["wrist"]["used"])
                    base = [1000 * np.linalg.norm(np.asarray(x)[:, :2] - cubes(true_now)[:, :2], axis=1) for x in (before, obs.cube_pos)]
                    extra = dict(err16_overhead_only_mm=[float(1000 * x) for x in e_b[tmov]], wrist_used=used.tolist(),
                                 position_err_overhead_mm=base[0].tolist(), position_err_fused_mm=base[1].tolist())
                row = dict(scene=n, step=counter["k"], chosen=j == 0, kind=c.kind, cube=c.cube, bin=c.bin,
                           label=c.describe(), score=float(info["scores"]["score"][idx[id(c)]]),
                           err16_all_mm=float(1000 * err.max()),
                           err16_moving_mm=float(1000 * err[moved].max()) if moved.any() else None,
                           err8_all_mm=float(1000 * np.linalg.norm(cubes(pred["state8"][j])[:, :3] - cubes(true[8])[:, :3], axis=1).max()),
                           p_events=[float(x) for x in p_ev], true_events=[int(x) for x in ev],
                           p_events_from_true_state=[float(x) for x in pred_gt["events"][j]],
                           err16_truly_moving_mean_mm=[float(1000 * x) for x in err[tmov]],
                           err16_truly_moving_mean_mm_from_true_state=[float(1000 * x) for x in err_gt[tmov]],
                           perception_err_mm=perc_err_mm, perceived_held_mismatch=held_mismatch,
                           unc=float(pred["uncertainty"][j]),
                           v_pred16=float(vh(pred["state16"][j][None])[0]) if vh else None,
                           v_true16=float(vh(true[16][None])[0]) if vh else None,
                           pred_cubes=pc[:, :3].tolist(), true_cubes=tc[:, :3].tolist(), now_cubes=c0[:, :3].tolist(),
                           chunk=c.chunk.tolist(), **extra)
                dec["rows"].append(row)
                cases.append(row)
            sc.restore(snap)
            ag.safety.estop, ag.safety.counts = saf[0], dict(saf[1])
            decisions.append(dec)

        agent.on_decision = hook
        s = agent.run_episode(scfg, episode_id=n)
        print(f"scene {n} ({scfg.condition}): success={s['success']} sorted={s['cubes_correct']} "
              f"decisions analysed={sum(d['scene'] == n for d in decisions)}", flush=True)

    # ---------------------------------------------------------------- aggregate
    def ev_stats(rows):
        out = {}
        for k, e in enumerate(EV):
            p = np.array([r["p_events"][k] for r in rows])
            t = np.array([r["true_events"][k] for r in rows])
            out[e] = dict(n_true=int(t.sum()), acc_at_0p5=float(((p > 0.5) == t).mean()),
                          tp=int(((p > 0.5) & (t == 1)).sum()), fp=int(((p > 0.5) & (t == 0)).sum()),
                          fn=int(((p <= 0.5) & (t == 1)).sum()))
        return out

    def err_stats(rows):
        m = [r["err16_moving_mm"] for r in rows if r["err16_moving_mm"] is not None]
        tm = [x for r in rows for x in r["err16_truly_moving_mean_mm"]]
        tg = [x for r in rows for x in r["err16_truly_moving_mean_mm_from_true_state"]]
        return dict(n=len(rows), n_with_moving_cube=len(m),
                    truly_moving_cube_err16_mm_mean=float(np.mean(tm)) if tm else None,
                    truly_moving_cube_err16_mm_mean_from_true_state=float(np.mean(tg)) if tg else None,
                    truly_moving_cube_err16_mm_median=float(np.median(tm)) if tm else None,
                    truly_moving_cube_err16_mm_median_from_true_state=float(np.median(tg)) if tg else None,
                    n_truly_moving_cubes=len(tm),
                    decisions_with_held_mismatch=int(sum(r["perceived_held_mismatch"] for r in rows)),
                    moving_err16_mm_median=float(np.median(m)) if m else None,
                    moving_err16_mm_p90=float(np.percentile(m, 90)) if m else None,
                    frac_moving_err16_below_10mm=float(np.mean(np.array(m) < 10)) if m else None)

    chosen = [r for r in cases if r["chosen"]]
    alt = [r for r in cases if not r["chosen"]]
    # does the model's ranking agree with reality? among executed alternatives at one decision,
    # check that the candidate predicted to grasp/place actually does and the others don't.
    first = [r for r in cases if r["chosen"] and "wrist_used" in r]
    agg = dict(camera_mode=mode, checkpoint=wm.checkpoint_id, scenes=a.scenes, seeds=[SEED0, SEED0 + a.scenes - 1],
               n_decisions=len(decisions), n_executed_candidates=len(cases),
               chosen=dict(err_stats(chosen), events=ev_stats(chosen)),
               counterfactual=dict(err_stats(alt), events=ev_stats(alt)),
               note="counterfactual = candidates the planner imagined but did not choose, executed from a "
                    "simulator snapshot of the same state; error = max over cubes of |predicted - true| at +16")

    # ---------------------------------------------------------------- pick examples
    def dec_quality(d):
        rows = d["rows"]
        kinds = {r["kind"] for r in rows}
        errs = [r["err16_all_mm"] for r in rows]
        ev_ok = all(((np.array(r["p_events"]) > 0.5) == np.array(r["true_events"])).all() for r in rows)
        any_event = any(sum(r["true_events"][:2]) for r in rows)
        any_move = sum(r["err16_moving_mm"] is not None for r in rows)
        return dict(good=ev_ok and max(errs) < 10 and len(kinds) >= 2 and any_move >= 2, any_event=any_event,
                    maxerr=max(errs))

    good = [d for d in decisions if dec_quality(d)["good"]]
    good.sort(key=lambda d: (-dec_quality(d)["any_event"], dec_quality(d)["maxerr"]))

    def badness(r):
        wrong = np.abs((np.array(r["p_events"]) > 0.5).astype(float) - np.array(r["true_events"]))
        conf = np.abs(np.array(r["p_events"]) - 0.5) * 2
        return r["err16_all_mm"] + 60.0 * float((wrong * conf).max())

    worst = max(cases, key=badness) if cases else None
    out_dir = Path("docs/images/v4")
    out_dir.mkdir(parents=True, exist_ok=True)
    if good:
        figure(good[0], out_dir / f"prediction_{mode}_correct.png",
               "Correct: divergent imagined futures match what happened")
        agg["example_correct"] = {k: v for k, v in good[0].items() if k not in ("img", "est", "rows")}
        agg["example_correct"]["rows"] = [{k: v for k, v in r.items() if k != "chunk"} for r in good[0]["rows"]]
    if worst is not None:
        d = next(d for d in decisions if any(r is worst for r in d["rows"]))
        figure(d, out_dir / f"prediction_{mode}_incorrect.png",
               "Incorrect: the model's worst miss in these scenes", highlight=worst)
        agg["example_incorrect"] = {k: v for k, v in worst.items() if k != "chunk"}
    agg["n_good_decisions"] = len(good)
    if first:                                                  # same snapshots, with and without the wrist camera's corrections
        m = [(r["err16_overhead_only_mm"], r["err16_truly_moving_mean_mm"]) for r in first]
        b4, af = [x for a_, _ in m for x in a_], [x for _, b_ in m for x in b_]
        pos = [(x, y) for r in first for x, y, u in zip(r["position_err_overhead_mm"], r["position_err_fused_mm"], r["wrist_used"]) if u]
        agg["wrist_informed"] = dict(decisions=len(first), moving_cubes=len(af), model_err16_overhead_mm=float(np.mean(b4)), model_err16_fused_mm=float(np.mean(af)),
                                     corrected_positions=len(pos), position_err_overhead_mm=float(np.mean([x for x, _ in pos])), position_err_fused_mm=float(np.mean([y for _, y in pos])),
                                     note="position error in the true base frame, so it contains the calibration error of the arm, which the wrist camera follows on purpose")
    cm = TOUCH["cm"]
    agg["touch_contact_type"] = dict(classes=["none", "cube", "bin_wall", "table"], confusion_true_x_pred=cm.tolist(),
                                     accuracy=float(np.trace(cm) / max(1, cm.sum())), n_steps=int(cm.sum()),
                                     note="every control step with the jaw commanded closed, all executed candidates")
    vp = np.array([r["v_pred16"] for r in cases if r.get("v_pred16") is not None])
    vt = np.array([r["v_true16"] for r in cases if r.get("v_true16") is not None])
    if len(vp) > 2:
        agg["value_head"] = dict(corr_pred_vs_true16=float(np.corrcoef(vp, vt)[0, 1]),
                                 mae=float(np.abs(vp - vt).mean()), n=int(len(vp)),
                                 note="V of the predicted +16 state vs V of the true +16 state (same value head)")
    Path("results/v4").mkdir(parents=True, exist_ok=True)
    json.dump(agg, open(f"results/v4/prediction_evidence_{mode}.json", "w"), indent=1)
    json.dump([{k: v for k, v in r.items() if k != "chunk"} for r in cases],
              open(f"logs/prediction_cases_{mode}.json", "w"))
    print(json.dumps({k: v for k, v in agg.items() if not k.startswith("example")}, indent=1))


def lite(est):
    """What the figures need of the estimator (base_to_world, project), without a deep copy per decision: copying the
    whole estimator at every decision ran out of memory after about 260 decisions."""
    e = copy.copy(est)
    for k in ("base", "cam", "t", "R", "f", "off"):
        if hasattr(est, k):
            setattr(e, k, copy.deepcopy(getattr(est, k)))
    return e


def figure(d, path, title, highlight=None):
    """Overhead image at the decision; for each executed candidate: gripper path, predicted (+16, hollow)
    and true (+16, filled) cube positions; table of predicted event probabilities vs outcome."""
    from visor.control.ik import IKSolver

    ik = IKSolver()
    est = d["est"]
    rows = d["rows"]
    fig = plt.figure(figsize=(13, 5.6))
    ax = fig.add_axes([0.01, 0.04, 0.5, 0.86])
    ax.imshow(d["img"])
    ax.set_axis_off()
    bx, by, byaw = d["base_true"]

    def to_px(pb, true_frame):
        pb = np.asarray(pb, float)
        if true_frame:  # true states are in the TRUE base frame
            c, s = np.cos(byaw), np.sin(byaw)
            pw = np.stack([bx + c * pb[..., 0] - s * pb[..., 1], by + s * pb[..., 0] + c * pb[..., 1], pb[..., 2]], -1)
        else:           # predictions live in the estimated (calibrated) base frame
            pw = est.base_to_world(pb)
        return est.project(pw)

    for j, r in enumerate(rows):
        col = COLORS[j % len(COLORS)]
        lw = 3.0 if r["chosen"] else 1.6
        path_b = np.array([ik.fk(np.asarray(q)[:5])[0] for q in r["chunk"]])
        px = to_px(path_b, False)
        ax.plot(px[:, 0], px[:, 1], color=col, lw=lw, alpha=0.9)
        pp = to_px(r["pred_cubes"], False)
        tp = to_px(r["true_cubes"], True)
        n0 = to_px(r["now_cubes"], True)
        for i in range(3):
            if np.linalg.norm(np.subtract(r["true_cubes"][i], r["now_cubes"][i])) > 0.005 or \
               np.linalg.norm(np.subtract(r["pred_cubes"][i], r["now_cubes"][i])) > 0.005:
                ax.scatter(*tp[i], s=70, color=col, edgecolor="k", zorder=5)
                ax.scatter(*pp[i], s=150, facecolor="none", edgecolor=col, lw=2.2, zorder=6)
                ax.plot([n0[i, 0], tp[i, 0]], [n0[i, 1], tp[i, 1]], color=col, ls=":", lw=1)
    ax.set_title(f"{d['condition']} scene, decision {d['step']}  (o predicted +16, ● true +16)", fontsize=10)

    tx = fig.add_axes([0.53, 0.04, 0.46, 0.86])
    tx.set_axis_off()
    y = 0.97
    for j, r in enumerate(rows):
        col = COLORS[j % len(COLORS)] if COLORS[j % len(COLORS)] != "#ffffff" else "#222222"
        mark = "  <- CHOSEN" if r["chosen"] else ""
        hl = "   ** worst miss **" if highlight is r else ""
        tx.text(0, y, f"{r['label']}{mark}{hl}", color=col, fontsize=10, weight="bold", transform=tx.transAxes)
        y -= 0.055
        evs = "  ".join(f"{e}: P={p:.2f}/{'yes' if t else 'no'}" for e, p, t in zip(EV, r["p_events"], r["true_events"]))
        tx.text(0.02, y, evs, fontsize=8.5, family="monospace", transform=tx.transAxes)
        y -= 0.05
        tx.text(0.02, y, f"cube error @+16: {r['err16_all_mm']:.1f} mm   @+8: {r['err8_all_mm']:.1f} mm   "
                         f"score {r['score']:.2f}   ensemble unc {r['unc']:.4f}",
                fontsize=8.5, family="monospace", transform=tx.transAxes)
        y -= 0.085
    fig.suptitle(title + "  (each candidate executed from the same simulator snapshot)", fontsize=12)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    main()
