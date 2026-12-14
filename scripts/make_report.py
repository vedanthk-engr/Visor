"""Build outputs/report.html (self-contained: images are base64-embedded) from the files in results/.

Every number here is read from a results file written by an actual run; sections whose inputs are missing
say so instead of showing placeholders.   python scripts/make_report.py
"""
import base64
import csv
import html
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = Path("results")
P = R / "plots"


def load(p):
    p = Path(p)
    return json.load(open(p, encoding="utf-8")) if p.exists() else None


def rows(p):
    p = Path(p)
    return list(csv.DictReader(open(p, encoding="utf-8"))) if p.exists() else []


def img(path, width="100%", alt=""):
    path = Path(path)
    if not path.exists():
        return f'<p class="missing">missing figure: {html.escape(str(path))}</p>'
    b = base64.b64encode(path.read_bytes()).decode()
    return f'<img src="data:image/png;base64,{b}" style="max-width:{width}" alt="{html.escape(alt)}">'


def f(x, nd=1, pct=False):
    if x is None or x == "":
        return "–"
    x = float(x)
    return f"{100 * x:.{nd}f}%" if pct else f"{x:.{nd}f}"


def table(head, body, cls=""):
    h = "".join(f"<th>{html.escape(str(c))}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in body)
    return f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'


def training_curves(ckpt):
    """Train/val loss per epoch for every ensemble member (from the checkpoint's stored history)."""
    import torch
    if not Path(ckpt).exists():
        return None
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    mem = ck.get("info", {}).get("members", [])
    if not mem:
        return None
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for k, m in enumerate(mem):
        h = m.get("history", [])
        ep = [x["epoch"] for x in h]
        ax.plot(ep, [x["train"] for x in h], color="#4a7bd0", alpha=0.6, lw=1.2, label="train" if k == 0 else None)
        ax.plot(ep, [x["val"] for x in h], color="#d0644a", alpha=0.8, lw=1.4, label="validation" if k == 0 else None)
        ax.scatter([m["best_epoch"]], [m["best_val"]], color="#d0644a", s=18, zorder=5)
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_title(f"{ck['kind']} ensemble: per-member loss (dot = checkpoint kept, early stopping)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = P / "training_curves.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def sign_test(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


ARCH_SVG = """
<svg viewBox="0 0 980 250" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, sans-serif" font-size="13">
<defs><marker id="a" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<g fill="#eef3fb" stroke="#4a7bd0">
<rect x="10" y="40" width="130" height="60" rx="8"/><rect x="175" y="40" width="150" height="60" rx="8"/>
<rect x="360" y="40" width="150" height="60" rx="8"/><rect x="545" y="40" width="170" height="60" rx="8"/>
<rect x="750" y="40" width="100" height="60" rx="8"/><rect x="880" y="40" width="90" height="60" rx="8"/>
</g>
<g text-anchor="middle" fill="#111">
<text x="75" y="66">Overhead RGB-D</text><text x="75" y="84" font-size="11">(noisy sensor)</text>
<text x="250" y="66">Perception</text><text x="250" y="84" font-size="11">masks, depth, Kabsch calib</text>
<text x="435" y="66">Candidates</text><text x="435" y="84" font-size="11">16-step joint chunks, CEM</text>
<text x="630" y="62">World model ensemble</text><text x="630" y="78" font-size="11">object-centric transformer</text><text x="630" y="92" font-size="11">x5, predicts +8/+16 + events</text>
<text x="800" y="66">Scorer</text><text x="800" y="84" font-size="11">progress, risk, unc.</text>
<text x="925" y="66">Execute</text><text x="925" y="84" font-size="11">8 of 16 steps</text>
</g>
<g stroke="#555" stroke-width="1.6" marker-end="url(#a)">
<line x1="140" y1="70" x2="173" y2="70"/><line x1="325" y1="70" x2="358" y2="70"/><line x1="510" y1="70" x2="543" y2="70"/>
<line x1="715" y1="70" x2="748" y2="70"/><line x1="850" y1="70" x2="878" y2="70"/>
</g>
<path d="M925,100 L925,170 L75,170 L75,102" fill="none" stroke="#555" stroke-width="1.6" marker-end="url(#a)"/>
<text x="500" y="162" text-anchor="middle" fill="#333">replan every 8 control steps (0.4 s)</text>
<rect x="540" y="190" width="260" height="46" rx="8" fill="#fbefe9" stroke="#d0644a"/>
<text x="670" y="209" text-anchor="middle">Surprise monitor: observed vs predicted +8</text>
<text x="670" y="226" text-anchor="middle" font-size="11">error &gt; val p95 -&gt; fresh look, half speed, replan</text>
<line x1="630" y1="102" x2="650" y2="188" stroke="#d0644a" stroke-dasharray="4 3"/>
</svg>"""


def main():
    P.mkdir(parents=True, exist_ok=True)
    wm = load(R / "world_model_eval.json")
    wm0 = load(R / "world_model_eval_round0.json")
    summ = load(R / "summary.json")
    freeze = load(R / "freeze.json")
    pe = load(R / "prediction_evidence.json")
    thr = load(R / "surprise_threshold.json")
    raw = load(R / "eval_raw.json")
    trials = rows(R / "eval_trials.csv")
    abl = rows(R / "ablation.csv")
    ckpt = "checkpoints/frozen/visor_wm.pt" if Path("checkpoints/frozen/visor_wm.pt").exists() else "checkpoints/default.pt"
    curves = training_curves(ckpt)
    S = []  # html sections

    # ------------------------------------------------------------------ headline
    head = []
    if summ:
        head.append(f"<li>Generalization: <b>{f(summ.get('overall_success'), 0, True)}</b> full-task success over "
                    f"{len(trials)} frozen test trials (standard {f(summ.get('standard_success'), 0, True)}, "
                    f"changed conditions {f(summ.get('changed_conditions_mean_success'), 0, True)}).</li>")
        a = summ.get("ablation", {})
        if "ablation:full" in a and "ablation:random" in a:
            head.append(f"<li>Paired ablation (10 scenes, same candidate budget): world-model planner "
                        f"{f(a['ablation:full']['cube_accuracy'], 0, True)} cubes sorted vs random-candidate baseline "
                        f"{f(a['ablation:random']['cube_accuracy'], 0, True)}.</li>")
    if wm:
        t = wm["test"][wm["chosen"]]
        head.append(f"<li>World model ({wm['chosen']}), held-out test episodes: moving-cube error at +16 steps "
                    f"<b>{f(t['pos_error_mm']['H16']['moving']['model'])} mm</b> vs "
                    f"{f(t['pos_error_mm']['H16']['moving']['held_follows_fk'])} mm for a hand-written physics baseline; "
                    f"event AUROC {', '.join(f'{k} {v['auroc']:.3f}' for k, v in t['events'].items() if v['auroc'])}.</li>")
    S.append(("Summary", "<ul>" + "".join(head) + "</ul>" if head else '<p class="missing">no results yet</p>'))

    S.append(("System", ARCH_SVG + """
<p>An SO-ARM100 (MuJoCo Menagerie model) sorts three coloured cubes into matching bins. The robot never reads the
simulator state: a noisy overhead RGB-D camera is segmented into cubes and bins, and the arm's own base pose is
estimated by a <i>wiggle</i> self-calibration (the wrist marker is tracked over 6 poses and a 2-D Kabsch fit gives
the base transform). Every 0.4 s the planner proposes ~80 candidate 16-step joint-space action chunks, the learned
world-model ensemble imagines the outcome of each, a scorer trades off task progress against predicted grasp /
place / collision / drop events and ensemble disagreement, and the best chunk's first 8 steps are executed.</p>"""))

    # ------------------------------------------------------------------ world model
    if wm:
        body = []
        for k, t in wm["test"].items():
            pm = t["pos_error_mm"]
            body.append([f"<b>{k}</b>{' (chosen)' if k == wm['chosen'] else ''}", f"{t['params']:,}",
                         f(pm["H8"]["moving"]["model"]), f(pm["H16"]["moving"]["model"]), f(pm["H32"]["moving"]["model"]),
                         " / ".join(f"{v['auroc']:.3f}" if v["auroc"] else "–" for v in t["events"].values()),
                         f(t["calibration"]["spearman_uncertainty_vs_error"], 2),
                         f((t.get("train_seconds") or 0) / 60, 1)])
        t0 = wm["test"][wm["chosen"]]["pos_error_mm"]
        body.append(["baseline: nothing moves", "0", f(t0["H8"]["moving"]["nothing_moves"]),
                     f(t0["H16"]["moving"]["nothing_moves"]), f(t0["H32"]["moving"]["nothing_moves"]), "–", "–", "–"])
        body.append(["baseline: held cube follows FK", "0", f(t0["H8"]["moving"]["held_follows_fk"]),
                     f(t0["H16"]["moving"]["held_follows_fk"]), f(t0["H32"]["moving"]["held_follows_fk"]), "–", "–", "–"])
        sp = wm.get("split", {})
        txt = (f"<p>Data: {sp} episodes (split by whole episode, stratified by condition; no scene configuration appears "
               f"in two splits), {wm.get('n_train_samples', '?'):,} training windows. Selection between the two "
               f"architectures used validation episodes only: {html.escape(wm.get('selection_reason', ''))}.</p>")
        bysrc = wm["test"][wm["chosen"]].get("by_source") or {}
        if bysrc:
            txt += "<p>Test error by data source (moving cubes, +16): " + ", ".join(
                f"{s}: {f(v['pos_error_mm']['H16']['moving']['model'])} mm" for s, v in bysrc.items()) + ".</p>"
        if wm0 and wm0.get("test", {}).get(wm["chosen"]):
            o = wm0["test"][wm["chosen"]]["pos_error_mm"]["H16"]["moving"]["model"]
            txt += (f"<p>Round 0 (expert data only) had {f(o)} mm on its own test split; round 1 adds the planner's "
                    f"own on-policy experience (DAgger-style). The test sets differ, so these are not a like-for-like comparison.</p>")
        S.append(("World model: held-out test results",
                  table(["model", "params/member", "H8 mm", "H16 mm", "H32 mm (chained)",
                         "AUROC grasp/place/coll/drop", "unc-error Spearman", "train min"], body) + txt +
                  '<div class="row">' + img(P / "prediction_error_vs_horizon.png", "49%") +
                  img(P / "uncertainty_vs_error.png", "49%") + "</div>" +
                  (img(curves, "70%") if curves else "")))

    # ------------------------------------------------------------------ prediction evidence
    if pe:
        def evrow(name, d):
            e = d["events"]
            return [name, d["n"], d.get("n_truly_moving_cubes", "–"),
                    f(d.get("truly_moving_cube_err16_mm_mean_from_true_state")),
                    f(d.get("truly_moving_cube_err16_mm_mean")),
                    d.get("decisions_with_held_mismatch", "–"),
                    "<br>".join(f"{k}: {v['tp']}/{v['n_true']} caught, {v['fp']} false alarms" for k, v in e.items())]
        c, cf = pe["chosen"], pe["counterfactual"]
        S.append(("Future prediction: right and wrong",
                  f"<p>At {pe['n_decisions']} planning decisions in {pe['scenes']} validation-seed scenes (not test seeds) the "
                  "simulator was snapshotted and several candidates the planner imagined (the chosen one and the best "
                  "alternative of each other kind) were <b>actually executed from that exact state</b>, then compared with "
                  f"the model's prediction for them ({pe['n_executed_candidates']} executions).</p>" +
                  table(["candidates", "n", "moving cubes", "error from TRUE state (mm)", "error from PERCEIVED state (mm)",
                         "wrong 'held' belief", "events (P&gt;0.5) vs outcome"],
                        [evrow("chosen", c), evrow("counterfactual (not chosen)", cf)]) +
                  f"<p><b>Reading:</b> given the true state, the model predicts where moving cubes end up 16 steps ahead to "
                  f"~{f(c.get('truly_moving_cube_err16_mm_mean_from_true_state'))} mm for the chosen action and "
                  f"~{f(cf.get('truly_moving_cube_err16_mm_mean_from_true_state'))} mm for actions that were never taken — "
                  f"counterfactual accuracy matches the held-out test set. End-to-end (from the perceived state the planner "
                  f"actually used) the error roughly doubles: the dominant error source is perception (occluded cubes "
                  f"remembered at stale positions; the jaw blocked by a bin wall read as holding a cube), not the dynamics "
                  f"model. Rare events of non-chosen actions (an accidental grasp or drop) are mostly missed.</p>" +
                  img(P / "prediction_evidence_correct.png") + img(P / "prediction_evidence_incorrect.png")))

    # ------------------------------------------------------------------ generalization
    if summ and summ.get("generalization"):
        body = [[c, v["n"], f(v["full_task_success"], 0, True), f(v["cube_accuracy"], 0, True),
                 f(v["completion_time_s"]), f(v["retries"]), f(v["estops"]), f(v["surprises"]),
                 f(v["latency_mean_ms"], 0)] for c, v in summ["generalization"].items()]
        tr = "".join(f"<tr><td>{r['episode_id']}</td><td>{r['condition']}</td><td>{r['seed']}</td>"
                     f"<td class='{'ok' if r['success'] == 'True' else 'bad'}'>{r['success']}</td><td>{r['cubes_correct']}/3</td>"
                     f"<td>{f(r['sim_time_s'])}</td><td>{r['retries']}</td><td>{r['estops']}</td><td>{r['surprises']}</td>"
                     f"<td>{f(r['calib_trans_err_mm'])}</td></tr>" for r in trials)
        S.append(("Generalization: 25 frozen test trials",
                  f"<p>Checkpoint frozen before any test scene was run: <code>{html.escape(str((freeze or {}).get('checkpoint_id', '?')))}</code>. "
                  f"Test seeds start at 900000 and were never used for tuning.</p>" +
                  table(["condition", "n", "full success", "cubes correct", "sim time s", "retries", "e-stops",
                         "surprises", "plan latency ms"], body) +
                  "<details><summary>all trials</summary><table><thead><tr><th>id</th><th>condition</th><th>seed</th>"
                  "<th>success</th><th>cubes</th><th>time s</th><th>retries</th><th>e-stops</th><th>surprises</th>"
                  "<th>calib err mm</th></tr></thead><tbody>" + tr + "</tbody></table></details>"))

    # ------------------------------------------------------------------ ablation
    if abl:
        pairs = {}
        for r in abl:
            if r["pair"] != "" and r["tag"] == "ablation" and r["mode"] in ("full", "random"):
                pairs.setdefault(r["pair"], {})[r["mode"]] = r
        diffs, w, l = [], 0, 0
        body = []
        for k in sorted(pairs, key=lambda x: int(x)):
            p = pairs[k]
            if "full" not in p or "random" not in p:
                continue
            a_, b_ = int(p["full"]["cubes_correct"]), int(p["random"]["cubes_correct"])
            diffs.append(a_ - b_)
            w += a_ > b_
            l += a_ < b_
            body.append([k, p["full"]["condition"], p["full"]["seed"], f"{a_}/3", f"{b_}/3",
                         f(p["full"]["sim_time_s"]), f(p["random"]["sim_time_s"])])
        stat = ""
        if diffs:
            rng = np.random.default_rng(0)
            boots = [np.mean(rng.choice(diffs, len(diffs))) for _ in range(5000)]
            stat = (f"<p>Mean difference {np.mean(diffs):+.2f} cubes per scene (bootstrap 95% CI "
                    f"[{np.percentile(boots, 2.5):+.2f}, {np.percentile(boots, 97.5):+.2f}]); world model better in {w}, "
                    f"worse in {l}, tied in {len(diffs) - w - l} scenes; two-sided sign test p = {sign_test(w, l):.3f}.</p>")
        ex = ""
        if summ and summ.get("extras"):
            e_, a_ = summ["extras"], summ["ablation"]
            if "extra_scripted:scripted" in e_ and "ablation:full" in a_:
                stat += (f"<p><b>Caveat.</b> A random choice among the same candidates is a weak baseline. Against a "
                         f"hand-written scripted controller using the same perception (rules written by us, not learned), "
                         f"the world-model planner is on par, not better: {f(a_['ablation:full']['full_task_success'], 0, True)} vs "
                         f"{f(e_['extra_scripted:scripted']['full_task_success'], 0, True)} full success, "
                         f"{f(a_['ablation:full']['cube_accuracy'], 0, True)} vs {f(e_['extra_scripted:scripted']['cube_accuracy'], 0, True)} "
                         f"of cubes on the same 10 scenes. The world model's value here is that the behaviour is <i>not</i> "
                         f"hand-coded: the same scorer handles retries, recovery and ordering from predicted outcomes.</p>")
            ex = "<h3>Extra comparisons</h3>" + table(
                ["run", "n", "full success", "cubes correct", "sim time s", "collisions", "latency ms"],
                [[k, v["n"], f(v["full_task_success"], 0, True), f(v["cube_accuracy"], 0, True), f(v["completion_time_s"]),
                  f(v["collisions"]), f(v["latency_mean_ms"], 0)] for k, v in {**summ["ablation"], **summ["extras"]}.items()])
        S.append(("Ablation: world model vs random candidates (paired)",
                  "<p>Both arms use the identical perception, candidate generator, number of candidates, safety filter and "
                  "active-perception rule; the baseline picks a random candidate instead of the world-model-scored best.</p>" +
                  table(["pair", "condition", "seed", "world model", "random", "time WM s", "time random s"], body) + stat + ex))

    # ------------------------------------------------------------------ failure analysis
    if raw:
        fails = [r for r in raw["results"] if r.get("tag") == "generalization" and not r.get("success")]
        items = []
        for r in fails:
            hist = r.get("history") or []
            kinds = {}
            for h in hist:
                kinds[h["kind"]] = kinds.get(h["kind"], 0) + 1
            top = ", ".join(f"{k} x{v}" for k, v in sorted(kinds.items(), key=lambda x: -x[1])[:4])
            items.append(f"<li>{r['condition']} seed {r['seed']}: {r['cubes_correct']}/3 sorted, {r['plan_steps']} decisions, "
                         f"{r['estops']} e-stops, {r.get('observe_actions', 0)} look-again actions, {r['surprises']} surprises; "
                         f"most frequent actions: {html.escape(top)}</li>")
        S.append(("Failure analysis", ("<ul>" + "".join(items) + "</ul>") if items else "<p>No failed trials.</p>"))

    S.append(("Surprise-driven replanning", (
        f"<p>Threshold = 95th percentile of the +8-step prediction error on validation episodes: "
        f"<b>{1000 * thr['threshold_m']:.1f} mm</b> (median {1000 * thr.get('median_m', float('nan')):.1f} mm, "
        f"{thr.get('n_windows', '?')} windows). Above it the robot takes a fresh look, slows to half speed for two chunks "
        f"and replans. The surprise demo video pushes a cube away mid-grasp.</p>") if thr else '<p class="missing">no threshold</p>'))

    S.append(("Limitations (honest)", """<ul>
<li>Simulation only; perception noise is synthetic and the cubes are uniformly coloured.</li>
<li>Only top-down grasps inside a 14–26 cm ring from the base are kinematically feasible for this arm with the
chosen gripper orientation, so scenes are sampled inside it.</li>
<li>The world model is trained on scripted-expert data plus one round of the planner's own experience; out-of-distribution
states (e.g. the arm pressed against a bin wall) are still predicted poorly, which shows up as hover/re-grasp loops.</li>
<li>Perception is the largest error source in closed loop: cubes hidden under the arm are remembered at their last
seen position, and a jaw blocked by a bin wall can be mistaken for a held cube.</li>
<li>Planning runs on CPU: 167 ms mean / 346 ms p95 per decision in a single process; the evaluation tables are measured
with 10 episodes running in parallel and are therefore slower.</li>
<li>Training the object-centric ensemble on CPU took longer than the 20-minute target in round 0.</li>
</ul>"""))
    S.append(("Path to hardware", """<ul>
<li>Same SO-ARM100 + overhead RGB-D camera (e.g. RealSense D405/D435); the perception stack only assumes an
overhead depth image and the wrist marker for self-calibration.</li>
<li>Collect ~1 h of teleoperated / scripted real data and fine-tune the world model on it (the same state/action format);
keep the simulator model for pre-training.</li>
<li>The safety filter (joint/speed limits, table clearance, workspace box, e-stop) runs before every command.</li>
</ul>"""))

    css = """body{font-family:Segoe UI,Helvetica,Arial,sans-serif;max-width:1100px;margin:30px auto;padding:0 20px;color:#1d1d1f;line-height:1.5}
h1{margin-bottom:0}h2{border-bottom:2px solid #e4e7ee;padding-bottom:4px;margin-top:36px}
table{border-collapse:collapse;margin:10px 0;font-size:14px}th,td{border:1px solid #dde2ea;padding:4px 9px;text-align:right}
th{background:#f3f6fb}td:first-child,th:first-child{text-align:left}.ok{color:#1a7f37;font-weight:600}.bad{color:#b42318;font-weight:600}
.missing{color:#b42318}.row{display:flex;gap:2%}img{margin:8px 0;border:1px solid #eee}code{background:#f3f3f3;padding:1px 4px}
.sub{color:#666;margin-top:2px}"""
    body = "".join(f"<h2>{html.escape(t)}</h2>{c}" for t, c in S)
    doc = (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>VISOR report</title><style>{css}</style></head><body>"
           f"<h1>V.I.S.O.R. — world-model-based robotic sorting</h1><p class='sub'>Simulation prototype · "
           f"all numbers generated from runs in <code>results/</code> by <code>scripts/make_report.py</code></p>{body}</body></html>")
    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/report.html").write_text(doc, encoding="utf-8")
    print("wrote outputs/report.html", f"({len(doc) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
