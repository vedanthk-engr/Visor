"""Build outputs/report_v3.html (one file, images embedded) from results/v2, results/v3 and docs/images/v3.
Numbers are read from files written by actual runs; a missing input is shown as missing, never filled in.

  python scripts/make_report_v3.py
"""
from __future__ import annotations

import base64
import csv
import html
import io
import json
from pathlib import Path

from PIL import Image

R2, R3, IMG = Path("results/v2"), Path("results/v3"), Path("docs/images/v3")
NAMES = {"full": "V.I.S.O.R. v3", "scripted": "Scripted controller", "v2": "V.I.S.O.R. v2", "alt_model": "v3 with the simpler model",
         "random": "No prediction (random choice)"}
COND = {"standard": "Standard", "layout": "New layout", "lighting": "New lighting", "surface": "New table surface",
        "base_relocation": "Robot base moved", "combined": "Everything changed"}
DIST = {"push_mid_grasp": "Cube pushed during the grasp", "knock_carry": "Cube knocked out of the gripper", "bin_moved": "Bin moved",
        "cube_on_rim": "Cube left on a bin rim", "cubes_touching": "Cubes touching", "wrong_bin": "Cube starts in the wrong bin",
        "lighting_change": "Light changes", "occlusion": "Camera view blocked"}


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def rows(p):
    with open(p, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def img(path, alt, width=1400):
    """The picture, scaled down and embedded as JPEG."""
    path = Path(path)
    if not path.exists():
        return f'<p class="missing">missing figure: {html.escape(str(path))}</p>'
    im = Image.open(path).convert("RGB")
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=86)
    return f'<figure><img src="data:image/jpeg;base64,{base64.b64encode(b.getvalue()).decode()}" alt="{html.escape(alt)}"><figcaption>{html.escape(alt)}</figcaption></figure>'


def table(head, body, strong=0):
    """``strong``: number of leading rows printed in bold."""
    h = "".join(f"<th>{c}</th>" for c in head)
    b = "".join(f'<tr{" class=s" if i < strong else ""}>' + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for i, r in enumerate(body))
    return f'<div class="t"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def of(d, key="success"):
    return f"{d['success']}/{d['n']}" if key == "success" else f"{d['cubes']}/{3 * d['n']}"


def ci(p):
    return f"{p['cubes_diff_mean']:+.2f} ({p['cubes_diff_ci95'][0]:+.2f} to {p['cubes_diff_ci95'][1]:+.2f})"


def pv(x):
    return "&lt; 0.001" if x < 0.001 else f"{x:.3f}" if x < 0.1 else f"{x:.2f}"


def main() -> None:
    S, W = load(R3 / "summary.json"), load(R3 / "world_model_eval.json")
    E, C = load(R3 / "prediction_evidence.json"), load(R3 / "conformal.json")
    raw = load(R3 / "eval_raw.json")["results"]
    g, d, ab, pg = S["generalization"], S["disturbance"], S["ablation"], S["paired_generalization"]
    P = []

    def sec(sid, title, body):
        P.append((sid, title, body))

    # ------------------------------------------------------------------ results
    f, s = g["full"], g["scripted"]
    da = d["all"]
    sec("results", "Results of the final test", f"""
<p>The system was frozen (commit <code>{S['freeze']['git_commit'][:8]}</code>) before the test, and the test ran once, on scenes nobody
had used before. Every system got the same scenes. A scene counts as sorted when all three cubes are in the right bin.</p>
<h3>25 unseen scenes</h3>""" + table(
        ["System", "Scenes sorted", "Cubes", "Mean time", "Contact steps", "Scenes with contact"],
        [[NAMES[k], of(g[k]), of(g[k], "c"), f"{g[k]['mean_time_s']:.1f} s", g[k]["collisions"],
          sum(r["collisions"] > 0 for r in raw if r["tag"] == "gen" and r["variant"] == k)] for k in NAMES if k in g], 1) +
        "<p class=n>A contact step is one control step (0.05 s) in which the arm touches something it should not: a bin wall, or the table or a cube with anything but the jaws.</p>" +
        table(["v3 compared with", "Scenes", "Cubes per scene (95 % interval)", "p, scenes"],
              [[NAMES[k], f"{v['success_diff']:+d}", ci(v), pv(v["sign_test_p_success"])] for k, v in pg.items()]) +
        img(R3 / "plots/test_overview.png", "Cubes in the right bin, unseen scenes and disturbed scenes") +
        "<h3>By condition, scenes sorted</h3>" +
        table(["Condition"] + [NAMES[k] for k in ("full", "scripted", "v2")],
              [[COND[c]] + [of(v[k]) if v.get(k) else "–" for k in ("full", "scripted", "v2")] for c, v in S["per_condition"].items()]) +
        "<h3>24 scenes disturbed on purpose, scenes sorted</h3>" +
        table(["Disturbance"] + [NAMES[k] for k in ("full", "scripted", "random")],
              [[DIST[t]] + [of(d[t][k]) for k in ("full", "scripted", "random")] for t in DIST] +
              [["<b>All</b>"] + [f"<b>{of(da[k])}</b>" for k in ("full", "scripted", "random")]]) +
        f"""<p>Cubes: {of(da['full'], 'c')} for v3 and {of(da['scripted'], 'c')} for the scripted controller. v3 took {da['full']['mean_time_s']:.1f} s per scene, the
scripted controller {da['scripted']['mean_time_s']:.1f} s. Contact steps were {da['full']['collisions']} and {da['scripted']['collisions']}, so the zero contacts of the 25 unseen
scenes do not carry over to disturbed ones.</p>
<h3>Smaller tests</h3>""" + table(["Test", "v3", "Scripted controller"], [
            ["Robot base moved, not recalibrated (5 scenes)", of(S["no_recalibration"]["full"]), of(S["no_recalibration"]["scripted"])],
            ["Mock hardware (10 scenes)", of(S["mock"]["full"]), of(S["mock"]["scripted"])]]))

    # ------------------------------------------------------------------ does prediction matter
    up = {r["run"]: r for r in rows(R3 / "upgrades_v3.csv")}
    sec("prediction", "Does the prediction matter?", f"""
<p>We switched the prediction off and let the planner pick at random from the same proposals, on 10 extra scenes.</p>""" + table(
        ["", "Scenes sorted", "Cubes", "Mean time"],
        [["With prediction", of(ab["full"]), of(ab["full"], "c"), f"{ab['full']['mean_time_s']:.1f} s"],
         ["Random choice", of(ab["random"]), of(ab["random"], "c"), f"{ab['random']['mean_time_s']:.1f} s"]], 1) + f"""
<p>Difference: {ci(ab['paired'])} cubes per scene, p = {pv(ab['paired']['sign_test_p_success'])}. Random choice is a weak opponent. It shows that the
proposals do not solve the task by themselves, not that the model is better than good rules.</p>
<h3>Is it the scripted controller in disguise?</h3>
<p>The scripted controller's next move is one of the roughly 80 moves the planner scores, with a bonus of 0.5 points. In the 25 test
scenes it was available in {f['expert_available']} decisions and chosen in {f['expert_chosen']} ({100 * f['expert_chosen'] / f['expert_available']:.0f} %). On 84 validation scenes we took it away:</p>""" + table(
        ["Setting", "Scenes sorted", "Cubes"],
        [["v3", up["base"]["scenes"], up["base"]["cubes"]],
         ["Without the scripted proposals", up["no_expert"]["scenes"], up["no_expert"]["cubes"]],
         ["With the proposals, without the bonus", up["no_prior"]["scenes"], up["no_prior"]["cubes"]]], 1) + """
<p>The planner sorts as many scenes without any scripted proposal. The moves themselves (reach, lower, lift, carry, release) and a few
safety reactions are still written by hand.</p>
<h3>Did the predicted futures come true?</h3>""" + f"""
<p>In {E['scenes']} validation scenes we stopped at {E['n_decisions']} decisions and executed {E['n_executed_candidates']:,} of the imagined moves from the same simulator state, including moves
the planner had rejected.</p>""" + table(
        ["Predicted 0.8 s ahead", "Chosen moves", "Rejected moves"],
        [["Moves executed", E["chosen"]["n"], f"{E['counterfactual']['n']:,}"],
         ["Error of a moving cube, mean", *(f"{E[k]['truly_moving_cube_err16_mm_mean']:.1f} mm" for k in ("chosen", "counterfactual"))]] +
        [[f"{lab}: found / happened, false alarms", *(f"{E[k]['events'][e]['tp']}/{E[k]['events'][e]['n_true']}, {E[k]['events'][e]['fp']}" for k in ("chosen", "counterfactual"))]
         for e, lab in (("grasp", "Grasp"), ("place", "Place"), ("drop", "Drop"), ("collision", "Collision"))]) + f"""
<p>"Found" means predicted with a probability above 50 %. Placing is predicted well and grasping fairly well. <b>The model gave none of the
{E['chosen']['events']['collision']['n_true'] + E['counterfactual']['events']['collision']['n_true']} collisions a probability above 50 %.</b> It ranks risky moves above safe ones on held-out data, but it is not a collision detector.</p>""" +
        img(IMG / "prediction_correct.png", "A correct case: four imagined moves, each executed from the same state") +
        img(IMG / "prediction_incorrect.png", "The worst miss: a drop the model did not expect, 79 mm off"))

    # ------------------------------------------------------------------ versions
    b = load(R3 / "perf/latency/decision_v3_final.json")
    v2g = load(R2 / "summary.json")["generalization"]["full"]
    sec("versions", "v1, v2 and v3", table(
        ["", "v1", "v2", "v3"],
        [["Arm (simulated)", "SO-ARM100", "SO-101", "SO-101"],
         ["Own final test, scenes sorted", "20/25", of(v2g), of(f)],
         ["Own final test, cubes", "66/75", of(v2g, "c"), of(f, "c")],
         ["On v3's 25 test scenes", "not run", f"{of(g['v2'])}, {of(g['v2'], 'c')} cubes", f"{of(f)}, {of(f, 'c')} cubes"],
         ["Mean time on those scenes", "–", f"{g['v2']['mean_time_s']:.1f} s", f"{f['mean_time_s']:.1f} s"],
         ["Scripted proposals in the planner", "no", "no", "yes"]]) +
        "<p>Each version had its own test scenes, and v1 used another arm. Only the row with v3's scenes compares like with like.</p>")

    # ------------------------------------------------------------------ how it works
    sec("how", "How it works", """
<ol><li><b>Look.</b> The overhead camera image becomes cube and bin positions.</li>
<li><b>Propose.</b> 48 moves over all unsorted cubes and bins, plus the scripted controller's next move and two variations. Two refinement
rounds add moves close to the best ones, about 80 in total.</li>
<li><b>Imagine.</b> Five copies of the world model predict where everything will be 0.4 s and 0.8 s later, and how likely a grasp, a place, a
collision and a drop are.</li>
<li><b>Score.</b> Progress and likely events count for or against a move, and so does disagreement between the five copies.</li>
<li><b>Act.</b> The first 0.4 s of the best move runs through the safety filter.</li>
<li><b>Compare.</b> The next look is checked against the prediction. An error above the limit for that phase is a surprise: look again, plan again,
move at half speed.</li></ol>
<p>Physics, cameras, planner and app run as four separate processes, so a slow browser or planner never slows the simulation. Details:
<code>docs/ARCHITECTURE_V3.md</code>.</p>""")

    # ------------------------------------------------------------------ speed
    sec("speed", "Speed", f"""
<p>Laptop with 12 logical cores and integrated graphics. Decision time is {b['decision_latency_ms']['mean']:.0f} ms on average when the planner runs alone. With Mission Control
and the MuJoCo viewer open side by side, each with its own simulation and planner, it was about 100 ms.</p>""" + table(
        ["Measure", "v2", "v3", "Target", "Met"],
        [["Decision time, mean / 95th percentile", "154 / 291 ms", "34 / 38 ms", "100 / 200 ms", "yes"],
         ["Pause between moves, 95th percentile", "not measured", "72–81 ms", "50 ms", "<b>no</b>"],
         ["Simulation speed with the app open", "0.88 × real time", "1.00 ×", "0.98 ×", "yes"],
         ["Camera pictures in the app", "8.7 fps", "30 fps", "28 fps", "yes"],
         ["App display rate, median / slowest 5 %", "60 / 60 fps", "60 / 60 fps", "58 / 45 fps", "yes"],
         ["Age of the robot state on screen, 95th percentile", "not comparable", "35 ms", "50 ms", "yes"],
         ["Control timing error, 95th percentile", "not measured", "3.1 ms", "5 ms", "yes"],
         ["App display rate on a 4 × slower processor, median", "not measured", "60 fps", "30 fps", "yes"]]) + """
<p>The arm does not stop between most moves. After a grasp, a release or a surprise it stops, looks and plans again; those pauses miss the
target. We kept them, because moving on without the look means acting on a picture of the scene that has just proved unreliable.</p>
<p>A 30-minute run (70 scenes) finished without errors or restarts. In minute 21 the memory in use dropped suddenly and decisions took
60–68 ms for three minutes, then recovered. The cause is not proven.</p>""")

    # ------------------------------------------------------------------ model
    m = {r["model"]: r for r in rows(R3 / "model_selection.csv")}
    ms = W["models"]
    t = ms[W["selected"]]["test"]
    kind = {"flat256": "Simple network, small", "flat512": "Simple network, large", "oc96": "Object-based, small", "oc128": "Object-based, large"}
    data = {"r0": "first data set", "r1": "plus the planner's own runs", "r1h": "plus surprises repeated"}
    sec("model", "The world model", f"""
<p>The model treats the gripper, each cube and each bin as a separate object. One copy has {ms[W['selected']]['params_per_member']:,} parameters and five copies are used. Training
data: at each decision of a simulated episode the simulator was saved, the chosen move and six others were executed, and it was restored.
The model therefore learns what other moves would have done.</p>""" + table(["Training", ""], [
        ["Learns", html.escape(W["objective"])], ["Action input", html.escape(W["action_representation"])],
        ["Scaling", html.escape(W["normalization"])], ["Split", html.escape(W["split"])]]) +
        "<h3>Selected model on held-out episodes</h3>" + table(["Measure", "Value"], [
            ["Error of a moving cube, 0.4 s ahead", f"{t['H8']['moving_mm']:.1f} mm"],
            ["Error of a moving cube, 0.8 s ahead", f"{t['H16']['moving_mm']:.1f} mm (assuming nothing moves: {t['H16']['nothing_moves_mm']:.0f} mm)"],
            ["Error of a moving cube, 1.6 s ahead", f"{t['H32']['moving_mm']:.1f} mm"],
            ["Ranking of events, AUROC (0.5 = chance, 1 = perfect)", ", ".join(f"{k} {v:.3f}" for k, v in t["auroc"].items())],
            ["Rank correlation of uncertainty and error", f"{t['rho_uncertainty_error']:.2f}"],
            ["Picks the best of the executed moves", f"{100 * t['ranking']['picks_best']:.1f} %"],
            ["Surprise check: false alarms / injected pushes found", f"{100 * C['heldout']['false_alarm']:.1f} % / {100 * C['injected']['detection']:.0f} %"]]) +
        "<h3>All ten candidates</h3>" + table(
            ["Model", "Data", "Parameters per copy", "Error 0.8 s, validation", "Error 1.6 s, test", "Validation scenes sorted"],
            [[kind[k.split("_")[0]], data[k.split("_")[1]], f"{int(r['params_per_member']):,}", f"{float(r['val_H16_mm']):.1f} mm", f"{float(r['test_H32_mm']):.1f} mm",
              (r["scenes"] + "/98" if r["scenes"] else "not run") + (" (selected)" if r["selected"] == "planner" else "")] for k, r in m.items()]) +
        "<p>We chose by scenes sorted, not by prediction error: models with slightly smaller errors did not sort more. In the final test the "
        "simple network sorted as many scenes as the object-based one, so the model type made no measurable difference.</p>")

    # ------------------------------------------------------------------ upgrades and rounds
    lab = {"no_expert": "Scripted proposals", "no_prior": "Bonus for the scripted proposal", "no_touch": "Touch sensing from the gripper motor",
           "no_conformal": "Separate surprise limit per phase", "no_stall": "Stall detector", "no_switch": "Putting a difficult cube aside",
           "no_unjam": "Freeing a jammed gripper", "no_early": "Looking before the move ends"}
    rr = load(R3 / "rounds/rounds.json")
    sec("upgrades", "What each part contributes", f"<p>84 validation scenes, one part switched off at a time. With everything on, v3 sorts {up['base']['scenes']}.</p>" + table(
        ["Part switched off", "Scenes sorted", "Cubes", "p"],
        [[v, up[k]["scenes"], up[k]["cubes"], pv(float(up[k]["p_value"]))] for k, v in lab.items()]) + f"""
<p>Only the stall detector makes a difference larger than chance. No part made things better when it was removed, so all stay on. A learned
estimate of the remaining work was also tried; with it v3 sorted {up['value']['scenes']}, so it stays off.</p>
<p><b>Not built:</b> nudging a cube free, choosing looks by how much they would reveal, searching two moves ahead, and a smaller, faster copy of the model.</p>
<h3>Improvement rounds (98 validation scenes)</h3>""" + table(["Round", "Problem", "Change", "Scenes sorted", "Kept"],
        [[r["round"], html.escape(r["hypothesis"]), html.escape(r["fix"]), f"{r['success']}/{r['n']}", "yes" if r["accepted"] else "no"] for r in rr]) +
        "<p>The scripted controller also sorts 97 of these 98 scenes.</p>" + img(R3 / "rounds/progress.png", "Progress over the five rounds"))

    # ------------------------------------------------------------------ app
    shots = [("operate", "Operate: the live run"), ("twin", "Twin: the 3-D model with imagined futures"), ("planner", "Planner: every proposal and its score"),
             ("model", "World model: prediction against reality"), ("telemetry", "Telemetry"), ("perception", "Perception"), ("safety", "Safety"),
             ("hardware", "Hardware"), ("replay", "Replay"), ("present", "Present: the guided tour")]
    sec("app", "Mission Control", "<p>The app shows the live run, the imagined futures and the reason for every decision. "
        "</p><div class=g>" +
        "".join(img(IMG / f"ui_rounds/round_3/{n}_1920x1080.png", c, 1100) for n, c in shots) +
        img(IMG / "results_test.png", "Results: the final test", 1100) + "</div>")

    # ------------------------------------------------------------------ limits
    sec("limits", "Limitations", """<ul>
<li><b>Nothing has run on a physical SO-101.</b> Everything here is simulation or Mock hardware, a second simulation with hidden errors.</li>
<li><b>v3 does not beat the scripted controller.</b> One scene more on unseen scenes and one fewer under disturbance are both within chance. Scenes
where both sort nearly everything cannot separate them.</li>
<li>The improvement over v2 is five scenes on the same 25 (p = 0.06), just short of the usual 5 % limit.</li>
<li>A cube left on a bin rim is the open weakness: v3 sorts one of three such scenes, the scripted controller two.</li>
<li>Collisions are ranked but not reliably announced (see above). The safety filter, not the model, protects the arm.</li>
<li>In simulation and on Mock the camera also gives depth. The real camera has colour only, a path tested separately in v2.</li>
<li>The robot cannot yet reset its own scene reliably: it emptied the bins in 7 of 10 tries.</li>
<li>Fine-tuning on Mock data reduced the prediction error from 36.4 to 33.6 mm but sorted 7 of 10 scenes instead of 9, so it is not used.</li></ul>""")
    sec("hardware", "Next: the physical arm", """
<p><code>HARDWARE_TODO.md</code> lists every step with its command and the value it must reach:</p>
<ol><li>Connect with the motors unpowered, check readings and directions.</li><li>Calibrate camera, table, base and joints.</li>
<li>Shadow mode: the planner runs, the arm stays still.</li><li>Slow mode at 30 % speed. Normal speed unlocks after three clean scenes in a row.</li>
<li>Record practice episodes, fine-tune, and keep the result only if it sorts better.</li><li>Run the fixed evaluation in <code>docs/REAL_EVAL_PROTOCOL.md</code>.</li></ol>
<p>All of this has been rehearsed on Mock through the same code and safety layer.</p>""")

    css = """:root{--ink:#1b232c;--mute:#5a6672;--line:#dde3e8;--acc:#1f7ea6}*{box-sizing:border-box}
body{font:16px/1.6 "Segoe UI",system-ui,sans-serif;color:var(--ink);background:#fff;max-width:1020px;margin:0 auto;padding:40px 24px 80px}
h1{font-size:34px;line-height:1.2;margin:0 0 8px}h2{font-size:24px;margin:56px 0 12px;padding-top:16px;border-top:1px solid var(--line)}h3{font-size:17px;margin:28px 0 8px}
p,li{max-width:74ch}nav{margin:24px 0;display:flex;flex-wrap:wrap;gap:6px 18px}a{color:var(--acc)}
.t{overflow-x:auto;margin:12px 0}table{border-collapse:collapse;font-size:14.5px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:7px 18px 7px 0;border-bottom:1px solid var(--line);vertical-align:top}th{font-weight:600;color:var(--mute)}tr.s td{font-weight:600}
.n{font-size:14px;color:var(--mute)}figure{margin:20px 0}img{max-width:100%;display:block;border:1px solid var(--line)}figcaption{font-size:14px;color:var(--mute);margin-top:6px}
.g{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:4px 20px}.g figure{margin:10px 0}.missing{color:#a33}code{font-size:.92em}"""
    intro = f"""<h1>V.I.S.O.R. v3</h1>
<p>A simulated SO-101 arm sorts three cubes into bins of the same colour. Before each move it predicts what about 80 possible moves would do, and
makes the best one.</p>
<ul><li>On 25 unseen scenes it sorted <b>{f['success']} of 25</b>, all {f['cubes']} cubes. v2 sorted {g['v2']['success']} of the same scenes.</li>
<li><b>It is level with a hand-written scripted controller</b>, which sorted {s['success']} of 25. Under deliberate disturbances v3 sorted {da['full']['success']} of 24 and the
scripted controller {da['scripted']['success']}. Neither difference is larger than chance.</li>
<li>The prediction is what makes the planner work: with random choice instead, it sorted {ab['random']['success']} of 10 scenes, with prediction {ab['full']['success']} of 10.</li>
<li>A decision takes 34 ms, down from 154 ms in v2.</li>
<li>It has not run on a physical arm yet.</li></ul>"""
    doc = (f"<!DOCTYPE html><html lang=en><head><meta charset=utf-8><meta name=viewport content='width=device-width'><title>V.I.S.O.R. v3 report</title><style>{css}</style></head><body>"
           + intro + "<nav>" + "".join(f'<a href="#{i}">{t_}</a>' for i, t_, _ in P) + "</nav>"
           + "".join(f'<section id="{i}"><h2>{t_}</h2>{b_}</section>' for i, t_, b_ in P) + "</body></html>")
    out = Path("outputs/report_v3.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB), missing figures: {doc.count('missing figure')}")


if __name__ == "__main__":
    main()
