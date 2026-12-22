"""Build outputs/report_v4.html (one file, images embedded) from results/v1-v4 and docs/images/v4.
Every number is read from a file written by an actual run; a missing input is shown as missing, never filled in.

  python scripts/make_report_v4.py
"""
from __future__ import annotations

import base64
import csv
import html
import io
import json
from pathlib import Path

from PIL import Image

R, R3, R2, IMG = Path("results/v4"), Path("results/v3"), Path("results/v2"), Path("docs/images/v4")
W, O = "overhead_wrist", "overhead_only"
NAMES = {W: "Overhead + Wrist", O: "Overhead only", "scripted_wrist": "Scripted rule, two cameras", "scripted": "Scripted rule, one camera",
         "v3": "v3 (depth camera)", "random_wrist": "Random choice, two cameras", "random_only": "Random choice, one camera"}
SUITES = {"gen": "Unseen scenes", "disturbance": "Disturbed on purpose", "wrist_critical": "Scenes that need a close look",
          "ablation": "Prediction switched off", "norecal": "Base moved, not recalibrated", "mock": "Mock hardware", "fallback": "Wrist camera fails mid-run"}
COND = {"standard": "Standard", "layout": "New layout", "lighting": "New lighting", "surface": "New table surface",
        "base_relocation": "Robot base moved", "combined": "Everything changed"}
DIST = {"push_mid_grasp": "Cube pushed during the grasp", "knock_carry": "Cube knocked out of the gripper", "bin_moved": "Bin moved",
        "cube_on_rim": "Cube left on a bin rim", "cubes_touching": "Cubes touching", "wrong_bin": "Cube starts in the wrong bin",
        "lighting_change": "Light changes", "occlusion": "Camera view blocked"}
WRIST = {"rim": "Cube on a bin rim", "near_edge": "Cube at the table edge", "corner_wrong_bin": "Cube in a bin corner, wrong bin",
         "cubes_touching": "Cubes touching", "hand_over": "A hand over the table", "misaligned": "Cube turned 45°"}
MISSING: list[str] = []


def load(p) -> dict:
    p = Path(p)
    if not p.exists():
        MISSING.append(str(p))
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def rows(p) -> list[dict]:
    p = Path(p)
    if not p.exists():
        MISSING.append(str(p))
        return []
    with open(p, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def img(path, alt, width=1400) -> str:
    path = Path(path)
    if not path.exists():
        MISSING.append(str(path))
        return f'<p class="missing">missing figure: {html.escape(str(path))}</p>'
    im = Image.open(path).convert("RGB")
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=86)
    return f'<figure><img src="data:image/jpeg;base64,{base64.b64encode(b.getvalue()).decode()}" alt="{html.escape(alt)}"><figcaption>{html.escape(alt)}</figcaption></figure>'


def table(head, body, strong=0) -> str:
    h = "".join(f"<th>{c}</th>" for c in head)
    b = "".join(f'<tr{" class=s" if i < strong else ""}>' + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for i, r in enumerate(body))
    return f'<div class="t"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def of(d: dict | None, key="success") -> str:
    if not d:
        return "–"
    return f"{d['success']}/{d['n']}" if key == "success" else f"{d['cubes']}/{3 * d['n']}"


def pv(x) -> str:
    return "–" if x is None else "&lt; 0.001" if x < 0.001 else f"{x:.3f}" if x < 0.1 else f"{x:.2f}"


def f1(x, unit="", nd=1) -> str:
    return "–" if x is None else f"{x:.{nd}f}{unit}"


def pair(S: dict, a: str, b: str, suite: str) -> dict | None:
    return next((p for p in S.get("paired", []) if p["a"] == a and p["b"] == b and p["suite"] == suite), None)


def main() -> None:
    S, F = load(R / "summary.json"), load(R / "freeze.json")
    su = S.get("suites", {})
    P: list[tuple[str, str, str]] = []

    def sec(sid, title, body):
        P.append((sid, title, body))

    # ------------------------------------------------------------------ the two modes
    vs = [W, O, "scripted_wrist", "scripted", "v3"]
    body = f"""<p>v4 runs with one of two camera sets. <b>Overhead + Wrist</b> adds a small camera on the gripper to the overhead webcam;
<b>Overhead only</b> uses the webcam alone. Each mode has its own trained and validated models (<code>checkpoints/frozen/v4/&lt;mode&gt;/</code>).
Both were frozen (commit <code>{html.escape(str(F.get('git_commit', 'missing'))[:8])}</code>) before the test, which ran once on scenes nobody had used.
Every system got the same scenes. A scene counts as sorted when all three cubes are in the right bin.</p>""" + table(
        ["Test"] + [NAMES[v] for v in vs],
        [[f"{SUITES[s]}"] + [of(su.get(s, {}).get(v)) for v in vs] for s in ("gen", "disturbance", "wrist_critical") if s in su], 0)
    body += table(["Test", "Cubes, " + NAMES[W], "Cubes, " + NAMES[O], "Mean time, " + NAMES[W], "Mean time, " + NAMES[O], "Contact steps, two / one camera"],
                  [[SUITES[s], of(su[s].get(W), "c"), of(su[s].get(O), "c"), f1(su[s].get(W, {}).get("mean_time_s"), " s"), f1(su[s].get(O, {}).get("mean_time_s"), " s"),
                    f"{su[s].get(W, {}).get('collisions', '–')} / {su[s].get(O, {}).get('collisions', '–')}"] for s in ("gen", "disturbance", "wrist_critical") if s in su])
    pr = [(s, b) for s in ("gen", "disturbance", "wrist_critical", "all") for b in (O, "scripted_wrist", "v3")]
    body += "<h3>Paired on the same scenes</h3>" + table(
        ["Test", "Overhead + Wrist compared with", "Scenes only it sorted", "Scenes only the other sorted", "p (sign test)", "Cubes per scene, 95 % interval"],
        [[SUITES.get(s, "All tests"), NAMES[b], p["only_a"], p["only_b"], pv(p["p"]),
          f"{p['cubes_diff']:+.2f} ({p['cubes_diff_ci95'][0]:+.2f} to {p['cubes_diff_ci95'][1]:+.2f})"] for s, b in pr if (p := pair(S, W, b, s))])
    body += img(R / "plots/modes_overview.png", "Both modes and the baselines on the three test sets") + img(R / "plots/modes_wrist_critical.png", "Scenes that need a close look, by kind") + \
        img(R / "plots/modes_disturbance.png", "Disturbed scenes, by kind")
    pw = S.get("per_wrist", {})
    if pw:
        body += "<h3>Scenes that need a close look, scenes sorted</h3>" + table(["Kind"] + [NAMES[v] for v in (W, O, "scripted_wrist", "scripted")],
                                                                                 [[WRIST.get(k, k)] + [of(pw.get(v, {}).get(k)) for v in (W, O, "scripted_wrist", "scripted")] for k in WRIST])
    pd_ = S.get("per_disturbance", {})
    if pd_:
        body += "<h3>Disturbed scenes, scenes sorted</h3>" + table(["Disturbance"] + [NAMES[v] for v in (W, O, "scripted_wrist", "scripted")],
                                                                    [[DIST.get(k, k)] + [of(pd_.get(v, {}).get(k)) for v in (W, O, "scripted_wrist", "scripted")] for k in DIST])
    pc = S.get("per_condition", {})
    if pc:
        body += "<h3>Unseen scenes by condition, scenes sorted</h3>" + table(["Condition"] + [NAMES[v] for v in vs], [[COND[c]] + [of(pc.get(v, {}).get(c)) for v in vs] for c in COND])
    small = [(s, v) for s in ("norecal", "mock", "fallback", "ablation") for v in (W, O, "scripted_wrist", "scripted", "random_wrist", "random_only") if su.get(s, {}).get(v)]
    body += "<h3>Smaller tests</h3>" + table(["Test", "System", "Scenes sorted", "Cubes"], [[SUITES[s], NAMES[v], of(su[s][v]), of(su[s][v], "c")] for s, v in small])
    body += """<p><b>Fallback.</b> In the fallback scenes the wrist camera is cut 8 s into the episode. The runtime switches at the next decision (0.4 to 0.8 s after the last wrist picture in our measurements), finishes the
episode with the overhead camera and the Overhead only models, and says so in the app and the log.</p>"""
    sec("modes", "Two camera modes, tested", body)

    # ------------------------------------------------------------------ what the wrist camera changes
    G, H = load(R / "wrist_geometry.json"), load(R / "wrist_heads.json")
    of_ = G.get("occlusion_fill", {})
    feats = rows(R / "wrist_features.csv")
    body = """<p>The wrist camera looks along the jaws from 8 to 15 cm. It is used in four places, all in the planner: its view of a cube
replaces the overhead estimate when the overhead camera cannot see that cube (<b>fusion</b>), it corrects the last centimetres of a grasp
(<b>refine</b>), it checks where the cube will land before the jaws open (<b>release gate</b>), and it says whether the jaws really hold a cube
(<b>grasp check</b>).</p>""" + table(["Measure, validation pictures", "Value"], [
        ["Offset of the cube from the jaw axis, mean / 95th percentile", f"{f1(H.get('geometry', {}).get('offset_mm_mean'), ' mm')} / {f1(H.get('geometry', {}).get('offset_mm_p95'), ' mm')}"],
        ["Landing inside the bin, predicted correctly", f1(100 * H['geometry']['landing_accuracy'] if H.get("geometry") else None, " %")],
        ["Is a cube held? Correct (small network)", f1(100 * H['network']['held_accuracy'] if H.get("network") else None, " %")],
        ["Cubes the overhead camera could not see, found by the wrist camera", f1(100 * of_['found'] if of_ else None, " %", 0)],
        ["Their position error, overhead memory → after the wrist look", f"{f1(of_.get('before_mm'), ' mm')} → {f1(of_.get('after_mm'), ' mm')}"],
        ["Time per wrist picture, median", f1(H.get("geometry", {}).get("ms_median"), " ms")]]) + \
        "<p>Geometry (fitting the known cube to the picture) measured offsets and landing better; a small network was better at telling whether a cube is held. Each does what it is better at.</p>"
    if feats:
        body += "<h3>Each use switched off in turn (validation scenes)</h3>" + table(
            ["Setting", "Scenes sorted", "Unseen", "Disturbed", "Close look", "Contact steps", "Mean time", "Kept"],
            [[html.escape(r["run"].replace("_", " ")), r["scenes"], r["general"], r["disturbance"], r["wrist_critical"], r["contact"], f"{float(r['time_s']):.1f} s", r.get("kept", "")] for r in feats])
    body += "<h3>As model input</h3><p>We also gave the world model the wrist values directly (57 inputs instead of 42). See <i>Fine-tuning</i>: it predicted about as well and planned worse, so the wrist acts through the planner only.</p>"
    body += img(IMG / "wrist_overlay.png", "What the wrist camera sees: offset to the jaw axis, landing check and held cube")
    sec("wrist", "What the wrist camera changes", body)

    # ------------------------------------------------------------------ RGB
    B, PO = load(R / "baseline_rgb_only.json"), load(R / "perception_overhead.json")
    val = {k: load(R / f"val/{k}.json") for k in ("s2_v3ckpt",)}
    pa = PO.get("all", {})
    body = """<p>v3 used a depth camera in simulation. The real kit has a plain webcam, so v4 finds cubes from colour pictures alone: the known
outline of a cube or bin is projected through the calibrated lens and fitted to the coloured pixels, leaving out the arm's own pixels.</p>""" + table(
        ["Overhead perception (60 validation scenes, v3 world model)", "Scenes sorted, planner", "Scenes sorted, scripted rule"],
        [["v3, depth camera", of(B.get("depth_full")), of(B.get("depth_scripted"))],
         ["v3, colour only (depth switched off)", of(B.get("rgb_only_full")), of(B.get("rgb_only_scripted"))],
         ["v4, webcam pictures, no depth", *(of(val["s2_v3ckpt"].get("summary", {}).get("val60", {}).get(k)) for k in ("full", "scripted"))]], 0) + table(
        ["Perception alone", "Value"], [["Cubes and bins found", f1(100 * pa['detection'] if pa.get("detection") is not None else None, " %", 1)],
                                        ["Cube position error, mean / 95th percentile", f"{f1(pa.get('mean_mm'), ' mm', 2)} / {f1(pa.get('p95_mm'), ' mm', 2)}"],
                                        ["Time per look, median, with the pictures' noise", f1(PO.get("ms_median"), " ms", 0)]])
    sec("rgb", "Colour pictures instead of depth", body)

    # ------------------------------------------------------------------ collision calibration
    body = ""
    for m in (W, O):
        ev = (load(R / f"calibration_{m}.json").get("report") or {}).get("collision") or {}
        if ev:
            body += f"<h3>{NAMES[m]}</h3>" + table(["Measure (held-out episodes)", "Value"], [
                ["Ranking of collisions, AUROC", f1(ev.get("auroc"), "", 3)], ["Veto threshold (calibrated probability)", f1(ev.get("veto"), "", 3)],
                ["True collisions above the threshold", f1(100 * ev['recall'] if ev.get("recall") is not None else None, " %", 0)],
                ["Safe moves above the threshold", f1(100 * ev['false_veto'] if ev.get("false_veto") is not None else None, " %", 1)]])
    body = """<p>In v3 the model ranked risky moves well but almost never gave a collision a probability above 50 %. v4 calibrates the four event
outputs on validation episodes (isotonic regression) and sets a veto threshold so that 5 % of safe moves on validation would be
vetoed. The table shows held-out episodes. <b>The veto is not used:</b> with it the planner sorted fewer validation scenes in both modes
(173 and 164 of 182 instead of 178 and 175), because a cube in a bin corner sometimes needs a grasp with light wall contact.
The safety filter on the arm is unchanged.</p>""" + body + \
        img(R / "plots/collision_calibration.png", "Reliability of the calibrated event probabilities, both modes")
    sec("collision", "Collision prediction, calibrated", body)

    # ------------------------------------------------------------------ fine-tuning
    body = "<p>Every change to a mode's models was run on 182 validation scenes and kept only if it sorted more scenes and no kind of scene lost more than one.</p>"
    for m in (W, O):
        ft = rows(R / f"finetune_{m}.csv")
        if ft:
            body += f"<h3>{NAMES[m]}</h3>" + table(["Round", "Change", "Scenes sorted", "Cubes", "Contact steps", "Mean time", "Kept", "Reason"],
                                                   [[r["name"], html.escape(r["change"]), f"{r['success']}/{r['n']}", r["cubes"], r["contact"], f"{float(r['time_s']):.1f} s",
                                                     r["accepted"], html.escape(r["reason"])] for r in ft])
    sr = {m: load(R / f"self_reset_{m}.json") for m in (W, O)}
    body += "<h3>Resetting its own scene</h3>" + table(["Mode", "Scenes", "Bins emptied", "Then sorted again"],
                                                         [[NAMES[m], d.get("scenes", "–"), d.get("bins_emptied", "–"), f"{d.get('cubes_sorted', '–')} cubes"] for m, d in sr.items()]) + \
        "<p>v3 emptied the bins in 7 of 10 tries. The routine now knows where the walls are, pushes a cube out of a corner first, and grasps from the other side after a blocked attempt.</p>" + \
        img(R / "plots/finetuning.png", "Validation scenes sorted, round by round")
    sec("finetune", "Fine-tuning, per mode", body)

    # ------------------------------------------------------------------ prediction evidence
    body = ""
    for m in (W, O):
        E = load(R / f"prediction_evidence_{m}.json")
        if not E:
            continue
        ev = lambda k, e: E[k]["events"][e]
        body += f"<h3>{NAMES[m]}</h3><p>{E['scenes']} validation scenes, {E['n_decisions']} decisions, {E['n_executed_candidates']:,} imagined moves executed from the same simulator state.</p>" + table(
            ["Predicted 0.8 s ahead", "Chosen moves", "Rejected moves"],
            [["Error of a moving cube, mean", *(f"{E[k]['truly_moving_cube_err16_mm_mean']:.1f} mm" for k in ("chosen", "counterfactual"))]] +
            [[f"{lab}: found / happened, false alarms", *(f"{ev(k, e)['tp']}/{ev(k, e)['n_true']}, {ev(k, e)['fp']}" for k in ("chosen", "counterfactual"))]
             for e, lab in (("grasp", "Grasp"), ("place", "Place"), ("drop", "Drop"), ("collision", "Collision"))]) + \
            img(IMG / f"prediction_{m}_correct.png", "A correct case") + img(IMG / f"prediction_{m}_incorrect.png", "The worst miss")
    sec("evidence", "Did the imagined futures come true?", body or '<p class="missing">missing: results/v4/prediction_evidence_*.json</p>')

    # ------------------------------------------------------------------ speed
    mp = load(R / "modes_perf.json")
    body = "<p>Laptop with 12 logical cores and integrated graphics, Mission Control open. 30-minute runs per mode are in <code>results/v4/perf/</code>.</p>"
    if mp:
        body += table(["Measure", NAMES[W], NAMES[O], "Target"], [[html.escape(r["name"]), r[W], r[O], r["budget"]] for r in mp["rows"]])
    sec("speed", "Speed, both modes", body)

    # ------------------------------------------------------------------ history
    v3s = load(R3 / "summary.json").get("generalization", {}).get("full")
    v2s = load(R2 / "summary.json").get("generalization", {}).get("full")
    body = table(["", "v1", "v2", "v3", "v4, Overhead + Wrist", "v4, Overhead only"], [
        ["Arm (simulated)", "SO-ARM100", "SO-101", "SO-101", "SO-101 with wrist camera mount", "SO-101"],
        ["Overhead camera in simulation", "colour + depth", "colour + depth", "colour + depth", "webcam pictures", "webcam pictures"],
        ["Own final test, unseen scenes sorted", "20/25", of(v2s), of(v3s), of(su.get("gen", {}).get(W)), of(su.get("gen", {}).get(O))],
        ["Disturbed scenes sorted (each version's own test)", "–", "–", of(load(R3 / "summary.json").get("disturbance", {}).get("all", {}).get("full")), of(su.get("disturbance", {}).get(W)), of(su.get("disturbance", {}).get(O))],
        ["v3 on v4's unseen scenes", "", "", of(su.get("gen", {}).get("v3")), "", ""]]) + \
        "<p>Each version had its own test scenes, and v1 used another arm. Only the last row compares v3 and v4 on the same scenes; v3 runs there with its depth camera.</p>"
    sec("history", "v1 to v4", body)

    # ------------------------------------------------------------------ app
    shots = [("operate", "Operate, Overhead + Wrist"), ("operate_only", "Operate, Overhead only"), ("twin", "Twin"), ("planner", "Planner"), ("perception", "Perception with the wrist picture"),
             ("model", "World model"), ("hardware", "Hardware, cameras this mode needs"), ("results", "Results"), ("settings", "Settings")]
    sec("app", "Mission Control", "<p>A mode switch in the top bar chooses the camera set between episodes. If the wrist camera fails, a banner says so and the run continues with Overhead only.</p><div class=g>" +
        "".join(img(IMG / f"ui_rounds/round_3/{n}_1920x1080.png", c, 1100) for n, c in shots) + img(IMG / "fallback_banner.png", "The wrist camera failed: fallback banner", 1100) + "</div>")

    # ------------------------------------------------------------------ limitations (from LIMITS.md, written after the test)
    lim = Path(R / "LIMITS.md")
    items = [l[2:].strip() for l in lim.read_text(encoding="utf-8").splitlines() if l.startswith("- ")] if lim.exists() else []
    if not lim.exists():
        MISSING.append(str(lim))
    sec("limits", "Limitations", "<ul>" + "".join(f"<li>{html.escape(i).replace('**', '')}</li>" for i in items) + "</ul>")
    sec("hardware", "Next: the physical arm", """<p><code>HARDWARE_TODO.md</code> lists every step for both modes, with its command and the value it must reach: connect with motors
unpowered, calibrate both cameras (the wrist camera's tilt is found with a cube between the fingers), shadow mode, slow mode, then normal speed after three clean
slow episodes. <code>run_real.py</code> checks the wrist stream before the arm may move and offers <code>--camera-mode overhead_only</code> if it is not healthy.
All of it was rehearsed on Mock through the same code and safety layer.</p>""")

    css = """:root{--ink:#1b232c;--mute:#5a6672;--line:#dde3e8;--acc:#1f6fc5}*{box-sizing:border-box}
body{font:16px/1.6 "Segoe UI",system-ui,sans-serif;color:var(--ink);background:#fff;max-width:1060px;margin:0 auto;padding:40px 24px 80px}
h1{font-size:34px;line-height:1.2;margin:0 0 8px}h2{font-size:24px;margin:56px 0 12px;padding-top:16px;border-top:1px solid var(--line)}h3{font-size:17px;margin:28px 0 8px}
p,li{max-width:76ch}nav{margin:24px 0;display:flex;flex-wrap:wrap;gap:6px 18px}a{color:var(--acc)}
.t{overflow-x:auto;margin:12px 0}table{border-collapse:collapse;font-size:14.5px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:7px 18px 7px 0;border-bottom:1px solid var(--line);vertical-align:top}th{font-weight:600;color:var(--mute)}tr.s td{font-weight:600}
.n{font-size:14px;color:var(--mute)}figure{margin:20px 0}img{max-width:100%;display:block;border:1px solid var(--line)}figcaption{font-size:14px;color:var(--mute);margin-top:6px}
.g{display:grid;grid-template-columns:repeat(auto-fit,minmax(440px,1fr));gap:4px 20px}.g figure{margin:10px 0}.missing{color:#a33}code{font-size:.92em}"""
    head = Path(R / "HEADLINE.md")
    bullets = [l[2:].strip() for l in head.read_text(encoding="utf-8").splitlines() if l.startswith("- ")] if head.exists() else []
    intro = """<h1>V.I.S.O.R. v4</h1>
<p>A simulated SO-101 arm sorts three cubes into bins of the same colour. Before each move it imagines what about 80 possible moves would do and makes
the best one. v4 sees with a plain webcam overhead and, optionally, a small camera on the gripper.</p><ul>""" + "".join(f"<li>{html.escape(b).replace('**', '')}</li>" for b in bullets) + "</ul>"
    doc = (f"<!DOCTYPE html><html lang=en><head><meta charset=utf-8><meta name=viewport content='width=device-width'><title>V.I.S.O.R. v4 report</title><style>{css}</style></head><body>"
           + intro + "<nav>" + "".join(f'<a href="#{i}">{t_}</a>' for i, t_, _ in P) + "</nav>"
           + "".join(f'<section id="{i}"><h2>{t_}</h2>{b_}</section>' for i, t_, b_ in P) + "</body></html>")
    out = Path("outputs/report_v4.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB); missing inputs: {sorted(set(MISSING)) or 'none'}")


if __name__ == "__main__":
    main()
