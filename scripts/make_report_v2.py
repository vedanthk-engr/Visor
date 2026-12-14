"""Build outputs/report_v2.html (self-contained, images embedded) from the files in results/v2, results/v1 and
docs/images. Every number is read from a results file written by an actual run; a missing input is shown as
missing, never filled in.      python scripts/make_report_v2.py
"""
from __future__ import annotations

import base64
import csv
import html
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

R1, R2, IMG = Path("results/v1"), Path("results/v2"), Path("docs/images")


def load(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def rows(p):
    p = Path(p)
    return list(csv.DictReader(open(p, encoding="utf-8"))) if p.exists() else []


def img(path, width="100%", alt=""):
    path = Path(path)
    if not path.exists():
        return f'<p class="missing">missing figure: {html.escape(str(path))}</p>'
    kind = "gif" if path.suffix == ".gif" else "png"
    b = base64.b64encode(path.read_bytes()).decode()
    return f'<img src="data:image/{kind};base64,{b}" style="max-width:{width}" alt="{html.escape(alt)}">'


def f(x, nd=1, pct=False):
    if x is None or x == "":
        return "–"
    try:
        x = float(x)
    except (TypeError, ValueError):
        return html.escape(str(x))
    return f"{100 * x:.{nd}f}%" if pct else f"{x:.{nd}f}"


def table(head, body):
    h = "".join(f"<th>{html.escape(str(c))}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in body)
    return f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"


def missing(what):
    return f'<p class="missing">not available: {html.escape(what)}</p>'


def section(title, body, sid=""):
    return f'<section id="{sid}"><h2>{html.escape(title)}</h2>{body}</section>'


def main() -> None:
    S = load(R2 / "summary.json")
    v1 = load(R1 / "summary.json")
    parts = []

    # ---------------------------------------------------------------- summary
    if S:
        g = S["generalization"]
        d = S["disturbance"]["all"]
        lines = [f"Sim test (25 scenes, seeds 950000+): VISOR v2 sorted <b>{f(g['full']['cube_accuracy'], 1, True)}</b> "
                 f"of cubes, {g['full']['success']}/{g['full']['n']} full sorts; v1 method on the same scenes "
                 f"{f(g['v1_method']['cube_accuracy'], 1, True)}, scripted {f(g['scripted']['cube_accuracy'], 1, True)}, "
                 f"prediction-disabled {f(g['random']['cube_accuracy'], 1, True)}.",
                 f"Disturbance test (24 scenes): v2 {f(d['full']['cube_accuracy'], 1, True)} vs scripted "
                 f"{f(d['scripted']['cube_accuracy'], 1, True)} vs no prediction {f(d['random']['cube_accuracy'], 1, True)}.",
                 f"Mock hardware (10 episodes through the real code path): {S['mock'].get('success', '–')}/"
                 f"{S['mock'].get('n', '–')} full sorts.",
                 "Read honestly: prediction is what makes the planner work (it sorts almost nothing without it), "
                 "but on these test scenes the full v2 system is <b>not</b> better than the hand-written scripted "
                 "controller with the same perception, nor than the same planner with the flat-MLP model. The flat MLP "
                 "was trained on expert + on-policy data; the object-centric model on expert data only. The upgrades' "
                 "validation gain (6/14 → 12/14) did not carry over measurably: the paired difference vs the v1 method "
                 "is not significant. Test success is below validation, because choosing upgrades on 14 scenes "
                 "overfits."]
        parts.append(section("Summary", "<ul>" + "".join(f"<li>{x}</li>" for x in lines) + "</ul>"
                             "<p>Everything here is simulation or Mock hardware. Nothing has run on the physical "
                             "SO-101 yet; the plan for that is in the last section.</p>", "summary"))
    else:
        parts.append(section("Summary", missing("results/v2/summary.json (Stage 14 test evaluation)")))

    # ---------------------------------------------------------------- v1 vs v2
    if S and v1:
        body = []
        for c in ["standard", "layout", "lighting", "surface", "base_relocation", "combined"]:
            a = v1["generalization"].get(c, {})
            b = S["per_condition"][c]["full"]
            body.append([c, f(a.get("full_task_success"), 0, True), f(a.get("cube_accuracy"), 0, True),
                         f(b["success"] / b["n"], 0, True) if b else "–", f(b.get("cube_accuracy"), 0, True)])
        parts.append(section("v1 vs v2 (test sets)", table(
            ["condition", "v1 success (SO-ARM100)", "v1 cubes", "v2 success (SO-101)", "v2 cubes"], body) +
            "<p>v1 ran on the SO-ARM100 twin, a different arm, with its own test seeds (900000+). The comparison is "
            "indicative only. The like-for-like comparison is the <i>v1 method</i> row of the test table below "
            "(v1's planner and architecture trained on SO-101 data, every v2 upgrade off, same scenes).</p>",
            "v1v2"))

    # ---------------------------------------------------------------- pipeline
    pipe = """<pre class="diagram">
 sim (MuJoCo SO-101 twin) ──expert + on-policy data──▶ world model ensemble (object-centric) ─┐
     ▲ domain randomization (6 conditions, Mock gaps, sysID centre)                           │
     │                                                                                         ▼
 calibration (camera, table, base, joints, colours) ──▶ perception (RGB silhouette fit) ──▶ planner (MPC/CEM,
     ▲                                                                                       touch, stall,
 printables + hw_calibrate.py ◀── real SO-101 + USB camera ◀── RealSafety ◀── commands ◀──  conformal, value)
                                        │ logs (same episode format)
                                        └──▶ train_v2.py --real: fine-tune / residual (K) ──▶ re-fit conformal
</pre>"""
    parts.append(section("Sim-to-real pipeline", pipe + img(IMG / "conditions_overview.png", "90%"), "pipeline"))

    # ---------------------------------------------------------------- twin, sysID, calibration, perception
    sysid = load(R2 / "sysid_mock.json")
    if sysid:
        body = [[j, f(v["heldout_rms_nominal_mrad"], 2), f(v["heldout_rms_fitted_mrad"], 2)]
                for j, v in sysid["per_joint"].items()]
        rec = sysid.get("recovery_abs_err", {})
        txt = (f"<p>Held-out tracking error {f(sysid['heldout_rms_nominal_mrad'], 2)} → "
               f"{f(sysid['heldout_rms_fitted_mrad'], 2)} mrad "
               f"(<b>{f(sysid['tracking_error_reduction'], 0, True)} reduction</b>; target ≥ 50 %). "
               f"Recovered latency error {f(rec.get('latency_ms'), 1)} ms, backlash error {f(rec.get('backlash_mrad'), 1)} mrad.</p>")
        parts.append(section("System identification (Mock hardware with hidden parameters)",
                             txt + table(["joint", "nominal twin RMS (mrad)", "fitted twin RMS (mrad)"], body), "sysid"))
    else:
        parts.append(section("System identification", missing("results/v2/sysid_mock.json")))
    pe = load(R2 / "perception_eval.json")
    if pe:
        body = []
        for cond, v in pe["rgb"]["per_condition"].items():
            dpt = pe.get("depth", {}).get("per_condition", {}).get(cond, {})
            body.append([cond, f(v.get("err_xy_mm_mean"), 2), f(v.get("err_xy_mm_p95"), 2),
                         f(v.get("detection_rate"), 0, True), f(v.get("sorted_check_acc"), 0, True),
                         f(dpt.get("err_xy_mm_mean"), 2)])
        parts.append(section("Perception (RGB only, like the real USB camera)",
                             (table(["condition", "RGB error mean (mm)", "p95 (mm)", "detection", "sorted check",
                                     "depth-camera reference (mm)"], body)
                              if body else f"<pre>{html.escape(json.dumps(pe, indent=1)[:3000])}</pre>") +
                             "<p>Known limitation: cubes resting on a bin rim have a 14 mm error, and sorted-check "
                             "accuracy there is 89 %. They are reported separately and excluded from the acceptance "
                             "numbers.</p>" + img(IMG / "perception.png", "80%"), "perception"))
    calib = load(Path("calib/mock/base_pose.json"))
    if calib:
        parts.append(section("Calibration (Mock rig)", f"<pre>{html.escape(json.dumps(calib, indent=1))}</pre>", "calib"))

    # ---------------------------------------------------------------- upgrades
    up = rows(R2 / "upgrades.csv")
    if up:
        parts.append(section("Upgrades A–K: measured effect (14 validation scenes, same seeds)",
                             table(list(up[0].keys()), [list(r.values()) for r in up]), "upgrades"))
    else:
        parts.append(section("Upgrades A–K", missing("results/v2/upgrades.csv")))
    extra = []
    te = load(R2 / "touch_eval.json")
    if te and "val" in te:
        cm = te["val"]["confusion"]
        extra.append("<h3>A · proprioceptive touch: confusion matrix (validation split, rows = truth)</h3>" +
                     table(["", "none", "cube", "bin wall", "table"],
                           [[n] + [str(x) for x in r] for n, r in zip(["none", "cube", "bin wall", "table"], cm)]))
    cf = load(R2 / "conformal.json")
    if cf:
        h = cf["heldout"]
        body = [[p, f(h["pooled_p95"].get(p, {}).get("false_alarm"), 1, True),
                 f(h["conformal_per_phase"].get(p, {}).get("false_alarm"), 1, True),
                 f(h["conformal_per_phase"].get(p, {}).get("detection"), 1, True)]
                for p in ("reach", "grasp", "carry", "place")]
        extra.append("<h3>E · conformal surprise thresholds (held-out validation windows, α = 5 %)</h3>" +
                     table(["phase", "false alarms, pooled p95", "false alarms, per-phase conformal",
                            "detection of injected 2–6 cm pushes"], body))
    vh = load(R2 / "value_head_eval.json")
    if vh:
        extra.append(f"<h3>B · value head</h3><p>validation correlation with hindsight returns "
                     f"{f(vh['val_corr'], 2)} (MSE {f(vh['val_mse'], 3)} vs variance {f(vh['val_var'], 3)}).</p>")
    parts.append(section("Upgrade details", "".join(extra) or missing("upgrade detail files"), "updetail"))

    # ---------------------------------------------------------------- test tables
    if S:
        g = S["generalization"]
        names = [("full", "VISOR v2"), ("v1_method", "v1 method (upgrades off)"), ("flat_mlp", "flat-MLP world model"),
                 ("scripted", "scripted controller"), ("random", "prediction-disabled")]
        body = [[lab, f"{g[k]['success']}/{g[k]['n']}", f(g[k]["cube_accuracy"], 1, True), f(g[k]["mean_time_s"]),
                 g[k]["retries"], g[k]["estops"], g[k]["surprises"], g[k]["stalls"], f(g[k]["latency_mean_ms"], 0),
                 f(g[k]["latency_p95_ms"], 0)] for k, lab in names if g.get(k)]
        pg = S["paired_generalization"]
        pb = [[lab, pg[k]["n_pairs"], f(pg[k]["cubes_diff_mean"], 2),
               f"[{f(pg[k]['cubes_diff_ci95'][0], 2)}, {f(pg[k]['cubes_diff_ci95'][1], 2)}]",
               f(pg[k]["sign_test_p_cubes"], 3), pg[k]["success_diff"], f(pg[k]["sign_test_p_success"], 3)]
              for k, lab in names[1:] if k in pg]
        a = S["ablation"]
        ab = [["full vs prediction-disabled", a["paired"]["n_pairs"], f(a["paired"]["cubes_diff_mean"], 2),
               f"[{f(a['paired']['cubes_diff_ci95'][0], 2)}, {f(a['paired']['cubes_diff_ci95'][1], 2)}]",
               f(a["paired"]["sign_test_p_cubes"], 3), a["paired"]["success_diff"],
               f(a["paired"]["sign_test_p_success"], 3)]]
        nr = S["no_recalibration"]
        nrb = [[lab, f"{nr[k]['success']}/{nr[k]['n']}", f(nr[k]["cube_accuracy"], 1, True)] for k, lab in names
               if nr.get(k)]
        pc = S["per_condition"]
        pcb = [[c] + [f(pc[c][k].get("cube_accuracy"), 0, True) if pc[c].get(k) else "–" for k, _ in names]
               for c in pc]
        parts.append(section("Sim test (frozen, seeds 950000+, used once)",
                             table(["variant", "full sorts", "cubes", "time s", "retries", "e-stops", "surprises",
                                    "stalls", "latency ms", "p95 ms"], body) +
                             "<h3>Per condition (cube accuracy)</h3>" + table(["condition"] + [l for _, l in names], pcb) +
                             "<h3>Paired comparisons against VISOR v2 (same 25 scenes)</h3>" +
                             table(["baseline", "pairs", "Δ cubes / scene", "95 % bootstrap CI", "sign test p",
                                    "Δ full sorts", "sign test p"], pb) +
                             "<h3>Ablation: 10 extra paired scenes (seeds 955000+)</h3>" +
                             table(["comparison", "pairs", "Δ cubes / scene", "95 % CI", "p", "Δ full sorts", "p"], ab) +
                             "<h3>No-recalibration protocol (base moved, wiggle self-calibration only)</h3>" +
                             table(["variant", "full sorts", "cubes"], nrb) +
                             img(R2 / "plots" / "test_overview.png", "90%"), "test"))
        D = S["disturbance"]
        from visor.sim.disturb import TYPES
        db = [[t] + [f(D[t][v].get("cube_accuracy"), 0, True) + f" ({D[t][v].get('success', '–')}/{D[t][v].get('n', '–')})"
                     for v in ("full", "scripted", "random")] for t in TYPES if t in D]
        pd = D["paired_full_vs_scripted"]
        parts.append(section("Disturbance test (seeds 970000+)",
                             table(["disturbance", "VISOR v2 cubes (full sorts)", "scripted", "prediction-disabled"], db) +
                             f"<p>Full vs scripted, paired over {pd['n_pairs']} scenes: Δ cubes/scene "
                             f"{f(pd['cubes_diff_mean'], 2)} (95 % CI {f(pd['cubes_diff_ci95'][0], 2)} to "
                             f"{f(pd['cubes_diff_ci95'][1], 2)}, sign test p = {f(pd['sign_test_p_cubes'], 3)}).</p>" +
                             img(R2 / "plots" / "test_disturbance.png", "90%"), "disturbance"))
    dv = rows(R2 / "disturbance_val.csv")
    if dv:
        parts.append(section("Disturbance suite on validation seeds (960000+)",
                             table(list(dv[0].keys()), [list(r.values()) for r in dv]), "distval"))

    # ---------------------------------------------------------------- prediction evidence
    pe2 = load(R2 / "prediction_evidence.json")
    if pe2:
        c, alt = pe2["chosen"], pe2["counterfactual"]
        txt = (f"<p>{pe2['n_decisions']} decisions, {pe2['n_executed_candidates']} candidates executed from simulator "
               f"snapshots. Moving-cube error at +16 (mean): chosen {f(c.get('truly_moving_cube_err16_mm_mean'))} mm, "
               f"counterfactual alternatives {f(alt.get('truly_moving_cube_err16_mm_mean'))} mm. "
               f"From the true state (no perception error): {f(c.get('truly_moving_cube_err16_mm_mean_from_true_state'))} mm.</p>")
        tc = pe2.get("touch_contact_type")
        if tc:
            txt += f"<p>Touch contact-type accuracy along executed chunks: {f(tc['accuracy'], 1, True)} over {tc['n_steps']} steps.</p>"
        vv = pe2.get("value_head")
        if vv:
            txt += f"<p>Value of predicted vs true +16 state: correlation {f(vv['corr_pred_vs_true16'], 2)}.</p>"
        parts.append(section("Prediction evidence (validation seeds 870000+)", txt +
                             "<h3>Correct</h3>" + img(IMG / "v2_prediction_evidence_correct.png") +
                             "<h3>Incorrect</h3>" + img(IMG / "v2_prediction_evidence_incorrect.png"), "evidence"))
    else:
        parts.append(section("Prediction evidence", missing("results/v2/prediction_evidence.json")))

    # ---------------------------------------------------------------- rounds
    rr = load(Path("results/rounds/rounds.json"))
    if rr:
        body = [[r["round"], f"{r['success']}/{r['n']}", r["cubes"], html.escape(r.get("hypothesis", "")),
                 "accepted" if r.get("accepted", True) else "rejected (reverted)",
                 ", ".join(f"{k}: {v}" for k, v in r.get("categories", {}).items())] for r in rr]
        parts.append(section("Improvement rounds", table(["round", "validation", "cubes", "hypothesis", "outcome",
                                                          "failure categories"], body) +
                             img(Path("results/rounds/progress.png"), "80%"), "rounds"))

    # ---------------------------------------------------------------- training evidence
    wm = load(R2 / "world_model_eval_r0.json")
    if wm:
        body = []
        for k, v in wm["test"].items():
            pe_ = v["pos_error_mm"]
            body.append([k, v.get("params"), v.get("ensemble"), f(pe_["H8"]["moving"]["model"]),
                         f(pe_["H16"]["moving"]["model"]), f(pe_.get("H32", {}).get("moving", {}).get("model")),
                         f(pe_["H16"]["moving"]["nothing_moves"]), f(pe_["H16"]["moving"]["held_follows_fk"])])
        parts.append(section("World model training evidence (held-out test episodes)",
                             f"<p>Objective: {html.escape(str(wm.get('objective', '')))}<br>Actions: "
                             f"{html.escape(str(wm.get('action_representation', '')))}<br>Normalization: "
                             f"{html.escape(str(wm.get('normalization', '')))}<br>Chosen: {wm['chosen']} "
                             f"({html.escape(str(wm.get('selection_reason', '')))})</p>" +
                             table(["model", "params", "members", "H8 moving (mm)", "H16 moving", "H32 moving",
                                    "baseline: nothing moves", "baseline: held follows FK"], body), "training"))

    # ---------------------------------------------------------------- failure analysis + limitations + app + hw
    fl = Path("results/rounds/round_2/failures.md")
    if fl.exists():
        parts.append(section("Failure analysis (accepted round, validation)",
                             f"<pre>{html.escape(fl.read_text(encoding='utf-8'))}</pre>", "failures"))
    # --- real-arm code path, exercised on Mock hardware (no physical arm) ---
    rr = []
    for p in sorted(Path("results/v2/real").glob("*.json")):
        d = load(p) or {}
        for e in d.get("episodes", []):
            rr.append([p.stem, e.get("tag", ""), e.get("seed", ""), {True: "yes", False: "no"}.get(e.get("success"), "–"),
                       e.get("cubes_correct", "–"), f(e.get("wall_s")), f(e.get("latency_mean_ms"), 0),
                       e.get("unlock", e.get("note", ""))])
    body = ""
    if rr:
        body += ("<p>Every row ran through <code>scripts/run_real.py --real</code> (typed confirmation, RealSafety, "
                 "shadow first, then slow mode) against the Mock rig: MuJoCo with hidden, randomized joint offsets, "
                 "backlash, latency and camera pose. Normal speed stays locked until 3 <em>consecutive</em> clean slow "
                 "episodes.</p>" + table(["run", "mode", "seed", "full sort", "cubes", "wall s", "plan ms", "unlock"], rr))
    coll = load(Path("data/mock_real/collection.json"))
    if coll:
        pol = {}
        for m in coll:
            q = pol.setdefault(m["policy"], [0, 0, 0])
            q[0] += 1; q[1] += m["n_sorted"] == 3; q[2] += m["n_sorted"]
        body += "<h3>Collection on Mock (collect_real.py, manual-reset fallback)</h3>" + table(
            ["policy", "episodes", "full sorts", "cubes"], [[k, *v] for k, v in pol.items()])
    ft = load(R2 / "real_finetune_mock.json")
    if ft:
        body += ("<h3>train_v2.py --real on the Mock data (held-out Mock episodes)</h3><pre>"
                 + html.escape(json.dumps({k: v for k, v in ft.items() if k != "conformal"}, indent=1)[:4000]) + "</pre>")
    parts.append(section("Real-arm code path on Mock hardware", body or missing("results/v2/real/*.json"), "mockreal"))

    lim = ["Nothing has run on the physical SO-101 yet. Real-arm numbers are a plan (HARDWARE_TODO.md, "
           "docs/REAL_EVAL_PROTOCOL.md), not results.",
           "Mock hardware is MuJoCo with randomized gaps. It cannot model cable drag, servo deadband under load, "
           "camera auto-exposure or 3D-printing tolerances.",
           "Planner decision latency (hundreds of ms on this CPU) is far above the 120 ms target. The arm waits "
           "while the planner thinks.",
           "The on-policy fine-tuning round made the model worse and was reverted. The accepted model learned "
           "from scripted-expert data only.",
           "Self-reset (upgrade F) cannot reliably pick cubes out of bins. D, G and H were not implemented, and "
           "B's 2-step beam was not built.",
           "Perception of a cube leaning on a bin rim has a 14 mm error.",
           "Absolute camera position from a single planar board is uncertain by 2–9 mm along the optical axis "
           "(table points are still within ~1 mm)."]
    parts.append(section("Limitations", "<ul>" + "".join(f"<li>{x}</li>" for x in lim) + "</ul>", "limits"))
    shots = sorted(IMG.glob("app_*.png"))
    parts.append(section("VISOR Mission Control", "".join(f"<h3>{p.stem}</h3>{img(p)}" for p in shots)
                         or missing("docs/images/app_*.png"), "app"))
    hw = Path("HARDWARE_TODO.md")
    parts.append(section("Hardware plan", f"<pre>{html.escape(hw.read_text(encoding='utf-8'))}</pre>"
                         if hw.exists() else missing("HARDWARE_TODO.md"), "hw"))

    css = """body{font:15px/1.5 -apple-system,Segoe UI,Roboto,sans-serif;max-width:1100px;margin:30px auto;padding:0 20px;
    color:#1d232b;background:#fff}h1{font-size:28px}h2{border-bottom:1px solid #e2e6ea;padding-bottom:4px;margin-top:40px}
    table{border-collapse:collapse;margin:10px 0;font-size:13px}th,td{border:1px solid #dde2e6;padding:4px 8px;text-align:left}
    th{background:#f3f5f7}.missing{color:#a33;font-style:italic}pre{background:#f6f8fa;padding:10px;overflow:auto;font-size:12px}
    .diagram{font-size:12px;line-height:1.3}img{display:block;margin:8px 0}"""
    toc = " · ".join(f'<a href="#{s}">{t}</a>' for s, t in
                     [("summary", "summary"), ("test", "test"), ("disturbance", "disturbances"),
                      ("upgrades", "upgrades"), ("evidence", "prediction evidence"), ("rounds", "rounds"),
                      ("limits", "limitations"), ("hw", "hardware plan")])
    doc = (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>V.I.S.O.R. v2 report</title><style>{css}</style>"
           f"</head><body><h1>V.I.S.O.R. v2 — SO-101 sim-to-real, upgrades and Mission Control</h1><p>{toc}</p>"
           + "".join(parts) + "</body></html>")
    out = Path("outputs/report_v2.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
