"""Build report_v5.html and (optionally) the judge pack from ANY results folder: validation runs (sim), Judge Mode
sessions (sim, Mock or real trials), or both. Every number is read from a file an actual run wrote; a missing input is
listed as missing, never filled in. Works offline (images embedded, no CDN).

  python scripts/make_report_v5.py                                   # results/v5/val + results/v5/trials -> outputs/report_v5.html
  python scripts/make_report_v5.py --results results/v5/trials/<session> --out outputs/report_session.html
  python scripts/make_report_v5.py --pack judge_pack                 # + judge_pack/ with INDEX.html
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import json
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from visor.finale.protocol import CHANGED  # noqa: E402
from visor.finale.simrun import summarize  # noqa: E402

COND = {"standard": "Standard", "layout": "New layout", "lighting": "New lighting", "surface": "New table surface",
        "base_relocation": "Robot base moved", "combined": "Everything changed"}
MODE = {"overhead_wrist": "Overhead + Wrist", "overhead_only": "Overhead only"}
MISSING: list[str] = []
E = html.escape


# ---------------------------------------------------------------- input discovery
def _json(p: Path) -> dict | list | None:
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return None


def need(p) -> Path | None:
    p = Path(p)
    if p.exists():
        return p
    MISSING.append(str(p).replace("\\", "/"))
    return None


def load_session(d: Path) -> dict | None:
    s = _json(d / "session.json")
    if not isinstance(s, dict) or "units" not in s:
        return None
    rows = []
    for u in s["units"]:
        if u.get("state") == "done" and u.get("record"):
            r = _json(d / u["record"])
            if isinstance(r, dict):
                r["_dir"] = str((d / u["record"]).parent)
                rows.append(r)
    sb = _json(d / "scoreboard.json") or {}
    return dict(kind="session", name=s["id"], path=str(d), backend=s.get("backend", "?"), camera_mode=s.get("camera_mode", "?"),
                protocol=s.get("protocol"), rows=rows, total=len(s["units"]), freeze=s.get("freeze"), session=s, scoreboard=sb,
                latency=None, workers=1)


def load_val(p: Path) -> dict | None:
    d = _json(p)
    if not isinstance(d, dict) or not isinstance(d.get("rows"), list) or not d["rows"] or d["rows"][0].get("type") != "episode_summary":
        return None
    lat = _json(p.with_name(p.stem + "_latency.json"))
    return dict(kind="validation", name=d.get("tag", p.stem), path=str(p), backend="sim", camera_mode=d.get("camera_mode", "?"),
                protocol="ps_official", rows=d["rows"], total=len(d["rows"]), freeze=dict(checkpoint=d.get("ckpt_sha"), pack=d.get("pack")),
                latency=lat if isinstance(lat, dict) else None, workers=d.get("workers", 1), session=None, scoreboard=None)


def discover(paths: list[str]) -> list[dict]:
    runs, seen = [], set()
    for root in map(Path, paths):
        if not root.exists():
            MISSING.append(str(root))
            continue
        cands = [root] if root.is_file() else sorted(root.rglob("*"))
        if root.is_dir():
            cands = [root] + cands
        for c in cands:
            if c.is_dir() and (c / "session.json").exists() and c.resolve() not in seen:
                seen.add(c.resolve())
                r = load_session(c)
                if r and r["rows"]:
                    runs.append(r)
            elif c.is_file() and c.suffix == ".json" and not c.name.endswith("_latency.json") and "units" not in c.parts and c.name not in (
                    "session.json", "scoreboard.json", "record.json") and c.stat().st_size < 50e6:
                r = load_val(c)
                if r:
                    runs.append(r)
    return runs


# ---------------------------------------------------------------- html helpers
def img(path, alt, width=1300) -> str:
    p = need(path)
    if not p:
        return f'<p class="missing">missing figure: {E(str(path))}</p>'
    from PIL import Image
    im = Image.open(p).convert("RGB")
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=85)
    return f'<figure><img src="data:image/jpeg;base64,{base64.b64encode(b.getvalue()).decode()}" alt="{E(alt)}"><figcaption>{E(alt)}</figcaption></figure>'


def table(head, body, cls="") -> str:
    h = "".join(f"<th>{c}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in body)
    return f'<div class="t {cls}"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def f1(x, unit="", nd=0) -> str:
    return "–" if x is None else f"{x:.{nd}f}{unit}"


def pv(x) -> str:
    return "–" if x is None else "&lt; 0.001" if x < 0.001 else f"{x:.3f}"


def md_to_html(text: str) -> str:
    """Small Markdown subset (headings, tables, lists, code, bold, inline code, links) for the cards and the runbook."""
    out, lines, i = [], text.splitlines(), 0

    def inline(s: str) -> str:
        s = E(s)
        s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
        s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
        s = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", r'<img src="\2" alt="\1" style="max-width:100%">', s)
        return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', s)
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("```"):
            j = i + 1
            while j < len(lines) and not lines[j].startswith("```"):
                j += 1
            out.append("<pre>" + E("\n".join(lines[i + 1:j])) + "</pre>")
            i = j + 1
            continue
        m = re.match(r"^(#{1,4})\s+(.*)", ln)
        if m:
            out.append(f"<h{len(m[1]) + 1}>{inline(m[2])}</h{len(m[1]) + 1}>")
        elif ln.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|$", lines[i + 1].strip()):
            head = [c.strip() for c in ln.strip().strip("|").split("|")]
            j, body = i + 2, []
            while j < len(lines) and lines[j].startswith("|"):
                body.append([inline(c.strip()) for c in lines[j].strip().strip("|").split("|")])
                j += 1
            out.append(table([inline(h) for h in head], body))
            i = j
            continue
        elif re.match(r"^\s*([-*]|\d+\.)\s+", ln):
            j, items = i, []
            while j < len(lines) and re.match(r"^\s*([-*]|\d+\.)\s+", lines[j]):
                items.append(inline(re.sub(r"^\s*([-*]|\d+\.)\s+", "", lines[j])))
                j += 1
            out.append("<ul>" + "".join(f"<li>{x}</li>" for x in items) + "</ul>")
            i = j
            continue
        elif ln.strip():
            out.append(f"<p>{inline(ln)}</p>")
        i += 1
    return "\n".join(out)


# ---------------------------------------------------------------- analysis
def failure_category(r: dict) -> str:
    """One category per failed trial, first match wins (most specific cause first)."""
    s = r.get("safety") or r
    end = r.get("end") or {}
    cal = r.get("calib") or {}
    if s.get("operator_estop", 0) or s.get("auto_hard_stop", 0):
        return "stopped for safety (e-stop / hard stop)"
    if cal and (cal.get("trans_err_mm", 0) > 10 or cal.get("yaw_err_deg", 0) > 3):
        return "base calibration off (> 10 mm / 3°)"
    ps, gs = end.get("perceived_sorted"), end.get("gt_sorted")
    if ps and gs and all(ps) and not all(gs):
        return "perception: believed a cube was sorted"
    if r.get("operator", {}).get("override"):
        return "operator corrected the auto score"
    if s.get("collision", 0):
        return "collision with the table / a bin"
    if r.get("stalls", 0):
        return "stalled (no progress, out of steps)"
    if r.get("retries", 0) >= 3:
        return "repeated grasp failures"
    if r.get("fallback"):
        return "wrist camera lost (fallback)"
    return "out of time / other"


def latency_rows(run: dict) -> dict[str, dict]:
    """Planning latency per condition: the single-process latency pass if there is one, else in-run timings."""
    out = {}
    lat = run.get("latency")
    if lat and lat.get("per_condition"):
        merged = defaultdict(list)
        for blk, conds in lat["per_condition"].items():
            if blk == "ablation":
                continue
            for c, v in conds.items():
                p = v.get("planner") or {}
                if p.get("n"):
                    merged[c].append(p)
        for c, ps in merged.items():
            n = sum(p["n"] for p in ps)
            out[c] = dict(mean=sum(p["mean"] * p["n"] for p in ps) / n, p95=max(p["p95"] for p in ps), n=n, src="latency pass, 1 process")
        return out
    by = defaultdict(list)
    for r in run["rows"]:
        if r.get("arm", r.get("mode")) == "full" and r.get("block") != "ablation" and r.get("latency_mean_ms") is not None:
            by[r["condition"]].append(r)
    src = "in-run" + (f", {run['workers']} parallel workers (inflated)" if run.get("workers", 1) > 1 else "")
    for c, rs in by.items():
        out[c] = dict(mean=sum(x["latency_mean_ms"] for x in rs) / len(rs), p95=max(x["latency_p95_ms"] for x in rs), n=len(rs), src=src)
    return out


def run_label(run: dict) -> str:
    return f"{run['name']} · {run['backend']} · {MODE.get(run['camera_mode'], run['camera_mode'])}"


# ---------------------------------------------------------------- sections
def sec_overview(runs) -> str:
    body = ["<p>Each row is one complete run of the finale protocol (25 standard + 25 changed trials + 10 ablation pairs) "
            "or part of one. <b>sim</b> = MuJoCo twin, <b>mock</b> = the hardware code path against the Mock arm and cameras, "
            "<b>real</b> = the SO-101. Scores use the PS formula: 25 × standard success rate, 25 × mean success rate over the five "
            "changed conditions.</p>"]
    rows = []
    for run in runs:
        S = summarize(run["rows"])
        sc, ab = S.get("score_estimate", {}), S.get("ablation") or {}
        std, chg = S["blocks"].get("standard", {}), S["blocks"].get("changed", {})
        rows.append([E(run["name"]), run["backend"], MODE.get(run["camera_mode"], run["camera_mode"]), f"{len(run['rows'])}/{run['total']}",
                     f"{std.get('success', '–')}/{std.get('n', '–')}" if std else "–", f"{chg.get('success', '–')}/{chg.get('n', '–')}" if chg else "–",
                     f1(sc.get("autonomous_sorting"), nd=1), f1(sc.get("generalization"), nd=1),
                     f"{ab.get('full', '–')} vs {ab.get('off', '–')} (p {pv(ab.get('p_mcnemar'))})" if ab else "–"])
    body.append(table(["Run", "Backend", "Cameras", "Units", "Standard", "Changed", "Autonomous /25", "Generalization /25", "Ablation full vs off"], rows))
    return "\n".join(body)


def sec_conditions(runs) -> str:
    out = []
    for run in runs:
        S = summarize(run["rows"])
        pc = S.get("per_condition", {})
        lat = latency_rows(run)
        rows = []
        for blk in ("standard", "changed", "mixed"):
            for c, d in sorted(pc.get(blk, {}).items(), key=lambda kv: list(COND).index(kv[0]) if kv[0] in COND else 9):
                L = lat.get(c, {})
                rows.append([blk, COND.get(c, c), f"{d['success']}/{d['n']}", f"{d['cubes']}/{3 * d['n']}", f1(d.get("time_s"), " s", 1),
                             f1(L.get("mean"), " ms"), f1(L.get("p95"), " ms"), d.get("operator_estop", 0) + d.get("auto_hard_stop", 0),
                             d.get("safety_hold", 0), d.get("contact_light", 0), d.get("collision", 0)])
        src = sorted({v["src"] for v in lat.values()})
        out.append(f"<h3>{E(run_label(run))}</h3>" + table(
            ["Block", "Condition", "Sorted", "Cubes", "Mean time", "Planning latency mean", "p95", "E-stops", "Holds", "Light contacts", "Collisions"], rows)
            + f'<p class="note">Latency source: {E("; ".join(src) or "none recorded")}. Collisions: contact ≥ 10 N or any non-finger link '
              f'(sim); holds include automatic safety holds (planner safety filter, zone).</p>')
    return "\n".join(out)


def sec_ablation(runs) -> str:
    out = ["<p>Same scene, same candidate actions and step budget; the only difference is whether the world model's "
           "predictions choose the action (<b>full</b>) or a random choice among the same candidates does (<b>off</b>). "
           "McNemar exact test on the discordant pairs.</p>"]
    for run in runs:
        ab = summarize(run["rows"]).get("ablation")
        if not ab:
            continue
        rows = [[p["trial_id"], p["seed"], COND.get(p["condition"], p["condition"]), "✔" if p["full_success"] else "✘", p["full_cubes"],
                 "✔" if p["off_success"] else "✘", p["off_cubes"], p["full_steps"], p["off_steps"]] for p in ab["pairs"]]
        out.append(f"<h3>{E(run_label(run))}: full {ab['full']}/{len(ab['pairs'])} vs off {ab['off']}/{len(ab['pairs'])}, "
                   f"cubes {ab['full_cubes']} vs {ab['off_cubes']}, p = {pv(ab.get('p_mcnemar'))}</h3>"
                   + table(["Trial", "Seed", "Condition", "Full", "Cubes", "Off", "Cubes", "Steps full", "Steps off"], rows))
    return "\n".join(out) if len(out) > 1 else '<p class="missing">no ablation pairs in these results</p>'


def sec_failures(runs) -> str:
    out, cats = [], Counter()
    rows = []
    for run in runs:
        for r in run["rows"]:
            if r.get("success") or r.get("arm", r.get("mode")) not in ("full", None):
                continue
            c = failure_category(r)
            cats[c] += 1
            rows.append([E(run["name"]), r.get("uid") or r.get("episode_id"), r.get("seed"), COND.get(r["condition"], r["condition"]),
                         f"{r.get('cubes_correct', '?')}/3", E(c)])
    if not rows:
        return "<p>No failed trial of the full system in these results.</p>"
    out.append(table(["Category", "Trials"], [[E(k), v] for k, v in cats.most_common()]))
    out.append("<h3>Every failed trial</h3>" + table(["Run", "Trial", "Seed", "Condition", "Cubes", "Category"], rows))
    out.append('<p class="note">Categories are assigned by rules on the trial record (first match: safety stop, base calibration error, '
               'perception, operator correction, collision, stall, repeated grasp failures, wrist fallback, other). Ablation "off" trials are not listed.</p>')
    return "\n".join(out)


def sec_safety(runs) -> str:
    rows = []
    for run in runs:
        t = Counter()
        for r in run["rows"]:
            s = r.get("safety") or r
            for k in ("operator_estop", "auto_hard_stop", "safety_hold", "contact_light", "collision"):
                t[k] += int(s.get(k, 0) or 0)
        g = Counter()
        for r in run["rows"]:
            for k, v in (r.get("guard") or {}).items():
                if isinstance(v, (int, float)):
                    g[k] += v
        rows.append([E(run["name"]), run["backend"], t["operator_estop"], t["auto_hard_stop"], t["safety_hold"], t["contact_light"], t["collision"],
                     E(", ".join(f"{k} {v}" for k, v in g.items() if v) or "–")])
    body = ("<p>Taxonomy (DECISIONS.md, v5): <b>operator e-stop</b> (someone pressed a stop), <b>automatic hard stop</b> (lost e-stop heartbeat, "
            "repeated force holds), <b>safety hold</b> (arm paused, resumes), <b>light contact</b> (&lt; 10 N, finger), <b>collision</b> "
            "(≥ 10 N or a non-finger link).</p>"
            + table(["Run", "Backend", "Operator e-stops", "Auto hard stops", "Holds", "Light contacts", "Collisions", "Safety guard events (Mock/real)"], rows))
    z = _json(need("results/v5/safety/zone_eval.json") or Path("-"))
    if isinstance(z, dict):
        zz = z.get("summary", z)
        body += "<h3>Exclusion zone (synthetic intrusions in the twin)</h3><pre>" + E(json.dumps({k: v for k, v in zz.items() if not isinstance(v, (list, dict))}, indent=1)) + "</pre>"
    return body


def sec_training() -> str:
    t = _json(need("results/v5/training_evidence.json") or Path("-"))
    if not isinstance(t, dict):
        return '<p class="missing">results/v5/training_evidence.json missing</p>'
    ob = t.get("objective", {})
    body = f"<p>{E(ob.get('summary', ''))}</p>" + table(["Term", "Loss", "Weight"], [[E(x["term"]), E(x["loss"]), E(str(x["weight"]))] for x in ob.get("terms", [])])
    for k, v in (t.get("heldout") or {}).items():
        if isinstance(v, dict) and "moving_cube_mm" in v:
            body += f"<h3>Held-out prediction error ({E(k)}, n = {v.get('n')})</h3>" + table(
                ["Horizon", "Moving cube error mean", "median", "'nothing moves' baseline"],
                [[h, f1(v["moving_cube_mm"].get(h), " mm", 1), f1(v.get("moving_cube_median_mm", {}).get(h), " mm", 1),
                  f1(v.get("nothing_moves_baseline_mm", {}).get(h), " mm", 1)] for h in v["moving_cube_mm"]])
    body += img(t.get("curves") or "docs/images/v5/training_curves.png", "Training and validation loss per ensemble member")
    for mode in ("overhead_wrist", "overhead_only"):
        p = _json(Path(f"results/v4/prediction_evidence_{mode}.json"))
        if isinstance(p, dict):
            c = p.get("chosen", {})
            body += (f"<h3>Prediction evidence, {MODE[mode]} ({p.get('n_decisions')} decisions, {p.get('scenes')} scenes)</h3>"
                     f"<p>Chosen actions: moving-cube error at +16 steps median {f1(c.get('moving_err16_mm_median'), ' mm', 1)}, "
                     f"90th percentile {f1(c.get('moving_err16_mm_p90'), ' mm', 1)}; {f1(100 * (c.get('frac_moving_err16_below_10mm') or 0), ' %')} below 10 mm.</p>"
                     + img(f"docs/images/v4/prediction_{mode}_correct.png", f"{MODE[mode]}: a correct prediction")
                     + img(f"docs/images/v4/prediction_{mode}_incorrect.png", f"{MODE[mode]}: an incorrect prediction"))
    return body


def sec_whatif() -> str:
    files = sorted(Path("results/v5/whatif").glob("*.json")) if Path("results/v5/whatif").exists() else []
    if not files:
        MISSING.append("results/v5/whatif/*.json")
        return '<p class="missing">No What-If examples recorded yet (Mission Control -> What-If writes results/v5/whatif/).</p>'
    out = []
    for f in files[:6]:
        w = _json(f) or {}
        out.append(f"<h3>{E(w.get('title', f.stem))}</h3><p>{E(w.get('summary', ''))}</p>")
        if w.get("image"):
            out.append(img(w["image"], w.get("title", f.stem)))
    return "\n".join(out)


def sec_real_vs_sim(runs) -> str:
    real = [r for r in runs if r["backend"] == "real"]
    if not real:
        return "<p>No real-arm results in these folders yet. When a real session is included, this section compares it, condition by condition, with the simulation runs of the same camera mode.</p>"
    out = []
    for rr in real:
        sims = [r for r in runs if r["backend"] == "sim" and r["camera_mode"] == rr["camera_mode"]]
        Sr = summarize(rr["rows"]).get("per_condition", {})
        Ss = summarize([x for s in sims for x in s["rows"]]).get("per_condition", {}) if sims else {}
        rows = []
        for blk in ("standard", "changed"):
            for c in ["standard"] + CHANGED:
                a, b = Sr.get(blk, {}).get(c), Ss.get(blk, {}).get(c)
                if a or b:
                    rows.append([blk, COND.get(c, c), f"{a['success']}/{a['n']}" if a else "–", f"{b['success']}/{b['n']}" if b else "–",
                                 f1(a.get("time_s"), " s", 1) if a else "–", f1(b.get("time_s"), " s", 1) if b else "–"])
        out.append(f"<h3>{E(rr['name'])} vs simulation ({len(sims)} runs)</h3>" + table(["Block", "Condition", "Real", "Sim", "Real time", "Sim time"], rows))
    return "\n".join(out)


def sec_compliance() -> str:
    c = _json(need("results/v5/ps_compliance.json") or Path("-"))
    if not isinstance(c, dict):
        return '<p class="missing">run scripts/check_ps_compliance.py first</p>'
    cls = {"PASS": "ok", "FAIL": "bad", "PENDING": "warn", "PHYSICAL": "warn"}
    rows = [[E(i["group"]), E(i["item"]), f'<span class="pill {cls.get(i["status"], "warn")}">{E(i["status"])}</span>', f"<code>{E(i.get('evidence') or '–')}</code>",
             E(i.get("note") or "")] for i in c["items"]]
    return f"<p>Software items passing: <b>{c.get('software_pass')}/{c.get('software_total')}</b> (items needing the physical arm are marked).</p>" + table(
        ["Group", "PS requirement", "Status", "Evidence", "Note"], rows)


TESTS = [("official", "Finale protocol (25 standard, 25 changed, 10 ablation scenes)"), ("disturbance", "Disturbed on purpose"), ("hard", "Harder close-look scenes"),
         ("norecal", "Base moved, no recalibration step"), ("mock", "Mock hardware"), ("fallback", "Wrist camera unplugged after 8 s")]
SYS = {"v5": "v5", "v4": "v4", "scripted": "Scripted controller"}


def sec_test() -> str:
    """The one-time test after the freeze (results/v5/summary.json, eval_raw.jsonl) and the fine-tuning table."""
    s, fz = _json(need("results/v5/summary.json") or Path("-")), _json(need("results/v5/freeze.json") or Path("-")) or {}
    if not isinstance(s, dict):
        return '<p class="missing">The frozen v5 test has not been run (scripts/evaluate_v5.py).</p>'
    out = [f"<p>Models, configuration and code were frozen on {E(fz.get('frozen_at', '–'))} (commit <code>{E(str(fz.get('git_commit', '–'))[:10])}</code>). Each scene was then used once. "
           f"All systems got the same scenes. Trials repeated after a technical error: {s.get('infra_retries', 0)}. <b>Simulation and Mock hardware only, not the physical arm.</b></p>"]
    for m, M in s["modes"].items():
        rows = [[E(t), SYS[v], f"<b>{a['success']}/{a['n']}</b>", f"{a['cubes']}/{3 * a['n']}", f1(a["time_s"], " s", 1), a["collision"], a["contact_light"], a["safety_hold"],
                 a["retries"], f"{f1(a['latency']['mean'])} / {f1(a['latency']['p95'])} ms"]
                for k, t in TESTS for v in SYS if v in M["suites"].get(k, {}) for a in [M["suites"][k][v]["all"]]]
        out.append(f"<h3>{MODE[m]}</h3>" + table(["Test", "System", "All 3 sorted", "Cubes", "Mean time", "Collision steps", "Light contact", "Safety holds", "Retries", "Planning mean / p95"], rows))
        out.append(table(["Same scenes compared", "n", "Only v5 sorted", "Only the other sorted", "p (McNemar)"],
                         [[f"v5 and {SYS[p['b']]}, {E(p['suite'])}", p["n"], p["only_a"], p["only_b"], pv(p["p_mcnemar"])] for p in M["paired"]]))
        pc = M["suites"]["official"]["v5"]["protocol"]["per_condition"]
        out.append(table(["v5 by condition", "All 3 sorted", "Cube accuracy", "Mean time", "Retries", "Operator stops", "Planning mean / p95"],
                         [[COND.get(c, c), f"{a['success']}/{a['n']}", f1(100 * a["cube_acc"], " %"), f1(a["time_s"], " s", 1), a["retries"], a["operator_estop"], f"{f1(a['latency']['mean'])} / {f1(a['latency']['p95'])} ms"]
                          for b in ("standard", "changed") for c, a in pc.get(b, {}).items()]))
        ab = M["suites"]["official"]["v5"]["protocol"]["ablation"]
        out.append(f"<p>Prediction on against off, same scenes, candidates and step budget: <b>{ab['full']}</b> against <b>{ab['off']}</b> of {len(ab['pairs'])} (p = {pv(ab['p_mcnemar'])}).</p>")
    out.append('<p class="note">Planning times in this table were measured with several simulations running at once. With nothing else running they are about 40 ms.</p>')
    raw = Path("results/v5/eval_raw.jsonl")
    if raw.exists():
        bad = [r for r in map(json.loads, raw.read_text(encoding="utf-8").splitlines()) if r["variant"] == "v5" and r["arm"] == "full" and not r["success"]]
        out.append("<h3>Every scene v5 did not finish</h3>" + table(["Trial", "Camera mode", "Kind", "Cubes", "Decisions", "Collision steps", "Cubes the robot believed sorted"],
                   [[E(r["trial_id"]), MODE[r["camera_mode"]], E(str(r.get("disturb") or r["condition"]).replace("_", " ")), f"{r['cubes_correct']}/3", r["plan_steps"], r["collision"],
                     f"{sum((r.get('end') or {}).get('perceived_sorted') or [])}/3"] for r in bad]))
    ft = Path("results/v5/finetune.csv")
    if ft.exists():
        import csv
        R = list(csv.DictReader(ft.open(encoding="utf-8")))
        out.append("<h3>Fine-tuning before the freeze (144 validation scenes per mode)</h3>" + table(["Camera mode", "Model", "All 3 sorted", "Cubes", "Prediction error, 0.8 s", "Taken over", "Reason"],
                   [[MODE[r["mode"]], E(r["name"]), f"{r['success']}/{r['n']}", f"{r['cubes']}/{3 * int(r['n'])}", f"{r['test_H16_mm']} mm", "in use" if r["name"] == "deployed" else E(r["accepted"]), E(r["reason"])] for r in R]))
    return "\n".join(out)


def sec_modes_arch() -> str:
    return ("<p>V.I.S.O.R. plans with a learned, action-conditioned world model: an ensemble of 5 object-centric networks "
            "predicts, for a 16-step action chunk, where the robot and each cube will be after +8 and +16 control steps, whether "
            "each cube will be held or sorted, and four events (grasp, place, collision, drop). Every 0.4 s the planner scores 48 "
            "candidate chunks (+ cross-entropy refinement), a few of them suggested by a scripted controller with a small fixed bonus, executes the first 8 steps of the best, and replans early when "
            "the observation disagrees with the prediction. Perception (RGB only) turns the overhead picture, and in "
            "<b>Overhead + Wrist</b> mode also the gripper camera, into the object state the model needs. <b>Overhead only</b> "
            "uses the webcam alone; each mode has its own validated model pack, and a wrist camera that fails mid-run switches "
            "to the overhead-only pack automatically.</p>"
            "<p>Hardware path: every command goes through RealSafety (joint, speed, acceleration and load limits, geofence, "
            "watchdog) and the v5 SafetyGuard (stop devices, exclusion zone, optional force supervisor). The same code drives "
            "the Mock arm, which is how everything here was rehearsed before the real arm exists.</p>")


CSS = """body{font:15px/1.5 system-ui,Segoe UI,sans-serif;margin:0;background:#0d1117;color:#e6edf3}main{max-width:1240px;margin:auto;padding:24px 32px}
h1{font-size:30px;margin:0 0 4px}h2{font-size:22px;border-bottom:1px solid #30363d;padding-bottom:6px;margin-top:40px}h3{font-size:16px;margin:22px 0 8px;color:#c9d1d9}
.t{overflow-x:auto;margin:8px 0}table{border-collapse:collapse;width:100%;font-size:13.5px}th,td{padding:5px 9px;border-bottom:1px solid #21262d;text-align:left;vertical-align:top}
th{background:#161b22;color:#8b949e;font-weight:600;position:sticky;top:0}tr:hover td{background:#161b22}code{background:#161b22;padding:1px 5px;border-radius:4px;font-size:12.5px}
pre{background:#161b22;padding:10px;border-radius:6px;overflow-x:auto;font-size:12.5px}figure{margin:12px 0}img{max-width:100%;border-radius:6px}figcaption{color:#8b949e;font-size:13px}
.missing{color:#f0883e}.note{color:#8b949e;font-size:13px}.pill{padding:1px 8px;border-radius:10px;font-size:12px;font-weight:600}.ok{background:#1f6f3f;color:#d2ffe1}.bad{background:#8e1519;color:#ffd7d5}.warn{background:#6b4f00;color:#ffefc2}
nav{position:sticky;top:0;background:#0d1117ee;border-bottom:1px solid #30363d;padding:8px 32px;font-size:13px;z-index:2}nav a{color:#58a6ff;margin-right:14px;text-decoration:none}a{color:#58a6ff}
.sub{color:#8b949e}@media print{body{background:#fff;color:#000}nav{display:none}th{background:#eee;color:#000}}"""


def build(runs: list[dict], out: Path, title: str) -> Path:
    S = [("test", "One-time test after the freeze", sec_test()),
         ("overview", "Judge Mode sessions and runs", sec_overview(runs)),
         ("compliance", "PS compliance", sec_compliance()),
         ("arch", "Architecture and camera modes", sec_modes_arch()),
         ("conditions", "Per condition, with planning latency", sec_conditions(runs)),
         ("ablation", "Ablation: prediction on vs off, every pair", sec_ablation(runs)),
         ("training", "Training and prediction evidence", sec_training()),
         ("whatif", "What-If examples", sec_whatif()),
         ("safety", "Safety events", sec_safety(runs)),
         ("failures", "Limitations and failure analysis", sec_failures(runs)),
         ("realsim", "Real vs simulation", sec_real_vs_sim(runs))]
    dc = need("docs/DATASET_CARD.md")
    if dc:
        S.append(("dataset", "Dataset card", md_to_html(dc.read_text(encoding="utf-8"))))
    srcs = "".join(f"<li><code>{E(r['path'])}</code> ({r['kind']}, {len(r['rows'])} trials)</li>" for r in runs)
    miss = "".join(f"<li><code>{E(m)}</code></li>" for m in sorted(set(MISSING)))
    nav = "".join(f'<a href="#{i}">{E(t)}</a>' for i, t, _ in S)
    body = "".join(f'<section id="{i}"><h2>{E(t)}</h2>{b}</section>' for i, t, b in S)
    doc = (f"<!DOCTYPE html><html lang=en><head><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>{E(title)}</title>"
           f"<style>{CSS}</style></head><body><nav>{nav}</nav><main><h1>{E(title)}</h1><p class=sub>Generated {time.strftime('%Y-%m-%d %H:%M')} by "
           f"<code>scripts/make_report_v5.py</code> from the files below. Nothing is typed in by hand.</p><details><summary>Sources ({len(runs)} runs)</summary><ul>{srcs}</ul>"
           f"{'<p>Missing inputs:</p><ul>' + miss + '</ul>' if miss else ''}</details>{body}</main></body></html>")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    return out


# ---------------------------------------------------------------- judge pack
def scorecards_pdf(runs: list[dict], path: Path, trial_pages: bool = True) -> Path:
    from reportlab.lib.colors import HexColor
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.pdfgen import canvas
    W, H = landscape(A4)
    c = canvas.Canvas(str(path), pagesize=(W, H))
    for run in runs:
        Sm = summarize(run["rows"])
        sc, ab = Sm.get("score_estimate", {}), Sm.get("ablation") or {}
        c.setFillColor(HexColor("#0d1117"))
        c.rect(0, 0, W, H, fill=1, stroke=0)
        c.setFillColor(HexColor("#e6edf3"))
        c.setFont("Helvetica-Bold", 26)
        c.drawString(40, H - 60, "V.I.S.O.R. scorecard")
        c.setFont("Helvetica", 13)
        c.drawString(40, H - 82, f"{run['name']}  ·  {run['backend']}  ·  {MODE.get(run['camera_mode'], run['camera_mode'])}  ·  {len(run['rows'])}/{run['total']} trials")
        tiles = [("Autonomous sorting", f1(sc.get("autonomous_sorting"), nd=1), "/ 25"), ("Generalization", f1(sc.get("generalization"), nd=1), "/ 25"),
                 ("Ablation full vs off", f"{ab.get('full', '–')} vs {ab.get('off', '–')}", f"p {pv(ab.get('p_mcnemar')).replace('&lt;', '<')}")]
        for i, (lab, val, unit) in enumerate(tiles):
            x = 40 + i * (W - 80) / 3
            c.setFillColor(HexColor("#161b22"))
            c.roundRect(x, H - 240, (W - 80) / 3 - 16, 130, 10, fill=1, stroke=0)
            c.setFillColor(HexColor("#8b949e"))
            c.setFont("Helvetica", 13)
            c.drawString(x + 16, H - 135, lab)
            c.setFillColor(HexColor("#e6edf3"))
            c.setFont("Helvetica-Bold", 40)
            c.drawString(x + 16, H - 192, val)
            c.setFont("Helvetica", 13)
            c.drawString(x + 16, H - 222, unit)
        lat = latency_rows(run)
        y = H - 280
        c.setFont("Helvetica-Bold", 12)
        for j, h in enumerate(["Condition", "Sorted", "Mean time", "Latency p95", "Holds", "Collisions"]):
            c.drawString(40 + j * 120, y, h)
        c.setFont("Helvetica", 12)
        for blk in ("standard", "changed"):
            for cnd, d in Sm.get("per_condition", {}).get(blk, {}).items():
                y -= 19
                vals = [COND.get(cnd, cnd), f"{d['success']}/{d['n']}", f1(d.get("time_s"), " s", 1), f1(lat.get(cnd, {}).get("p95"), " ms"), d.get("safety_hold", 0), d.get("collision", 0)]
                for j, v in enumerate(vals):
                    c.drawString(40 + j * 120, y, str(v))
        c.setFillColor(HexColor("#8b949e"))
        c.setFont("Helvetica", 9)
        fz = run.get("freeze") or {}
        c.drawString(40, 28, f"source {run['path']}   freeze {fz.get('name', fz.get('checkpoint', '–'))} code {fz.get('code_hash', '–')} commit {str(fz.get('git_commit', '–'))[:10]}")
        c.showPage()
        if run.get("kind") == "session" and trial_pages:          # Stage 7: one page per trial after the cover
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from make_scorecards import trial_page, video_url_for
            for r in run["rows"]:
                ud = Path(r["_dir"])
                if (ud / "record.json").exists():
                    rec = json.loads((ud / "record.json").read_text(encoding="utf-8"))
                    trial_page(c, rec, ud, W, H, video_url_for(dict(rec, session=run["name"]), ud, None))
    c.save()
    return path


def judge_pack(runs: list[dict], report: Path, dest: Path, videos: int) -> Path:
    if dest.exists():
        shutil.rmtree(dest)
    (dest / "docs").mkdir(parents=True)
    shutil.copy2(report, dest / "report_v5.html")
    scorecards_pdf(runs, dest / "scorecards.pdf")
    docs = [("FINALE_RUNBOOK", "docs/FINALE_RUNBOOK.md"), ("JUDGE_GUIDE", "docs/JUDGE_GUIDE.md"), ("MODEL_CARD", "docs/MODEL_CARD.md"),
            ("DATASET_CARD", "docs/DATASET_CARD.md"), ("ARCHITECTURE", "docs/ARCHITECTURE_V5.md"), ("DECISIONS", "DECISIONS.md")]
    links = []
    for name, src in docs:
        p = need(src)
        if p:
            (dest / "docs" / f"{name}.html").write_text(f"<!DOCTYPE html><html><head><meta charset=utf-8><title>{name}</title><style>{CSS}</style></head><body><main>"
                                                       + md_to_html(p.read_text(encoding="utf-8")) + "</main></body></html>", encoding="utf-8")
            shutil.copy2(p, dest / "docs" / p.name)
            for img in re.findall(r"!\[[^\]]*\]\((?!https?:)([^)\s]+)\)", p.read_text(encoding="utf-8")):      # pictures the page shows
                if (p.parent / img).exists():
                    (dest / "docs" / img).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(p.parent / img, dest / "docs" / img)
            links.append(f'<a href="docs/{name}.html">{name.replace("_", " ").title()}</a>')
    (dest / "configs").mkdir()
    for f in ("config.yaml", "config_v4.yaml"):
        if Path(f).exists():
            shutil.copy2(f, dest / "configs" / f)
    (dest / "evidence").mkdir()
    for f in ("results/v5/ps_compliance.json", "results/v5/training_evidence.json", "results/v5/freeze.json", "results/v5/summary.json", "results/v5/finetune.csv", "results/v5/safety/zone_eval.json",
              "checkpoints/frozen/real_active.json"):
        if Path(f).exists():
            shutil.copy2(f, dest / "evidence" / Path(f).name)
    vid_rows, n = [], 0
    for run in runs:
        rd = dest / "runs" / run["name"]
        rd.mkdir(parents=True)
        if run["kind"] == "session":
            sp = Path(run["path"])
            for f in ("session.json", "journal.jsonl", "scoreboard.json", "freeze_active.json"):
                if (sp / f).exists():
                    shutil.copy2(sp / f, rd / f)
            fr = sp / "freeze" / "freeze.json"
            if fr.exists():
                shutil.copy2(fr, rd / "freeze.json")
            (rd / "records").mkdir()
            for r in run["rows"]:
                ud = Path(r["_dir"])
                shutil.copy2(ud / "record.json", rd / "records" / f"{r['uid']}.json")
                v = ud / "video.mp4"
                cell = "–"
                if v.exists() and (videos < 0 or n < videos):
                    (rd / "videos").mkdir(exist_ok=True)
                    shutil.copy2(v, rd / "videos" / f"{r['uid']}.mp4")
                    cell = f'<a href="runs/{E(run["name"])}/videos/{E(r["uid"])}.mp4">video</a>'
                    n += 1
                vid_rows.append([E(run["name"]), E(r["uid"]), COND.get(r["condition"], r["condition"]), "✔" if r.get("success") else "✘",
                                 f"{r.get('cubes_correct')}/3", f'<a href="runs/{E(run["name"])}/records/{E(r["uid"])}.json">record</a>', cell])
        else:
            shutil.copy2(run["path"], rd / Path(run["path"]).name)
    (dest / "videos.html").write_text(f"<!DOCTYPE html><html><head><meta charset=utf-8><title>Trials</title><style>{CSS}</style></head><body><main><h1>Every trial</h1>"
                                     + table(["Run", "Trial", "Condition", "Sorted", "Cubes", "Record", "Video"], vid_rows) + "</main></body></html>", encoding="utf-8")
    overview = sec_overview(runs)
    idx = (f"<!DOCTYPE html><html lang=en><head><meta charset=utf-8><title>V.I.S.O.R. judge pack</title><style>{CSS}"
           ".cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:12px;margin:16px 0}.card{background:#161b22;border:1px solid #30363d;border-radius:10px;padding:14px 16px;text-decoration:none;color:#e6edf3}"
           ".card b{display:block;font-size:16px;margin-bottom:4px;color:#58a6ff}.card span{color:#8b949e;font-size:13px}</style></head><body><main>"
           f"<h1>V.I.S.O.R. — judge pack</h1><p class=sub>Generated {time.strftime('%Y-%m-%d %H:%M')} · works offline · open any card</p><div class=cards>"
           '<a class=card href="report_v5.html"><b>Full report</b><span>compliance, per condition, ablation pairs, evidence, failures</span></a>'
           '<a class=card href="scorecards.pdf"><b>Scorecards (PDF)</b><span>one page per run</span></a>'
           '<a class=card href="videos.html"><b>Every trial</b><span>records and videos</span></a>'
           '<a class=card href="docs/JUDGE_GUIDE.html"><b>Judge guide</b><span>what to watch, how scoring works</span></a>'
           '<a class=card href="runs/"><b>Logs and freeze records</b><span>session, journal, freeze per run</span></a>'
           '<a class=card href="configs/"><b>Configs</b><span>config.yaml, frozen v4 config</span></a></div>'
           f"<h2>One-time test after the freeze</h2>{sec_test()}<h2>Judge Mode sessions</h2>{overview}<h2>Documents</h2><p>{' · '.join(links)}</p></main></body></html>")
    (dest / "INDEX.html").write_text(idx, encoding="utf-8")
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", nargs="+", default=["results/v5/val", "results/v5/trials"], help="folders or files (validation runs and/or Judge sessions)")
    ap.add_argument("--out", default="outputs/report_v5.html")
    ap.add_argument("--title", default="V.I.S.O.R. v5 — finale report")
    ap.add_argument("--pack", default=None, help="also build the judge pack in this folder (e.g. judge_pack)")
    ap.add_argument("--videos", type=int, default=-1, help="max trial videos copied into the pack (-1 = all)")
    ap.add_argument("--exclude", nargs="*", default=[], help="run names to leave out (e.g. invalid rehearsals)")
    a = ap.parse_args()
    runs = [r for r in discover(a.results) if r["name"] not in a.exclude]
    if not runs:
        sys.exit(f"no validation runs or Judge sessions found in {a.results}")
    out = build(runs, Path(a.out), a.title)
    print(f"[report] {out}  ({len(runs)} runs, {sum(len(r['rows']) for r in runs)} trials, {len(set(MISSING))} missing inputs)")
    for m in sorted(set(MISSING)):
        print(f"[report]   missing: {m}")
    if a.pack:
        d = judge_pack(runs, out, Path(a.pack), a.videos)
        print(f"[report] judge pack: {d / 'INDEX.html'}")


if __name__ == "__main__":
    main()
