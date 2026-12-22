"""Per-trial scorecards (v5 Stage 7): one landscape page per Judge Mode trial, after a cover page per session.

Each page: the outcome (sorted / 3, as confirmed by the operator), the scene (final overhead picture), a timeline of
every decision (colour = action, red tick = surprise), the key decisions with predicted against actual cube positions,
latency, safety events, the checkpoint and freeze hashes, and a QR code to the trial's video.

    python scripts/make_scorecards.py results/v5/trials/<session> [...] [--out outputs/scorecards_v5.pdf]
                                      [--video-base URL]   # QR target prefix (default: the video's path in the judge pack)
Used by scripts/make_report_v5.py --pack for the judge pack.
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KIND_HEX = {"reach": "#58a6ff", "descend": "#3fb950", "grasp": "#d29922", "lift": "#a371f7", "carry": "#db61a2", "place": "#39c5cf",
            "release": "#f0883e", "home": "#8b949e", "look": "#bc8cff", "perturb": "#ff7b72", "nudge": "#ffa657"}
COND = {"standard": "Standard", "layout": "Layout change", "lighting": "Lighting change", "surface": "Surface change",
        "base_relocation": "Base moved", "combined": "Combined", "mixed": "Mixed"}


def _v(x, default=None):
    """Values in records/logs may be strings of Python literals (older writers)."""
    if isinstance(x, str):
        try:
            return ast.literal_eval(x)
        except (ValueError, SyntaxError):
            return x if x else default
    return default if x is None else x


def load_steps(unit_dir: Path) -> list[dict]:
    out = []
    for f in sorted((unit_dir / "logs").glob("episode_*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            ch = _v(r.get("chosen"), {}) or {}
            if not isinstance(ch, dict) or "kind" not in ch:     # the episode summary line, not a decision
                continue
            pred = _v(r.get("predicted_state_summary"), {}) or {}
            act = _v(r.get("actual_state_after"), {}) or {}
            out.append(dict(step=int(_v(r.get("step"), 0)), t=float(_v(r.get("sim_time"), 0.0)), kind=ch.get("kind", "?"),
                            cube=ch.get("cube", -1), bin=ch.get("bin", -1), err_mm=1000 * float(_v(r.get("prediction_error"), 0.0)),
                            surprise=bool(_v(r.get("surprise_flag"), False)), lat=float(_v(r.get("latency_ms"), 0.0)),
                            safety=_v(r.get("safety_events"), []) or [], pred=pred.get("cube_pos_16") or pred.get("cube_pos_8"),
                            actual=act.get("cube_pos")))
    return out


def trial_page(c, rec: dict, unit_dir: Path, W: float, H: float, video_url: str | None) -> None:
    from reportlab.graphics import renderPDF
    from reportlab.graphics.barcode import qr
    from reportlab.graphics.shapes import Drawing
    from reportlab.lib.colors import HexColor
    from reportlab.lib.utils import ImageReader
    bg, panel, ink, ink2 = HexColor("#0d1117"), HexColor("#161b22"), HexColor("#e6edf3"), HexColor("#8b949e")
    ok_c, bad_c = HexColor("#3fb950"), HexColor("#f85149")
    c.setFillColor(bg)
    c.rect(0, 0, W, H, fill=1, stroke=0)
    op = _v(rec.get("operator"), {}) or {}
    n_sorted = op.get("n_sorted", _v(rec.get("cubes_correct"), 0))
    success = n_sorted == 3
    # ---- header
    c.setFillColor(ink)
    c.setFont("Helvetica-Bold", 22)
    c.drawString(36, H - 50, f"Trial {rec.get('trial_id', rec.get('uid'))}")
    c.setFont("Helvetica", 11)
    c.setFillColor(ink2)
    blk = rec.get("block", "")
    c.drawString(36, H - 68, f"{COND.get(rec.get('condition'), rec.get('condition'))} · {blk} · arm {rec.get('arm')} · seed {rec.get('seed')} · "
                             f"attempt {rec.get('attempt')} · {rec.get('backend')} · {rec.get('camera_mode')}")
    c.setFillColor(ok_c if success else bad_c)
    c.roundRect(W - 230, H - 72, 194, 46, 8, fill=1, stroke=0)
    c.setFillColor(bg)
    c.setFont("Helvetica-Bold", 22)
    c.drawCentredString(W - 133, H - 57, f"{n_sorted}/3 sorted")
    c.setFillColor(ink2)
    c.setFont("Helvetica", 9)
    by = op.get("by", "operator")
    c.drawRightString(W - 36, H - 84, f"confirmed by {by}" + (f" (override: {op.get('reason')})" if op.get("override") else ""))
    # ---- scene picture
    img = unit_dir / "final.png"
    top = H - 100
    if img.exists():
        ir = ImageReader(str(img))
        iw, ih = ir.getSize()
        w = 300
        h = w * ih / iw
        c.drawImage(ir, 36, top - h, w, h)
        c.setFont("Helvetica", 8)
        c.drawString(36, top - h - 12, "Overhead camera at the end of the trial")
    # ---- facts
    steps = load_steps(unit_dir)
    lat = _v(rec.get("latency"), {}) or {}
    saf = _v(rec.get("safety"), {}) or {}
    fz = _v(rec.get("freeze"), {}) or {}
    t_end = float(_v(rec.get("sim_time_s"), steps[-1]["t"] if steps else 0.0))
    facts = [("Time", f"{t_end:.1f} s"), ("Decisions", str(_v(rec.get("plan_steps"), len(steps)))),
             ("Decision latency", f"{lat.get('mean', 0):.0f} ms mean, {lat.get('p95', 0):.0f} ms p95"),
             ("Surprises (replanned)", str(_v(rec.get("surprises"), sum(s["surprise"] for s in steps)))),
             ("Safety holds", str(saf.get("safety_hold", 0))), ("Light contacts / collisions", f"{saf.get('contact_light', 0)} / {saf.get('collision', 0)}"),
             ("Operator stops", str(saf.get("operator_estop", 0))), ("Wrist fallback", str(_v(rec.get("fallback")) or "no")),
             ("Checkpoint", str(rec.get("checkpoint_id", "–"))), ("Freeze", f"code {fz.get('code_hash', '–')}  {str(fz.get('name', '–'))[:24]}")]
    x0, y = 360, top - 6
    for k, v in facts:
        c.setFillColor(ink2)
        c.setFont("Helvetica", 10)
        c.drawString(x0, y, k)
        c.setFillColor(ink)
        c.setFont("Helvetica-Bold", 10)
        c.drawString(x0 + 150, y, v[:44])
        y -= 16
    # ---- QR to the video
    if video_url:
        q = qr.QrCodeWidget(video_url)
        b = q.getBounds()
        sz = 104
        d = Drawing(sz, sz, transform=[sz / (b[2] - b[0]), 0, 0, sz / (b[3] - b[1]), 0, 0])
        d.add(q)
        c.setFillColor(HexColor("#ffffff"))
        c.rect(W - 36 - sz - 6, top - sz - 6, sz + 12, sz + 12, fill=1, stroke=0)
        renderPDF.draw(d, c, W - 36 - sz, top - sz)
        c.setFillColor(ink2)
        c.setFont("Helvetica", 7)
        c.drawRightString(W - 36, top - sz - 18, "video: " + video_url[-48:])
    # ---- timeline
    ty = 196
    c.setFillColor(ink)
    c.setFont("Helvetica-Bold", 11)
    c.drawString(36, ty + 26, "Timeline (one block per decision; red tick = surprise, the plan was redone)")
    if steps and t_end > 0:
        span = W - 72
        if steps[0]["t"] > 0:                           # before the first decision: calibration / setup
            c.setFillColor(HexColor("#30363d"))
            c.rect(36, ty, span * steps[0]["t"] / t_end, 16, fill=1, stroke=0)
            c.setFillColor(ink2)
            c.setFont("Helvetica", 8)
            c.drawString(40, ty + 5, "setup and calibration")
        for i, s in enumerate(steps):
            t1 = steps[i + 1]["t"] if i + 1 < len(steps) else t_end
            x = 36 + span * s["t"] / t_end
            w = max(1.0, span * (t1 - s["t"]) / t_end - 0.6)
            c.setFillColor(HexColor(KIND_HEX.get(s["kind"], "#6e7681")))
            c.rect(x, ty, w, 16, fill=1, stroke=0)
            if s["surprise"]:
                c.setFillColor(bad_c)
                c.rect(x, ty + 17, 1.6, 7, fill=1, stroke=0)
        lx = 36
        c.setFont("Helvetica", 8)
        for k in [k for k in KIND_HEX if any(s["kind"] == k for s in steps)]:
            c.setFillColor(HexColor(KIND_HEX[k]))
            c.rect(lx, ty - 14, 8, 8, fill=1, stroke=0)
            c.setFillColor(ink2)
            c.drawString(lx + 11, ty - 13, k)
            lx += 62
        c.setFillColor(ink2)
        c.drawRightString(W - 36, ty - 13, f"0 to {t_end:.1f} s")
    # ---- key decisions: surprises first, then the largest prediction errors
    key = sorted(steps, key=lambda s: (not s["surprise"], -s["err_mm"]))[:6]
    key.sort(key=lambda s: s["t"])
    y = ty - 40
    c.setFillColor(ink)
    c.setFont("Helvetica-Bold", 11)
    c.drawString(36, y, "Key decisions: what the world model predicted against what happened")
    y -= 16
    cols = [("Time", 36), ("Action", 90), ("Prediction error", 250), ("Surprise", 360), ("Latency", 430), ("Safety", 510)]
    c.setFont("Helvetica-Bold", 9)
    c.setFillColor(ink2)
    for lab, x in cols:
        c.drawString(x, y, lab)
    c.setFont("Helvetica", 9)
    for s in key:
        y -= 14
        what = s["kind"] + (f" cube {s['cube']}" if s["cube"] >= 0 else "") + (f" -> bin {s['bin']}" if s["bin"] >= 0 else "")
        vals = [f"{s['t']:.1f} s", what, f"{s['err_mm']:.1f} mm", "yes" if s["surprise"] else "–", f"{s['lat']:.0f} ms",
                ", ".join(str(e) for e in s["safety"])[:40] or "–"]
        for (lab, x), v in zip(cols, vals):
            c.setFillColor(bad_c if (lab == "Surprise" and v == "yes") else ink)
            c.drawString(x, y, v)
    c.setFillColor(ink2)
    c.setFont("Helvetica", 7)
    c.drawString(36, 18, f"{rec.get('session')} / {rec.get('uid')}   scene {rec.get('scene_config_id', '')}   source {unit_dir}")
    c.showPage()


def session_units(folder: Path) -> list[tuple[dict, Path]]:
    out = []
    for rj in sorted((folder / "units").glob("*/record.json")):
        try:
            out.append((json.loads(rj.read_text(encoding="utf-8")), rj.parent))
        except json.JSONDecodeError:
            continue
    return out


def video_url_for(rec: dict, unit_dir: Path, base: str | None) -> str | None:
    if not (unit_dir / "video.mp4").exists():
        return None
    rel = f"runs/{rec.get('session', unit_dir.parent.parent.name)}/videos/{rec.get('uid', unit_dir.name)}.mp4"
    return (base.rstrip("/") + "/" + rel) if base else rel


def build(folders: list[Path], out: Path, video_base: str | None = None, cover=None) -> Path:
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.pdfgen import canvas
    W, H = landscape(A4)
    out.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(out), pagesize=(W, H))
    n = 0
    for f in folders:
        if cover is not None:
            cover(c, f, W, H)
        for rec, ud in session_units(f):
            trial_page(c, rec, ud, W, H, video_url_for(rec, ud, video_base))
            n += 1
    c.save()
    print(f"[scorecards] {n} trial pages -> {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "scorecards_v5.pdf"))
    ap.add_argument("--video-base", default=None)
    a = ap.parse_args()
    build([Path(s) for s in a.sessions], Path(a.out), a.video_base)


if __name__ == "__main__":
    main()
