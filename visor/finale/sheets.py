"""Printable placement sheets for finale trials: cube and bin outlines at TRUE SCALE, tiled over A3 or A4 pages.

Sheets are drawn in the robot base frame of the base position *before* the trial (``TrialScene.base_before``):
the robot base outline "A" sits at the top of the sheet, forward (-y of the base) points down the page. For base
relocation the second outline "B" shows where the base must be moved after the objects are placed.

Every trial gets a cover page (instructions, coordinates, checks, a large QR code) followed by its tiles. Tiles overlap
by 15 mm and share a 50 mm registration grid (small crosses labelled in mm) so they can be taped together; every page
carries a 10 cm check ruler ("print at 100 %"). The QR code encodes ``VISOR|<session>|<trial>|<seed>|<condition>|<hash>``
so a photo or video of the sheet identifies the trial.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from visor.finale.scenegen import BIN_OUTER, CUBE, TrialScene

PAPER = {"A3": (420.0, 297.0), "A4": (297.0, 210.0)}       # landscape mm
MARGIN = 10.0          # unprintable border
HEADER = 24.0          # header band (title, QR) on every tile
FOOTER = 14.0          # ruler band
OVERLAP = 15.0
GRID = 50.0
COLS = [(0.86, 0.15, 0.15), (0.10, 0.62, 0.25), (0.15, 0.35, 0.90)]
NAMES = ["red", "green", "blue"]


def base_footprint() -> np.ndarray:
    """Outline (mm, base frame) of the robot base: bounding box of the 'Base' body's geoms in the twin."""
    try:
        import mujoco
        from visor.sim.scene import Scene
        sc = Scene()
        m, d = sc.m, sc.d
        mujoco.mj_forward(m, d)
        bid = m.body("Base").id
        pts = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == bid:
                c, r = d.geom_xpos[g], m.geom_rbound[g]
                pts += [c[:2] - r * 0.7, c[:2] + r * 0.7]
        sc.close()
        p = np.array(pts)
        bx, by = d.xpos[bid][:2]
        lo, hi = p.min(0) - (bx, by), p.max(0) - (bx, by)
        return 1000 * np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
    except Exception:                                             # pragma: no cover
        return np.array([[-55, -45], [55, -45], [55, 45], [-55, 45]], float)


def _to_base(base, p):
    bx, by, byaw = base
    c, s = math.cos(byaw), math.sin(byaw)
    x, y = p[0] - bx, p[1] - by
    return np.array([c * x + s * y, -s * x + c * y]) * 1000.0


def base_moved(ts: TrialScene) -> bool:
    """Does the trial move the base (more than 0.5 mm / 0.1 deg)?"""
    d = np.abs(np.array(ts.base_after) - np.array(ts.base_before))
    return bool(d[0] > 5e-4 or d[1] > 5e-4 or d[2] > math.radians(0.1))


def sheet_geometry(ts: TrialScene) -> dict:
    """Everything on the sheet in mm, base frame of ``base_before``."""
    cfg, b0 = ts.cfg, ts.base_before
    yaw0 = b0[2]
    rot = lambda pts, a: pts @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])  # noqa: E731
    sq = lambda half: np.array([[-half, -half], [half, -half], [half, half], [-half, half]]) * 1000  # noqa: E731
    cubes = [rot(sq(CUBE / 2), cfg["cube_yaw"][i] - yaw0) + _to_base(b0, cfg["cube_xy"][i]) for i in range(3)]
    bins = [rot(sq(BIN_OUTER / 2), -yaw0) + _to_base(b0, cfg["bin_xy"][j]) for j in range(3)]
    fp = base_footprint()
    base_a = fp
    base_b = None
    if base_moved(ts):
        base_b = rot(fp, ts.base_after[2] - yaw0) + _to_base(b0, ts.base_after[:2])
    return dict(cubes=cubes, bins=bins, base_a=base_a, base_b=base_b,
                base_b_origin=None if base_b is None else _to_base(b0, ts.base_after[:2]),
                cube_centres=[_to_base(b0, p) for p in cfg["cube_xy"]],
                bin_centres=[_to_base(b0, p) for p in cfg["bin_xy"]],
                cube_yaw_deg=[math.degrees(cfg["cube_yaw"][i] - yaw0) for i in range(3)])


def qr_payload(session: str, ts: TrialScene) -> str:
    h = hashlib.sha1(json.dumps(ts.cfg, sort_keys=True).encode()).hexdigest()[:8]
    return f"VISOR|{session}|{ts.trial_id}|{ts.seed}|{ts.condition}|{h}"


def tiling(bbox, paper: str) -> tuple[str, list]:
    """Tiles (x0, y0) in mm covering ``bbox`` on the orientation of ``paper`` needing the fewest pages."""
    (x0, y0), (x1, y1) = bbox
    best = None
    for orient, (W, H) in (("landscape", PAPER[paper]), ("portrait", PAPER[paper][::-1])):
        aw, ah = W - 2 * MARGIN, H - 2 * MARGIN - HEADER - FOOTER
        nx = max(1, math.ceil((x1 - x0 - OVERLAP) / (aw - OVERLAP)))
        ny = max(1, math.ceil((y1 - y0 - OVERLAP) / (ah - OVERLAP)))
        if best is None or nx * ny < best[0]:
            tiles = [(x0 + i * (aw - OVERLAP), y1 - j * (ah - OVERLAP)) for j in range(ny) for i in range(nx)]
            best = (nx * ny, orient, tiles, (aw, ah))
    return best[1], best[2], best[3]


def write_sheets(scenes: list[TrialScene], path: str | Path, session: str = "", paper: str = "A3") -> dict:
    """One PDF with a cover page + true-scale tiles per trial. Returns pages per trial."""
    from reportlab.graphics import renderPDF
    from reportlab.graphics.barcode.qr import QrCodeWidget
    from reportlab.graphics.shapes import Drawing
    from reportlab.lib.pagesizes import A3, A4, landscape, portrait
    from reportlab.lib.units import mm
    from reportlab.pdfgen import canvas

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    size = {"A3": A3, "A4": A4}[paper]
    c = canvas.Canvas(str(path))
    c.setTitle(f"VISOR placement sheets {session}")
    pages = {}

    def qr(text, x, y, side):
        w = QrCodeWidget(text)
        b = w.getBounds()
        dr = Drawing(side, side, transform=[side / (b[2] - b[0]), 0, 0, side / (b[3] - b[1]), 0, 0])
        dr.add(w)
        renderPDF.draw(dr, c, x, y)

    def ruler(x, y):
        c.setStrokeColorRGB(0, 0, 0)
        c.setLineWidth(0.5)
        c.line(x, y, x + 100 * mm, y)
        for k in range(101):
            h = 3.5 * mm if k % 10 == 0 else (2.2 * mm if k % 5 == 0 else 1.2 * mm)
            c.line(x + k * mm, y, x + k * mm, y + h)
        c.setFont("Helvetica", 6.5)
        c.drawString(x + 102 * mm, y + 1 * mm, "10 cm check ruler — must measure 100.0 ± 0.5 mm (print at 100 %, no 'fit to page')")

    for ts in scenes:
        g = sheet_geometry(ts)
        payload = qr_payload(session, ts)
        # ---------------- cover page (A4 portrait)
        W, H = portrait(A4)
        c.setPageSize((W, H))
        c.setFont("Helvetica-Bold", 22)
        c.drawString(18 * mm, H - 26 * mm, f"Trial {ts.trial_id}")
        c.setFont("Helvetica", 11)
        c.drawString(18 * mm, H - 34 * mm, f"{ts.block} · condition: {ts.condition} · seed {ts.seed} · session {session}")
        qr(payload, W - 68 * mm, 18 * mm, 50 * mm)
        c.setFont("Helvetica-Bold", 12)
        c.drawString(18 * mm, H - 48 * mm, "What to do")
        txt = c.beginText(18 * mm, H - 55 * mm)
        txt.setFont("Helvetica", 10)
        words, line = ts.instruction.split(), ""
        for w in words:
            if len(line) + len(w) > 70:
                txt.textLine(line)
                line = ""
            line += w + " "
        txt.textLine(line)
        for s in ["", "1. Tape the tiles together on the registration crosses (same mm labels on top of each other).",
                  "2. Lay the sheet with outline A under the robot base (front edge to the arrow).",
                  "3. Put each cube and bin on its outline; check the green ticks in Mission Control (Judge Mode).",
                  "4. Sheet = default mat (it may stay). Surface trials: mark the bin corners with tape, swap in the mat, use the guide.",
                  *(["5. Move the robot base onto outline B (no recalibration: VISOR wiggle-calibrates itself)."]
                    if g["base_b"] is not None else [])]:
            txt.textLine(s)
        c.drawText(txt)
        y = H - 120 * mm
        c.setFont("Helvetica-Bold", 11)
        c.drawString(18 * mm, y, "Positions (mm, base frame A: x right, y towards the robot; forward = -y)")
        c.setFont("Helvetica", 10)
        for i in range(3):
            y -= 6 * mm
            x_, y_ = g["cube_centres"][i]
            c.drawString(22 * mm, y, f"{NAMES[i]} cube   x {x_:7.1f}   y {y_:7.1f}   yaw {g['cube_yaw_deg'][i]:6.1f}°")
        for j in range(3):
            y -= 6 * mm
            x_, y_ = g["bin_centres"][j]
            c.drawString(22 * mm, y, f"{NAMES[j]} bin    x {x_:7.1f}   y {y_:7.1f}")
        if g["base_b_origin"] is not None:
            y -= 6 * mm
            bx_, by_ = g["base_b_origin"]
            c.drawString(22 * mm, y, f"base B pan axis  x {bx_:7.1f}   y {by_:7.1f}   "
                                     f"yaw {math.degrees(ts.base_after[2] - ts.base_before[2]):+.1f}°")
        y -= 12 * mm
        c.setFont("Helvetica-Bold", 11)
        c.drawString(18 * mm, y, "Scene checks (generator)")
        c.setFont("Helvetica", 9)
        ck = ts.checks
        for line in [f"reachable (IK, top-down, every grasp/hover/place/carry pose): {ck.get('reachable')}",
                     f"visible in the calibrated overhead camera: {ck.get('visible', {}).get('ok')}  "
                     f"(margin {ck.get('visible', {}).get('margin_px')} px, min separation {ck.get('visible', {}).get('min_sep_px')} px)",
                     f"detectable by VISOR's perception in the twin render: {ck.get('detectable', {}).get('ok', 'not run')}",
                     f"geometry: {ts.geometry}"]:
            y -= 5 * mm
            c.drawString(22 * mm, y, line)
        c.setFont("Helvetica", 7)
        c.drawString(18 * mm, 12 * mm, payload)
        c.showPage()
        n_pages = 1

        # ---------------- true-scale tiles
        allp = np.vstack(g["cubes"] + g["bins"] + [g["base_a"]] + ([g["base_b"]] if g["base_b"] is not None else []))
        lo, hi = allp.min(0) - 20, allp.max(0) + 20
        orient, tiles, (aw, ah) = tiling((lo, hi), paper)
        W, H = (landscape if orient == "landscape" else portrait)(size)
        for k, (tx, ty) in enumerate(tiles):
            c.setPageSize((W, H))
            ox, oy = MARGIN * mm, (MARGIN + FOOTER) * mm               # drawing area lower-left on the page
            P = lambda p: (ox + (p[0] - tx) * mm, oy + (p[1] - (ty - ah)) * mm)  # noqa: E731  base mm -> page pt
            c.saveState()
            pth = c.beginPath()
            pth.rect(ox, oy, aw * mm, ah * mm)
            c.clipPath(pth, stroke=0, fill=0)
            # registration grid
            c.setStrokeColorRGB(0.6, 0.6, 0.6)
            c.setLineWidth(0.3)
            c.setFont("Helvetica", 5)
            c.setFillColorRGB(0.5, 0.5, 0.5)
            for gx in np.arange(math.floor(tx / GRID) * GRID, tx + aw + GRID, GRID):
                for gy in np.arange(math.floor((ty - ah) / GRID) * GRID, ty + GRID, GRID):
                    u, v = P((gx, gy))
                    c.line(u - 3 * mm, v, u + 3 * mm, v)
                    c.line(u, v - 3 * mm, u, v + 3 * mm)
                    c.drawString(u + 0.8 * mm, v + 0.8 * mm, f"{gx:.0f},{gy:.0f}")

            def poly(pts, rgb, width, dash=None, fill=None, label=None):
                c.setStrokeColorRGB(*rgb)
                c.setLineWidth(width)
                c.setDash(*(dash or ()))
                pp = c.beginPath()
                u, v = P(pts[0])
                pp.moveTo(u, v)
                for q in pts[1:]:
                    pp.lineTo(*P(q))
                pp.close()
                if fill:
                    c.setFillColorRGB(*fill)
                c.drawPath(pp, stroke=1, fill=1 if fill else 0)
                c.setDash()
                if label:
                    ctr = pts.mean(0)
                    c.setFillColorRGB(*rgb)
                    c.setFont("Helvetica-Bold", 8)
                    u, v = P(ctr)
                    c.drawCentredString(u, v - 1.2 * mm, label)

            poly(g["base_a"], (0, 0, 0), 1.2, label="A: robot base now")
            u, v = P((0, 0))
            c.setStrokeColorRGB(0, 0, 0)
            c.line(u - 4 * mm, v, u + 4 * mm, v)
            c.line(u, v - 4 * mm, u, v + 4 * mm)
            ay = g["base_a"][:, 1].min()
            c.line(*P((0, ay - 4)), *P((0, ay - 22)))                              # forward arrow
            c.line(*P((0, ay - 22)), *P((-4, ay - 15)))
            c.line(*P((0, ay - 22)), *P((4, ay - 15)))
            if g["base_b"] is not None:
                poly(g["base_b"], (0.55, 0.1, 0.6), 1.2, dash=(4, 2), label="B: move base here")
            for j in range(3):
                poly(g["bins"][j], COLS[j], 2.2, label=f"{NAMES[j]} bin")
            for i in range(3):
                poly(g["cubes"][i], COLS[i], 1.0, fill=tuple(0.55 + 0.45 * np.array(COLS[i])))
                cu, cv_ = P(g["cube_centres"][i])
                c.setFillColorRGB(*COLS[i])
                c.setFont("Helvetica", 6.5)
                c.drawString(cu + 11 * mm, cv_ - 1 * mm, f"{NAMES[i]} cube")
            c.restoreState()
            c.setStrokeColorRGB(0.3, 0.3, 0.3)
            c.setLineWidth(0.4)
            c.setDash(1, 2)
            c.rect(ox, oy, aw * mm, ah * mm)
            c.setDash()
            # header
            c.setFillColorRGB(0, 0, 0)
            c.setFont("Helvetica-Bold", 13)
            c.drawString(MARGIN * mm, H - (MARGIN + 7) * mm, f"Trial {ts.trial_id} · {ts.condition}")
            c.setFont("Helvetica", 8.5)
            c.drawString(MARGIN * mm, H - (MARGIN + 13) * mm,
                         f"tile {k + 1}/{len(tiles)} ({paper} {orient}) · TRUE SCALE 1:1 · overlap {OVERLAP:.0f} mm on the "
                         f"labelled crosses · seed {ts.seed} · {session}")
            qr(payload, W - (MARGIN + 21) * mm, H - (MARGIN + 21) * mm, 20 * mm)
            ruler(MARGIN * mm, MARGIN * mm)
            c.showPage()
            n_pages += 1
        pages[ts.trial_id] = dict(pages=n_pages, tiles=len(tiles), orientation=orient, payload=payload)
    c.save()
    return pages
