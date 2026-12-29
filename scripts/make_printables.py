"""Generate printable calibration targets (A4, exact scale, 10 cm check ruler) + matching sim textures.

    python scripts/make_printables.py

docs/print/checkerboard_9x6_20mm.pdf   intrinsics (9 x 6 inner corners, 20 mm squares)
docs/print/aruco_board_4x3_40mm.pdf    table / camera extrinsics (DICT_4X4_50 GridBoard, 40 mm markers, 12 mm gaps)
docs/print/wrist_marker_20mm.pdf       wrist calibration marker (20 mm magenta disc + cut guide)
docs/print/layout_templates.pdf        evaluation layouts (1:2 diagrams + exact coordinates in mm)
assets/calib/wrist_marker_clip.stl     printable clip that holds the marker on the SO-101 wrist
assets/calib/*.png                     the same patterns as textures for the simulated boards (Mock calibration)

Print at 100 % ("actual size"), then check the 10 cm ruler with a real ruler: within 0.5 mm, else re-print.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visor.hw.calib_targets import ARUCO, CHECKER, MARKER_DIAM_M, aruco_board, aruco_image, checker_image  # noqa: E402

OUT = Path("docs/print")
TEX = Path("assets/calib")


def ruler(c: canvas.Canvas, x: float, y: float) -> None:
    """10 cm check ruler with mm ticks (x, y in points)."""
    c.setLineWidth(0.6)
    c.line(x, y, x + 100 * mm, y)
    for k in range(101):
        h = 4 * mm if k % 10 == 0 else (2.5 * mm if k % 5 == 0 else 1.5 * mm)
        c.line(x + k * mm, y, x + k * mm, y + h)
    c.setFont("Helvetica", 7)
    for k in range(0, 11):
        c.drawCentredString(x + 10 * k * mm, y + 5 * mm, str(k))
    c.drawString(x + 102 * mm, y, "10 cm check ruler: measure! must be 100.0 ± 0.5 mm")


def header(c: canvas.Canvas, title: str, sub: str, W: float, H: float) -> None:
    c.setFont("Helvetica-Bold", 12)
    c.drawString(12 * mm, H - 12 * mm, title)
    c.setFont("Helvetica", 8)
    c.drawString(12 * mm, H - 17 * mm, sub + "   ·   print at 100 % (actual size), no 'fit to page'")


def image_page(c, img: np.ndarray, w_mm: float, h_mm: float, title: str, sub: str) -> None:
    W, H = landscape(A4)
    header(c, title, sub, W, H)
    ok, buf = cv2.imencode(".png", img)
    from io import BytesIO
    x = (W - w_mm * mm) / 2
    y = (H - h_mm * mm) / 2 - 4 * mm
    c.drawImage(ImageReader(BytesIO(buf.tobytes())), x, y, w_mm * mm, h_mm * mm)
    ruler(c, 12 * mm, 8 * mm)
    c.showPage()


def marker_pdf(path: Path) -> None:
    W, H = A4
    c = canvas.Canvas(str(path), pagesize=A4)
    header(c, "VISOR wrist calibration marker", f"Ø{MARKER_DIAM_M * 1000:.0f} mm magenta disc · matte paper · "
           "stick on the clip (assets/calib/wrist_marker_clip.stl), disc centre 30 mm from the wrist axis", W, H)
    r = MARKER_DIAM_M * 1000 / 2 * mm
    for k in range(6):
        cx, cy = 40 * mm + (k % 3) * 60 * mm, H - 70 * mm - (k // 3) * 60 * mm
        c.setFillColorRGB(1.0, 0.0, 1.0)
        c.circle(cx, cy, r, stroke=0, fill=1)
        c.setStrokeColorRGB(0.6, 0.6, 0.6)
        c.setDash(2, 2)
        c.circle(cx, cy, r + 2 * mm, stroke=1, fill=0)
        c.setDash()
    c.setFillColorRGB(0, 0, 0)
    c.setFont("Helvetica", 8)
    c.drawString(20 * mm, 70 * mm, "Six spares. Cut along the dashed circle (2 mm white border helps segmentation).")
    ruler(c, 12 * mm, 12 * mm)
    c.save()


def layouts_pdf(path: Path, n: int = 10, seed0: int = 940000) -> list[dict]:
    """Real-evaluation layouts (seeds 940000+, a range used only for the real-arm protocol)."""
    from visor.paths import load_config
    from visor.hw.camera_guard import camera_down, sample_real
    from visor.sim.randomize import sample_scene
    from visor.sim.scene import Scene, make_reach_check
    sc = Scene()
    chk = make_reach_check(sc)
    down = camera_down(load_config("config.yaml").get("hw", {}))        # the same scenes as scripts/run_real.py
    W, H = A4
    c = canvas.Canvas(str(path), pagesize=A4)
    out = []
    names = ["red", "green", "blue"]
    for k in range(n):
        cfg = sample_real(seed0 + k, "standard") if down else sample_scene(seed0 + k, "layout" if k % 2 else "standard", chk)
        bx, by, byaw = cfg.base
        to_base = lambda p: (np.cos(byaw) * (p[0] - bx) + np.sin(byaw) * (p[1] - by),
                             -np.sin(byaw) * (p[0] - bx) + np.cos(byaw) * (p[1] - by))
        cubes = [to_base(p) for p in cfg.cube_xy]
        bins = [to_base(p) for p in cfg.bin_xy]
        out.append(dict(seed=seed0 + k, cubes_mm=[[round(1000 * v, 1) for v in p] for p in cubes],
                        cube_yaw_deg=[round(float(np.degrees(y - byaw)), 1) for y in cfg.cube_yaw],
                        bins_mm=[[round(1000 * v, 1) for v in p] for p in bins]))
        header(c, f"VISOR real-evaluation layout {k + 1}/{n} (seed {seed0 + k})",
               "robot base frame: origin = shoulder-pan axis on the table, x right, y AWAY from the robot is negative "
               "(forward = -y) · scale 1:2", W, H)
        S = 0.5 * mm * 1000          # 1:2 -> 0.5 mm on paper per mm
        ox, oy = W / 2, H - 40 * mm   # base origin on the page
        c.setStrokeColorRGB(0, 0, 0)
        c.circle(ox, oy, 4 * mm)
        c.drawString(ox + 6 * mm, oy, "robot base (shoulder-pan axis)")
        for r in (0.1, 0.2, 0.25):
            c.setDash(1, 3)
            c.circle(ox, oy, r * S)
        c.setDash()
        cols = [(1, 0.2, 0.2), (0.2, 0.8, 0.3), (0.2, 0.4, 1)]
        for j, (x, y) in enumerate(bins):
            c.setStrokeColorRGB(*cols[j])
            c.rect(ox + x * S - 0.044 * S, oy + y * S - 0.044 * S, 0.088 * S, 0.088 * S)
            c.drawString(ox + x * S - 0.04 * S, oy + y * S + 0.05 * S, f"{names[j]} bin ({1000 * x:.0f}, {1000 * y:.0f}) mm")
        for i, (x, y) in enumerate(cubes):
            c.setFillColorRGB(*cols[i])
            c.saveState()
            c.translate(ox + x * S, oy + y * S)
            c.rotate(float(np.degrees(cfg.cube_yaw[i] - byaw)))
            c.rect(-0.0125 * S, -0.0125 * S, 0.025 * S, 0.025 * S, fill=1, stroke=0)
            c.restoreState()
            c.setFillColorRGB(0, 0, 0)
            c.drawString(ox + x * S + 0.016 * S, oy + y * S - 0.004 * S,
                         f"{names[i]} cube ({1000 * x:.0f}, {1000 * y:.0f}) mm, {np.degrees(cfg.cube_yaw[i] - byaw):.0f}°")
        c.setFillColorRGB(0, 0, 0)
        ruler(c, 12 * mm, 12 * mm)
        c.showPage()
    c.save()
    return out


def clip_stl(path: Path) -> None:
    """Printable marker clip: a C-ring that snaps around the SO-101 wrist motor housing + a 22 mm disc 30 mm out."""
    import trimesh
    ring = trimesh.creation.annulus(r_min=0.0205, r_max=0.0245, height=0.010, sections=64)
    cut = trimesh.creation.box(extents=(0.02, 0.06, 0.02))
    cut.apply_translation((0.022, 0, 0))
    arm = trimesh.creation.box(extents=(0.012, 0.012, 0.004))
    arm.apply_translation((0, 0.0275, 0.003))
    disc = trimesh.creation.cylinder(radius=0.011, height=0.002, sections=48)
    disc.apply_translation((0, 0.030, 0.006))
    try:
        m = trimesh.boolean.difference([ring, cut])
        m = trimesh.util.concatenate([m, arm, disc])
    except Exception:          # no boolean backend: ship the un-cut ring (cut it with a knife / slicer modifier)
        m = trimesh.util.concatenate([ring, arm, disc])
    m.export(str(path))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    TEX.mkdir(parents=True, exist_ok=True)
    chk = checker_image(px_per_mm=8)
    aru = aruco_image(px_per_mm=8)
    cv2.imwrite(str(TEX / "checkerboard.png"), checker_image(px_per_mm=4))
    cv2.imwrite(str(TEX / "aruco_board.png"), aruco_image(px_per_mm=4))
    cw, chh = CHECKER["size_mm"]
    c = canvas.Canvas(str(OUT / "checkerboard_9x6_20mm.pdf"), pagesize=landscape(A4))
    image_page(c, chk, cw, chh, "VISOR intrinsics checkerboard", "9 x 6 inner corners · 20.0 mm squares · glue flat on card")
    c.save()
    aw, ah = ARUCO["size_mm"]
    c = canvas.Canvas(str(OUT / "aruco_board_4x3_40mm.pdf"), pagesize=landscape(A4))
    image_page(c, aru, aw, ah, "VISOR table board (ArUco DICT_4X4_50 GridBoard)",
               "4 x 3 markers · 40.0 mm · 12.0 mm gaps · tape flat on the table: board centre = table origin, long side = table x")
    c.save()
    marker_pdf(OUT / "wrist_marker_20mm.pdf")
    lay = layouts_pdf(OUT / "layout_templates.pdf")
    (OUT / "layout_templates.json").write_text(json.dumps(lay, indent=1), encoding="utf-8")
    clip_stl(TEX / "wrist_marker_clip.stl")
    print("wrote", sorted(p.name for p in OUT.iterdir()), sorted(p.name for p in TEX.iterdir()))


if __name__ == "__main__":
    main()
