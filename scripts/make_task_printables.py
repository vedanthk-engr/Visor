"""Printable task objects for the real rig, sized from config.yaml (sim twin = real rig). STL units: millimetres.

    .venv/Scripts/python.exe scripts/make_task_printables.py

assets/print/cube_25mm.stl              cube (print 1 each red / green / blue)
assets/print/bin_walls_88x30.stl        bin wall frame, open top and bottom (print 1 each red / green / blue)
assets/print/bin_floor_insert.stl       drop-in bin floor (print 3 in grey; perception needs a non-coloured floor)
assets/print/wrist_marker_clip_mm.stl   assets/calib/wrist_marker_clip.stl rescaled from metres to millimetres

Bin = frame + floor: inner 80 x 80 mm, walls 4 mm thick and 30 mm high, floor 2 mm, as in assets/visor_scene_so101.xml
and visor/perception/real_estimator.py (BIN_HALF 44 mm, BIN_H 30 mm, BIN_FLOOR 2 mm).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import trimesh
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "print"
WALL_MM = 4.0           # bin wall thickness (scene XML: 2 mm half-thickness)
FLOOR_MM = 2.0          # bin floor thickness (real_estimator BIN_FLOOR)
FLOOR_CLEARANCE = 0.3   # per side, so the floor drops into the frame


def square_tube(outer: float, inner: float, h: float) -> trimesh.Trimesh:
    """Watertight square tube (bin wall frame) centred on the origin, z from 0 to h."""
    o, i = outer / 2, inner / 2
    ring = lambda a: [(-a, -a), (a, -a), (a, a), (-a, a)]  # noqa: E731  counter-clockwise seen from +z
    v = [(x, y, z) for z in (0.0, h) for a in (o, i) for x, y in ring(a)]
    # indices: bottom outer 0-3, bottom inner 4-7, top outer 8-11, top inner 12-15
    f = []
    for k in range(4):
        n = (k + 1) % 4
        f += [(k, n, 8 + n), (k, 8 + n, 8 + k)]                       # outer wall, normal outwards
        f += [(4 + k, 12 + n, 4 + n), (4 + k, 12 + k, 12 + n)]        # inner wall, normal inwards
        f += [(8 + k, 8 + n, 12 + n), (8 + k, 12 + n, 12 + k)]        # top rim, normal +z
        f += [(k, 4 + n, n), (k, 4 + k, 4 + n)]                       # bottom rim, normal -z
    m = trimesh.Trimesh(vertices=np.array(v), faces=np.array(f), process=True)
    trimesh.repair.fix_normals(m)
    return m


def check(name: str, m: trimesh.Trimesh) -> None:
    ext = m.bounds[1] - m.bounds[0]
    assert m.is_watertight and m.volume > 0, f"{name}: not a closed solid"
    print(f"{name:28s} {ext[0]:6.1f} x {ext[1]:6.1f} x {ext[2]:5.1f} mm   volume {m.volume / 1000:6.2f} cm3")


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["sim"]
    cube = cfg["cube_size"] * 1000
    inner = cfg["bin_inner"] * 1000
    wall_h = cfg["bin_wall_h"] * 1000
    OUT.mkdir(parents=True, exist_ok=True)

    parts = {
        "cube_25mm.stl": trimesh.creation.box(extents=(cube, cube, cube)),
        "bin_walls_88x30.stl": square_tube(inner + 2 * WALL_MM, inner, wall_h),
        "bin_floor_insert.stl": trimesh.creation.box(
            extents=(inner - 2 * FLOOR_CLEARANCE, inner - 2 * FLOOR_CLEARANCE, FLOOR_MM)),
    }
    clip = trimesh.load(ROOT / "assets" / "calib" / "wrist_marker_clip.stl")
    clip.apply_scale(1000.0)                                   # source file is in metres
    parts["wrist_marker_clip_mm.stl"] = clip

    for name, m in parts.items():
        m.apply_translation(-m.bounds[0])                      # sit on the bed at the origin
        if name != "wrist_marker_clip_mm.stl":
            check(name, m)
        else:
            ext = m.bounds[1] - m.bounds[0]
            print(f"{name:28s} {ext[0]:6.1f} x {ext[1]:6.1f} x {ext[2]:5.1f} mm")
        m.export(str(OUT / name))
    print("wrote", OUT)


if __name__ == "__main__":
    sys.exit(main())
