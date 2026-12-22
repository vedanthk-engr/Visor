"""Overhead-camera stand for VISOR v4, built on TheRobotStudio's official SO-ARM100 overhead mount parts.

VISOR v4 was trained on a picture taken straight down from 78 cm, centred on table point (0, +60 mm), top of the picture
towards the arm (``config.yaml -> cameras.overhead``). The official mount (``assets/overhead_mount/official/``,
Apache-2.0, TheRobotStudio) holds the camera ~47 cm up beside the arm, tilted; this stand keeps the official
``arm_base`` and its puzzle joint and puts the camera where VISOR expects it.

Light build: thin-walled open square tubes (1.7 mm walls, which a 2-wall slicer setting prints solid) joined like
pipes, each piece's spigot sliding into the next piece's tube end, one pair of M2.5 bolts per joint.

Parts (every printed part fits a 180 x 180 x 180 mm printer):

* ``official/arm_base.stl``  the official plate the SO-101 stands on, unchanged
* ``yoke_left.stl``      official puzzle joint at the left back corner of ``arm_base`` + half of the back bar + the
                         post's stub with gussets
* ``yoke_right.stl``     official puzzle joint at the right back corner + the other half of the bar
                         (the halves overlap behind the arm and are bolted with 2 x M2.5)
* ``post_segment.stl``   x5, 25 x 25 mm tube
* ``elbow.stl``          top of the post -> the boom (20 x 20 mm tube), towards the camera
* ``boom_segment.stl``   the boom, a spigot at each end
* ``camera_head.stl``    end of the boom: turns straight forward, then the inner hinge cylinder for the webcam's fork (official-size knuckles,
                         brass M2.5 coupling); the webcam hangs from it facing straight down
* ``assembly_preview.stl`` everything in the table frame (mm) with the SO-101 base, for checking only

The post stands at a back corner (x = -120 mm), not straight behind the arm: VISOR's park pose folds the SO-101 up and
back (up to 14 cm behind the shoulder-pan axis, 21-53 cm high). The boom crosses diagonally from the top of the post
to the table's centre line and the camera head turns it straight forward to the point above the work area, 82 cm up,
far above anything the arm reaches.

Table frame: origin at the table centre, x right, +y towards the arm (shoulder-pan axis at (0, 220)), z up.

Run:  python scripts/make_overhead_mount.py        (needs trimesh + manifold3d: ``pip install trimesh manifold3d``)
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import trimesh
import yaml
from trimesh.transformations import quaternion_matrix, rotation_matrix, translation_matrix

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "assets" / "overhead_mount" / "official"
X, Y, Z = np.eye(3)

# ---- official interface (measured from the official STLs) ---------------------------------------------------------
FOOT_T = 7.2                       # arm_base and foot plate thickness
ARM_LIFT = 7.4                     # the SO-101 seated on arm_base: its 2.4 mm bottom step on the 5 mm pocket floor
# arm_base (px, py, pz) -> table: x = -(pz + 53.43), y = 186.02 - px, z = py + 5
#   (its front screw holes match the SO-101 base's at x = +-27.78, y = 202.89; its round notch lands on (0, 220.2))
# cam_mount_bottom foot (fx, fy, fz) -> table: x = -(fz + 83.52), y = 279.94 - fx, z = fy  (puzzle joint, 0.06 mm gap)
ARM_BASE_T = np.array([[0, 0, -1, -53.43], [-1, 0, 0, 186.02], [0, 1, 0, 5.0], [0, 0, 0, 1]], float)
FOOT_T_MAT = np.array([[0, 0, -1, -83.52], [-1, 0, 0, 279.94], [0, 1, 0, 0.0], [0, 0, 0, 1]], float)
MIRROR_X = np.diag([-1.0, 1, 1, 1])

# ---- tubes and pipe joints -----------------------------------------------------------------------------------------
WALL = 1.7                         # 2 perimeters on each face (4 x 0.42 mm): printed solid with the usual 2-wall setting
POST_S, BOOM_S = 25.0, 20.0        # square tube sizes
SPIGOT_L, FIT = 20.0, 0.2          # spigot length; clearance per side between spigot and tube bore
BOLT_AT = (6.0, 14.0)              # M2.5 bolts, from the joint face
M25_HOLE = 2.8
M25_NUT_R, M25_NUT_DEPTH = 3.0, 2.2  # M2.5 nut: 5 mm across flats

# ---- layout (table frame, mm) --------------------------------------------------------------------------------------
POST_XY = (-120.0, 298.0)
BAR_FRONT, BAR_BACK, BAR_T = 282.0, 312.0, 8.0   # flat bar behind arm_base (its top is the clamp face)
GUSSET_T, GUSSET_H = 5.0, 30.0
N_POST, POST_PITCH = 5, 140.0      # each segment prints 160 mm tall (fits a 180 mm printer)
RISER_TOP = 60.0                   # spigot shoulder of the yoke's stub
ELBOW_FACE = RISER_TOP + N_POST * POST_PITCH          # 760
ELBOW_ARM = 90.0                   # elbow: post axis -> its socket face, along the boom
BOOM_PITCH = 100.0                 # boom tube length between its two shoulders (prints 140 mm tall with both spigots)
TURN_Y = 110.0                     # the boom crosses diagonally to (0, TURN_Y), then the head runs straight forward
HEAD_TAIL = 10.0                   # head tube past the hinge

# ---- webcam hinge: the camera carries the official-size fork; the stand carries the inner cylinder -----------------
# official fork (cam_mount_top): 16.0 mm between the knuckles, knuckles 7.7 mm across, round hole 5.55 mm (the brass
# M2.5 coupling passes through it), hex pocket 4.7 mm across flats.
KNUCKLE_GAP, KNUCKLE_CLEAR, CYL_D, BORE_D, NECK_T = 16.0, 0.2, 7.7, 5.6, 5.0
# assumed webcam geometry when it hangs facing down, body on the arm side of its plate: lens = hinge + (0, +37, -35)
LENS_FROM_HINGE = (0.0, 37.0, -35.0)


# ---- helpers -------------------------------------------------------------------------------------------------------
def box(lo, hi):
    return trimesh.creation.box(bounds=[lo, hi])


def union(ms):
    return trimesh.boolean.union(list(ms), engine="manifold")


def diff(a, cut):
    return trimesh.boolean.difference([a] + list(cut), engine="manifold")


def inter(a, b):
    return trimesh.boolean.intersection([a, b], engine="manifold")


def hull(pts):
    return trimesh.convex.convex_hull(np.asarray(pts, float))


def frame(ex, ey, ez, origin):
    """4x4: piece frame -> table. Piece frame: y_s along the tube, x_s = bolt direction, z_s the other side."""
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = ex, ey, ez, origin
    assert np.isclose(np.linalg.det(M[:3, :3]), 1.0)
    return M


def placed(m, M):
    m = m.copy()
    m.apply_transform(M)
    return m


def cyl(r, h, M, sections=48):
    return trimesh.creation.cylinder(radius=r, height=h, sections=sections, transform=M)


def along(axis):
    """Rotation that turns a z-axis cylinder onto ``axis`` ('x' or 'y')."""
    return rotation_matrix(math.pi / 2, Y) if axis == "x" else rotation_matrix(math.pi / 2, X)


# ---- tube pieces (piece frame) -------------------------------------------------------------------------------------
def sq(s, y0, y1):
    return box([-s / 2, y0, -s / 2], [s / 2, y1, s / 2])


def bore(s):
    return s - 2 * WALL


def spig(s):
    return bore(s) - 2 * FIT


def spigot(s, y, sign=+1):
    """Outer of a spigot whose shoulder is at y, pointing to +y (sign +1) or -y (-1); 0.8 mm chamfered tip."""
    a, L = spig(s), SPIGOT_L
    y_tip = y + sign * L
    body = box([-a / 2, min(y - sign, y_tip - sign * 0.8), -a / 2], [a / 2, max(y - sign, y_tip - sign * 0.8), a / 2])
    tip = hull([(sx * (a / 2 - c), y_tip - sign * (0.8 - c), sz * (a / 2 - c))
                for sx in (-1, 1) for sz in (-1, 1) for c in (0.0, 0.8)])
    return union([body, tip])


def bolt_holes(y, sign=+1, length=40.0):
    """M2.5 holes along x_s at BOLT_AT from a joint face at y, towards sign."""
    return [cyl(M25_HOLE / 2, length, translation_matrix([0, y + sign * b, 0]) @ along("x")) for b in BOLT_AT]


def post_segment():
    """Tube 0..P (its bore is the socket at y = 0), spigot from the shoulder at P; open all through."""
    P, s = POST_PITCH, POST_S
    outer = union([sq(s, 0, P), spigot(s, P)])
    cav = [sq(bore(s), -1, P - 1.0), sq(spig(s) - 2 * WALL, P - 2.0, P + SPIGOT_L + 1)]
    return diff(outer, cav + bolt_holes(0) + bolt_holes(P))


def boom_segment():
    """Boom tube 0..P with a spigot at each end."""
    P, s = BOOM_PITCH, BOOM_S
    outer = union([sq(s, 0, P), spigot(s, 0, -1), spigot(s, P)])
    cav = [sq(bore(s), 1.0, P - 1.0), sq(spig(s) - 2 * WALL, -SPIGOT_L - 1, P + SPIGOT_L + 1)]
    return diff(outer, cav + bolt_holes(0, -1) + bolt_holes(P))


# ---- build ---------------------------------------------------------------------------------------------------------
def build(cfg_path: Path):
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cam = cfg["cameras"]["overhead"]
    lens = np.array([cam["center"][0] * 1000, cam["center"][1] * 1000, cam["height"] * 1000], float)
    if abs(lens[0]) > 1e-6:
        raise SystemExit("this stand assumes the overhead camera on the x = 0 line")
    A = trimesh.load(OFFICIAL / "arm_base.stl")
    B = trimesh.load(OFFICIAL / "cam_mount_bottom.stl")
    px, py = POST_XY
    hinge = lens - np.array(LENS_FROM_HINGE)
    boom_z = hinge[2] + CYL_D / 2 + 3.0 + BOOM_S / 2           # boom underside 3 mm above the hinge cylinder
    top = boom_z + BOOM_S / 2
    assert top - ELBOW_FACE > SPIGOT_L + BOOM_S + 2, "elbow column too short for its socket and the boom"

    # official puzzle-joint lug (cut from the official foot), at the left back corner; the right one is its mirror
    lug = placed(inter(B, box([0, -1, -10.5], [37.4, FOOT_T, 12.0])), FOOT_T_MAT)        # x -73.5 .. -95.5
    lug_x_out = float(lug.bounds[0][0])
    conn = box([lug_x_out, 268.0, 0], [-80.0, BAR_FRONT + 1, FOOT_T])                     # lug -> bar, outside arm_base

    # ---- left yoke: lug, bar half, post stub, gussets ----
    h = POST_S / 2
    xl0 = px - h - 2 * 25.0                                                              # 25 mm gusset + 25 mm clamp pad
    lap0, lap1 = -40.0, -10.0                                                            # yoke_left stays 172.5 mm wide
    R_post = lambda z: frame(Y, Z, X, [px, py, z])                                       # noqa: E731
    stub = diff(union([sq(POST_S, BAR_T - 0.5, RISER_TOP), spigot(POST_S, RISER_TOP)]),
                [sq(bore(POST_S), BAR_T + 1.0, RISER_TOP - 1.0), sq(spig(POST_S) - 2 * WALL, RISER_TOP - 2, RISER_TOP + SPIGOT_L + 1)]
                + bolt_holes(RISER_TOP))
    parts = [lug, conn,
             box([xl0, BAR_FRONT, 0], [lap0, BAR_BACK, BAR_T]),
             box([lap0 - 0.5, BAR_FRONT, 0], [lap1, BAR_BACK, BAR_T / 2]),               # lower half of the lap
             box([px - h - 5, 268.0, 0], [px + h + 5, BAR_FRONT + 1, BAR_T]),           # pad for the front gusset
             placed(stub, R_post(0))]
    g, t = GUSSET_H, GUSSET_T / 2
    parts.append(hull([(x, y, z) for x in (px - t, px + t)                                 # front gusset (towards the arm)
                       for y, z in ((py - h + 0.5, BAR_T - 0.5), (py - h + 0.5, BAR_T + g), (269.0, BAR_T - 0.5))]))
    for s in (1, -1):                                                                    # side gussets along the bar
        x_in, x_out = px + s * (h - 0.5), px + s * (h + 25.0)
        parts.append(hull([(x, y, z) for y in (py - t, py + t)
                           for x, z in ((x_in, BAR_T - 0.5), (x_in, BAR_T + g), (x_out, BAR_T - 0.5))]))
    yoke_left = union(parts)
    lap_bolts = [(-32.0, 297.0), (-18.0, 297.0)]
    cut = []
    for bx, by in lap_bolts:
        cut.append(cyl(M25_HOLE / 2, 40, translation_matrix([bx, by, 0])))
        cut.append(cyl(M25_NUT_R, M25_NUT_DEPTH * 2, translation_matrix([bx, by, 0]), sections=6))   # nut from below
    yoke_left = diff(yoke_left, cut)

    # ---- right yoke: mirrored lug, bar half (upper half of the lap) ----
    lug_r, conn_r = placed(lug, MIRROR_X), placed(conn, MIRROR_X)
    xr1 = -lug_x_out
    yoke_right = union([lug_r, conn_r,
                        box([lap1, BAR_FRONT, 0], [xr1, BAR_BACK, BAR_T]),
                        box([lap0, BAR_FRONT, BAR_T / 2], [lap1 + 0.5, BAR_BACK, BAR_T])])
    yoke_right = diff(yoke_right, [cyl(M25_HOLE / 2, 40, translation_matrix([bx, by, 0])) for bx, by in lap_bolts])

    # ---- post ----
    seg = post_segment()
    posts = [placed(seg, R_post(RISER_TOP + i * POST_PITCH)) for i in range(N_POST)]

    # ---- boom direction: diagonally from the post axis to the turn above the table's centre line ----
    turn = np.array([hinge[0], TURN_Y])
    d2 = turn - np.array(POST_XY)
    run = float(np.linalg.norm(d2))
    d = np.r_[d2 / run, 0]
    R_d = lambda s: frame(np.cross(d, Z), d, Z, [px + d[0] * s, py + d[1] * s, boom_z])  # noqa: E731

    # ---- elbow: column (socket for the post) + arm along the boom ending in a socket ----
    col_h = top - ELBOW_FACE
    elbow = union([placed(sq(POST_S, 0, col_h), R_post(ELBOW_FACE)), placed(sq(BOOM_S, 0, ELBOW_ARM), R_d(0))])
    elbow = diff(elbow, [placed(sq(bore(POST_S), -1, col_h + 1), R_post(ELBOW_FACE)),
                         placed(sq(bore(BOOM_S), 0, ELBOW_ARM + 1), R_d(0))]
                 + [placed(c, R_post(ELBOW_FACE)) for c in bolt_holes(0)]
                 + [placed(c, R_d(ELBOW_ARM)) for c in bolt_holes(0, -1)])

    # ---- boom ----
    bseg = boom_segment()
    s1 = ELBOW_ARM                                   # boom's near shoulder = elbow socket face
    s0 = s1 + BOOM_PITCH                             # far shoulder = head socket face
    boom = placed(bseg, R_d(s1))

    # ---- camera head: socket at s0, diagonal to the turn, rounded corner, straight forward (-y) to past the hinge,
    #      neck + inner hinge cylinder ----
    head_len = run - s0                                  # diagonal part, socket face -> turn
    assert head_len > SPIGOT_L + 8, head_len
    cyl_len = KNUCKLE_GAP - 2 * KNUCKLE_CLEAR
    zb = boom_z - BOOM_S / 2
    R_leg = frame(np.cross(-Y, Z), -Y, Z, [turn[0], turn[1], boom_z])
    leg_len = turn[1] - (hinge[1] - HEAD_TAIL)
    head = union([placed(sq(BOOM_S, 0, head_len + BOOM_S / 2), R_d(s0)),
                  placed(sq(BOOM_S, -BOOM_S / 2, leg_len), R_leg),
                  cyl(BOOM_S / 2, BOOM_S, translation_matrix([turn[0], turn[1], boom_z]), 48),
                  cyl(CYL_D / 2, cyl_len, translation_matrix(hinge) @ along("x"), 64),
                  box([hinge[0] - cyl_len / 2, hinge[1] - NECK_T / 2, hinge[2]],
                      [hinge[0] + cyl_len / 2, hinge[1] + NECK_T / 2, zb + 1.0])])
    head = diff(head, [placed(sq(bore(BOOM_S), -1, head_len), R_d(s0)),
                       placed(sq(bore(BOOM_S), 0, leg_len + 1), R_leg),
                       cyl(BORE_D / 2, cyl_len + 10, translation_matrix(hinge) @ along("x"))]
                + [placed(c, R_d(s0)) for c in bolt_holes(0)])

    parts = dict(arm_base=placed(A, ARM_BASE_T), yoke_left=yoke_left, yoke_right=yoke_right, post=posts, elbow=elbow,
                 boom=boom, camera_head=head)
    single = dict(yoke_left=yoke_left, yoke_right=yoke_right, post_segment=seg, elbow=elbow, boom_segment=bseg,
                  camera_head=head)
    info = dict(lens=lens, hinge=hinge, run=run, head_len=head_len, cyl_len=cyl_len, boom_bottom=zb, boom_z=boom_z,
                top=top, d=d, turn=turn, leg_len=leg_len)
    return parts, single, info


def picture_top_edge(cfg, lens, z) -> float:
    """y of the trained picture's top edge (towards the arm) at height z."""
    cam = cfg["cameras"]["overhead"]
    a, b = cam["aspect"]
    half_v = math.tan(math.radians(cam["diag_fov_deg"]) / 2) * b / math.hypot(a, b)
    return lens[1] + (lens[2] - z) * half_v


def so101_base():
    m = trimesh.load(ROOT / "assets" / "so101" / "meshes_full" / "base_so101_v2.stl")
    T = translation_matrix([0, 0.22, 0]) @ translation_matrix([0, 0.0388, 0]) @ \
        quaternion_matrix([0.70710678, 0, 0, -0.70710678]) @ translation_matrix([-0.00636471, 0, -0.0024]) @ \
        quaternion_matrix([0.5, 0.5, 0.5, 0.5])
    m.apply_transform(T)
    m.apply_scale(1000.0)
    return m


def to_print(m, R=None):
    m = m.copy()
    if R is not None:
        m.apply_transform(R)
    b = m.bounds
    m.apply_translation([-(b[0][0] + b[1][0]) / 2, -(b[0][1] + b[1][1]) / 2, -b[0][2]])
    return m


def grams(m, rho=1.24, shell_mm=0.9, infill=0.20):
    """Rough filament estimate: ~0.9 mm under every surface solid (2 walls, ~1 mm skins), 20 % of the rest."""
    V, A = m.volume / 1000.0, m.area / 100.0
    sh = min(V, A * shell_mm / 10.0)
    return rho * (sh + infill * (V - sh))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    ap.add_argument("--out", type=Path, default=ROOT / "assets" / "overhead_mount")
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    parts, single, d = build(a.config)
    out = a.out
    (out / "base_extension.stl").unlink(missing_ok=True)                                  # earlier version of this stand

    up = rotation_matrix(math.pi / 2, X)                                                  # tube axis up
    flip = rotation_matrix(math.pi, X)                                                    # top face on the bed
    to_print(single["yoke_left"]).export(out / "yoke_left.stl")
    to_print(single["yoke_right"], flip).export(out / "yoke_right.stl")
    to_print(single["post_segment"], up).export(out / "post_segment.stl")                 # socket on the bed
    to_print(single["boom_segment"], up).export(out / "boom_segment.stl")
    to_print(single["elbow"], flip).export(out / "elbow.stl")
    to_print(single["camera_head"], flip).export(out / "camera_head.stl")

    allp = [parts["arm_base"], parts["yoke_left"], parts["yoke_right"], *parts["post"], parts["elbow"], parts["boom"],
            parts["camera_head"]]
    table = box([-300, -300, -15], [300, 300, 0])
    trimesh.util.concatenate([table, so101_base(), *allp]).export(out / "assembly_preview.stl")
    # every part in place (table frame, mm) for the simulation demo (scripts/demo_overhead_mount.py)
    asm = out / "assembled"
    asm.mkdir(exist_ok=True)
    for f in asm.glob("*.stl"):
        f.unlink()
    named = [("arm_base", parts["arm_base"]), ("yoke_left", parts["yoke_left"]), ("yoke_right", parts["yoke_right"]),
             *[(f"post_{i + 1}", p) for i, p in enumerate(parts["post"])],
             ("elbow", parts["elbow"]), ("boom", parts["boom"]), ("camera_head", parts["camera_head"])]
    for n, m in named:
        m.export(asm / f"{n}.stl")
    (asm / "layout.yaml").write_text(yaml.safe_dump(dict(
        units="mm, table frame", parts=[n for n, _ in named], post_xy=list(POST_XY), post_section=POST_S,
        post_z=[0.0, float(d["top"])], boom_section=BOOM_S, boom_from=list(POST_XY), boom_to=[float(v) for v in d["turn"]],
        leg_y=[float(d["hinge"][1] - HEAD_TAIL), float(d["turn"][1] + BOOM_S / 2)],
        boom_z=[float(d["boom_bottom"]), float(d["top"])], hinge=[float(v) for v in d["hinge"]],
        bar=[[float(parts["yoke_left"].bounds[0][0]), BAR_FRONT, 0.0], [float(parts["yoke_right"].bounds[1][0]), BAR_BACK, BAR_T]],
        lens=[float(v) for v in d["lens"]], lens_from_hinge=list(LENS_FROM_HINGE), arm_lift=ARM_LIFT)), encoding="utf-8")

    total = 0.0
    qty = dict(post_segment=N_POST)
    for f in ("yoke_left", "yoke_right", "post_segment", "elbow", "boom_segment", "camera_head"):
        m = trimesh.load(out / f"{f}.stl")
        e, g, q = m.extents, grams(m), qty.get(f, 1)
        total += g * q
        flag = "" if e.max() <= 175 and m.is_watertight else "   <-- CHECK"
        print(f"{f + '.stl':20s} x{q}  {e[0]:6.1f} x {e[1]:6.1f} x {e[2]:6.1f} mm   ~{g:4.0f} g each{flag}")
    ab = grams(trimesh.load(OFFICIAL / "arm_base.stl"))
    print(f"printed stand ~{total:.0f} g  (+ official arm_base ~{ab:.0f} g = ~{total + ab:.0f} g; PLA, 20 % infill, 2 walls)")
    top_edge = picture_top_edge(cfg, d["lens"], 0)
    print(f"post axis x {POST_XY[0]:.0f}, y {POST_XY[1]:.0f}; front face y {POST_XY[1] - POST_S / 2:.1f} "
          f"(trained picture ends at y {top_edge:.0f} on the table)")
    h = d["hinge"]
    print(f"boom {d['run']:.0f} mm diagonally from the post axis to the turn at y {TURN_Y:.0f}, then {d['leg_len']:.0f} mm "
          f"straight forward; boom {d['boom_bottom']:.0f}-{d['top']:.0f} mm high")
    print(f"webcam hinge axis (along x) at y {h[1]:.1f}, z {h[2]:.1f}; inner cylinder {d['cyl_len']:.1f} long, "
          f"D {CYL_D}, bore {BORE_D}")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
