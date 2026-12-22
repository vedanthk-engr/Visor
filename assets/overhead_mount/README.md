# Overhead camera stand (VISOR v4)

Holds the webcam where VISOR v4 was trained to expect it: **780 mm above the table, straight down, over table point
(0, +60 mm)**, with the top of the picture towards the arm (`config.yaml → cameras.overhead`).
It is built on TheRobotStudio's official SO-ARM100 overhead mount (`official/`, Apache-2.0). It keeps the official
`arm_base` (the plate the SO-101 stands on) and its puzzle joint, and the webcam hinge is the official size.
Table frame: the origin is the table centre and +y points to the arm. The shoulder-pan axis is at (0, +220).

To regenerate the files after changing the camera settings or the layout, run `python scripts/make_overhead_mount.py`
(needs `pip install trimesh manifold3d`).

## Why not the official camera holder
1. **Viewpoint.** The official `cam_mount_bottom` + `cam_mount_top` hold the camera about 47 cm up, beside the arm and
   tilted. VISOR was trained on a straight-down view from 78 cm, centred 16 cm in front of the pan axis. A different
   viewpoint changes the perspective and the scale of the picture, and puts the post in it.
2. **Hinge.** The official tip is a fork (two knuckles) for webcams that have a single tongue. This webcam has the fork
   itself, and a fork can't join a fork, so the stand carries the inner cylinder. It is sized from the official fork:
   16 mm gap, knuckles 7.7 mm across, 5.55 mm hole.

## Why the post is at a back corner
VISOR's park pose folds the SO-101 up and back, up to 14 cm behind the pan axis and 21–53 cm high. A post straight
behind the arm would be hit. In simulation (`python scripts/demo_overhead_mount.py`) the arm never came closer than
50 mm to any part of this stand. The boom crosses diagonally from the top of the post to the table's centre line, and
the camera head turns it straight forward to the point above the work area, 82 cm up, far above anything the arm
reaches.

## Light build
The stand carries a webcam of about 100 g, so it is made of thin open square tubes joined like pipes: the post is a
25 × 25 mm tube and the boom a 20 × 20 mm tube, with 1.7 mm walls. Each piece's spigot slides into the next piece's
tube end and is held by 2 M2.5 bolts. A 2-wall slicer setting prints these walls solid (2 lines on each face), so the
usual settings are enough.

## Parts (all fit a 180 × 180 × 180 mm printer; the largest is 172.5 mm)
Settings: **PLA, black, 20 % infill**, 0.2 mm layers, 2 walls (0.4 mm nozzle), the same as the SO-101's own parts.

| File | Qty | Print | Est. each | Est. total |
|---|---|---|---|---|
| `yoke_left.stl` | 1 | as exported (flat bottom on the bed), no supports | 44 g | 44 g |
| `yoke_right.stl` | 1 | as exported (flat plate), no supports | 20 g | 20 g |
| `post_segment.stl` | **5** | standing up as exported (socket on the bed, 160 mm tall), no supports, 5 mm brim | 31 g | 155 g |
| `elbow.stl` | 1 | as exported (top on the bed), no supports | 27 g | 27 g |
| `boom_segment.stl` | 1 | standing up as exported, no supports, **brim needed** (small footprint, 140 mm tall) | 20 g | 20 g |
| `camera_head.stl` | 1 | as exported (top on the bed), no supports | 22 g | 22 g |
| **Printed stand** | | | | **≈ 287 g** |
| `official/arm_base.stl` | 1 | official part, unchanged | 38 g | (+ 38 g) |

The estimates count 2 walls and about 1 mm top and bottom skins as solid, plus 20 % of the rest, so they run a little
high for the 1.7 mm tube walls. Your slicer's figure can differ by about 10 %. The tubes lying in the elbow and the
camera head bridge 16.6 mm inside, which PLA prints without supports.

Print in **black** (or grey or white). Avoid red, green, blue and orange: `arm_base` and the yoke are partly in VISOR's
picture, and VISOR finds cubes by colour. `assembly_preview.stl` shows the whole stand on the table with the arm's base.
It is for checking only; don't print it.

## Hardware (all M2.5)
| Where | Screws | Holes |
|---|---|---|
| Post joints: yoke stub → post 1 → 2 → 3 → 4 → 5 → elbow (6 joints × 2) | 12 × **M2.5 × 30** | 2.8 mm, through the 25 mm tube |
| Boom joints: elbow → boom → camera head (2 joints × 2) | 4 × **M2.5 × 25** | 2.8 mm, through the 20 mm tube |
| Yoke lap joint (left and right halves, behind the arm) | 2 × **M2.5 × 12** | 2.8 mm, nut pocket underneath |
| Webcam hinge | the webcam's own **brass M2.5** coupling + M2.5 screw | 5.6 mm bore through the inner cylinder |

- 18 M2.5 nuts, and 32 M2.5 washers (one under the head and one under the nut at each tube joint) so the bolts don't
  crush the thin walls. Tighten them only until snug.
- `arm_base`'s four 5 mm holes (official part) aren't needed: the arm sits in the plate's pocket and is clamped.
- Glue (epoxy or CA) for the puzzle joints between the yoke and `arm_base`.
- Two spring clamps or G-clamps (jaw opening at least table thickness + 8 mm) to hold the yoke's back bar to the
  table. They are what makes the light stand stiff, so don't skip them.

## Assemble
1. Slide `yoke_left` and `yoke_right` into the two back corners of `arm_base` (official puzzle tabs) so that the halves
   overlap behind it. Bolt the lap joint (2 × M2.5 × 12, nuts in the pockets underneath) and glue the puzzle joints.
2. Stand the arm on `arm_base` and clamp the arm as usual. Put the back bar on the table with the table's back edge at
   or just behind the bar's back edge (about 9 cm of table behind the arm's pan axis), and clamp the bar to it in two
   places: on `yoke_left` next to the post (the 25 mm pad outside the post, or the 42 mm between the post's inner
   gusset and the lap joint) and on `yoke_right` (90 mm of flat bar). The clamp next to the post matters most.
3. Stack the 5 post segments on the yoke's stub, then the elbow, the boom and the camera head. Each spigot goes fully
   into the next tube until the shoulders touch. Bolt every joint with 2 × M2.5 (with washers). The boom crosses
   diagonally, and the camera head turns straight forward to the camera.
4. Webcam: take off its clip's lower leaf. Put the head's cylinder between the two knuckles on the camera's plate, push
   the brass coupling through (hex end in the hex knuckle) and screw in the M2.5 screw. Let the camera hang **straight
   down** with its body on the arm side of its plate, so the top of the picture is towards the arm. Turn it on its
   swivel so the picture's long side runs left-right along the table, then tighten.
5. Run `HARDWARE_TODO.md` from step 0. The camera calibration measures the real camera position. The lens position
   here is estimated from the webcam's shape to about ±2 cm.

## Before use: this webcam is wider than the trained one
VISOR v4 was trained on a 55° (diagonal) C270-class view. The AJUK 1080p webcam lists a 3.6 mm, "120°" wide-angle lens,
and it has autofocus. From 780 mm it sees the trained 71 × 40 cm area and much more around it. VISOR's camera code
doesn't yet crop the picture to that area or lock the focus. Do that (or retrain the overhead models) before running
VISOR with this camera.

## The arm stands 7.4 mm higher
On `arm_base` the SO-101 stands 7.4 mm above the table: its 2.4 mm bottom step rests on the floor of the plate's
5 mm pocket. VISOR v4's twin has the arm on the table, and VISOR's base calibration measures only x, y and yaw. In
simulation (`python scripts/demo_overhead_mount.py`, which seats the arm on the plate) VISOR still sorted 4 of 4
scenes with the arm 7.4 mm higher. Still, watch the first real grasps, and if they close high on the cubes, account for
the height in the real arm's setup.
