"""Build the VISOR SO-101 digital twin from TheRobotStudio's official model (reproducible).

Source: github.com/TheRobotStudio/SO-ARM100  Simulation/SO101/so101_new_calib_camera.xml (+ meshes, URDF, licence)
(``new_calib`` = each joint's zero is the middle of its range, the same convention as LeRobot's degree mode).

Changes applied (documented in DECISIONS.md):
  * wrapped in a ``Base`` body whose origin is the SHOULDER-PAN AXIS on the table and whose -y axis is the arm's
    forward direction (the VISOR base-frame convention shared with v1);
  * arm geoms use contype=2 / conaffinity=1 so links never collide with each other (only with the world);
  * the fixed-jaw and moving-jaw mesh collisions are replaced by box pads + a housing box: their convex hulls
    filled the space between the fingers, so a cube could never enter the gripper;
  * ``grasp_site`` between the fingers (site x = jaw-closing axis, site y = up when top-down: the v1 IK convention);
  * ``calib_marker``: Ø20 mm magenta sphere on a 3D-printable clip on the wrist link (docs/print/wrist_marker.stl);
  * ``wrist_cam`` camera in the official wrist-camera body; a softer gripper actuator force limit.

python scripts/build_so101_assets.py
"""
from __future__ import annotations

import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "third_party" / "so_arm100_trs" / "Simulation" / "SO101"
DST = ROOT / "assets" / "so101"

# geometry measured from the meshes (gripper-body frame; fingers point along -z, jaw closes along -x)
PAN_OFFSET = 0.0388          # shoulder-pan axis is 38.8 mm in front of the official base origin
GRASP_SITE = (0.0096, 0.0, -0.090)   # cube centre 5 mm clear of the fixed finger face (closing pushes it over), 14 mm above the tips
MARKER_LOCAL = (0.0, 0.030, 0.0)  # wrist-link frame: +y points up when the gripper is top-down (visible in all wiggle poses)
MARKER_RADIUS = 0.010


def _box(parent, name, pos, size, cls="pad"):
    ET.SubElement(parent, "geom", name=name, type="box", pos=" ".join(f"{v:.5f}" for v in pos),
                  size=" ".join(f"{v:.5f}" for v in size), **{"class": cls})


def build() -> Path:
    DST.mkdir(parents=True, exist_ok=True)
    (DST / "assets").mkdir(exist_ok=True)
    tree = ET.parse(SRC / "so101_new_calib_camera.xml")
    root = tree.getroot()
    root.set("model", "so101_visor")
    # every referenced mesh, decimated to ~12 % of its faces (>= 1500): the 164 k-vertex CAD meshes cost ~280 MB of
    # memory per process and slow rendering; at 1.3 mm/pixel the overhead camera cannot tell the difference.
    # Full-resolution meshes stay in assets/so101/meshes_full/ (used by Mission Control's 3-D twin).
    import trimesh

    (DST / "meshes_full").mkdir(exist_ok=True)
    for mesh in root.iter("mesh"):
        f = mesh.get("file")
        shutil.copy(SRC / "assets" / f, DST / "meshes_full" / f)
        tm = trimesh.load(SRC / "assets" / f)
        target = max(1500, int(len(tm.faces) * 0.12))
        if len(tm.faces) > target:
            tm = tm.simplify_quadric_decimation(face_count=target)
        tm.export(DST / "assets" / f)
    for f in ("so101_new_calib.urdf",):
        shutil.copy(SRC / f, DST / f)
    shutil.copy(SRC.parents[1] / "LICENSE", DST / "LICENSE")

    # ---- defaults: arm contact filtering + finger pads
    top_default = root.find("default")
    arm_cls = top_default.find("default")  # class so101_new_calib
    coll = [d for d in arm_cls.findall("default") if d.get("class") == "collision"][0]
    coll.find("geom").set("contype", "2")
    coll.find("geom").set("conaffinity", "1")
    pad = ET.SubElement(arm_cls, "default", {"class": "pad"})
    ET.SubElement(pad, "geom", type="box", group="3", contype="2", conaffinity="1", condim="4",
                  friction="1.5 0.01 0.001", solimp="0.95 0.99 0.001", solref="0.004 1", rgba="0.2 0.8 0.2 0.4")

    wb = root.find("worldbody")
    base = wb.find("body")
    assert base.get("name") == "base"
    # ---- wrap in Base (origin = pan axis, forward = -y): so101 +x -> Base -y (yaw -90 deg)
    wb.remove(base)
    Base = ET.SubElement(wb, "body", name="Base", pos="0 0.22 0")
    base.set("pos", f"0 {PAN_OFFSET} 0")
    base.set("quat", "0.70710678 0 0 -0.70710678")
    Base.append(base)

    bodies = {b.get("name"): b for b in root.iter("body")}
    grip, jaw, wrist, wcam = bodies["gripper"], bodies["moving_jaw_so101_v1"], bodies["wrist"], bodies["wrist_camera"]

    def drop_collision_mesh(body, mesh_name):
        for g in list(body.findall("geom")):
            if g.get("class") == "collision" and g.get("mesh") == mesh_name:
                body.remove(g)

    # ---- fixed jaw (part of the gripper body): pads + housing
    drop_collision_mesh(grip, "wrist_roll_follower_so101_v1")
    _box(grip, "fixed_pad_tip", (-0.0121, 0.0, -0.0960), (0.0042, 0.0060, 0.0090))
    _box(grip, "fixed_pad_mid", (-0.0165, 0.0, -0.0710), (0.0060, 0.0080, 0.0160))
    _box(grip, "fixed_housing", (-0.0025, 0.0, -0.0220), (0.0325, 0.0240, 0.0200), cls="collision_box")
    ET.SubElement(grip, "site", name="grasp_site", pos=" ".join(map(str, GRASP_SITE)), quat="0.70710678 0.70710678 0 0",
                  size="0.003", rgba="1 1 0 0")
    # ---- moving jaw: pads (jaw frame: x = gripper x, y = gripper z, z = -gripper y; origin (0.0202, 0.0188, -0.0234))
    drop_collision_mesh(jaw, "moving_jaw_so101_v1")
    _box(jaw, "moving_pad_tip", (-0.0074, -0.0726, 0.0188), (0.0049, 0.0090, 0.0060))
    _box(jaw, "moving_pad_mid", (-0.0030, -0.0501, 0.0188), (0.0068, 0.0135, 0.0080))
    _box(jaw, "moving_upper", (-0.0010, -0.0125, 0.0190), (0.0110, 0.0225, 0.0230), cls="collision_box")
    cb = ET.SubElement(arm_cls, "default", {"class": "collision_box"})
    ET.SubElement(cb, "geom", type="box", group="3", contype="2", conaffinity="1", rgba="0.8 0.2 0.2 0.3")
    # ---- calibration marker on the wrist link (does not rotate with wrist roll)
    ET.SubElement(wrist, "geom", name="calib_marker", type="sphere", size=str(MARKER_RADIUS),
                  pos=" ".join(map(str, MARKER_LOCAL)), rgba="1 0 1 1", contype="0", conaffinity="0", density="0",
                  group="1")
    ET.SubElement(wrist, "geom", name="calib_marker_stalk", type="cylinder", size="0.003 0.012",
                  pos=f"{MARKER_LOCAL[0]} {MARKER_LOCAL[1] * 0.6:.4f} {MARKER_LOCAL[2] * 0.6:.4f}",
                  rgba="0.15 0.15 0.15 1", contype="0", conaffinity="0", density="0", group="1",
                  zaxis=f"0 {MARKER_LOCAL[1]} {MARKER_LOCAL[2]}")
    # ---- wrist camera (official wrist-camera module body); MuJoCo cameras look along their -z axis
    ET.SubElement(wcam, "camera", name="wrist_cam", pos="0 0 0", quat="0 1 0 0", fovy="75")
    # ---- actuators: softer gripper (LeRobot writes 50 % torque limit to the gripper servo)
    for act in root.find("actuator"):
        if act.get("name") == "gripper":
            act.set("forcerange", "-1.6 1.6")
    ET.indent(tree, space="  ")
    out = DST / "so101_visor.xml"
    tree.write(out)
    return out


if __name__ == "__main__":
    p = build()
    print("wrote", p)
    sys.exit(0)
