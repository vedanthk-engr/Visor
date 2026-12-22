"""SO-101 with the official one-piece wrist-camera mount (innomaker U20CAM-720P) and the v4 scene.

Source part: TheRobotStudio/SO-ARM100, Optional/Wrist_Cam_Mount_32x32_UVC_Module/stl/Wrist_Cam_Mount_32x32_UVC_Module_SO101.stl
It replaces ``wrist_roll_follower`` and is modelled in the same CAD frame, so it takes over that part's pose. The camera
pose is measured from the mesh: the 34 x 34 mm camera plate is centred 63.8 mm along its own "up" direction, 2.5 mm off
the jaw plane, and tilted 25 deg towards the fingertips; the lens sits 12 mm in front of the plate.

    python scripts/build_v4_assets.py     -> assets/so101/so101_visor_v4.xml, assets/visor_scene_so101_v4.xml
"""
from __future__ import annotations

import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "assets" / "so101"
MOUNT = "wrist_cam_mount_32x32_so101"
TILT = np.radians(25.0)
# mount CAD frame (mm): fingers along +z, camera arm towards +y
N = np.array([0, -np.sin(TILT), np.cos(TILT)])           # viewing direction
UP = np.array([0, np.cos(TILT), np.sin(TILT)])           # image up: away from the jaw
PLATE = 2.5 * np.array([1.0, 0, 0]) + 63.75 * UP - 35.3 * N     # centre of the 4 mm camera plate
LENS = PLATE + (2.0 + 12.0) * N                          # entrance pupil of the M12 lens
TO_GRIP = np.diag([1.0, -1.0, -1.0])                     # CAD frame -> gripper body (quat 0 1 0 0)
OFF = np.array([8.32667e-17, -0.000218214, 0.000949706])


def grip(p_mm):
    return TO_GRIP @ (np.asarray(p_mm) / 1000) + OFF


def fmt(v):
    return " ".join(f"{x:.6f}" for x in np.asarray(v).ravel())


def main() -> None:
    import trimesh
    src = ROOT / "third_party" / "wrist_mount" / "mount.stl"
    if src.exists():
        m = trimesh.load(src)
        m.apply_scale(0.001)
        m.export(A / "meshes_full" / f"{MOUNT}.stl")
        m.simplify_quadric_decimation(face_count=3000).export(A / "assets" / f"{MOUNT}.stl")
    t = ET.parse(A / "so101_visor.xml")
    root = t.getroot()
    root.set("model", "so101_visor_v4")
    bodies = {b.get("name"): b for b in root.iter("body")}
    g = bodies["gripper"]
    for geom in g.findall("geom"):
        if geom.get("mesh") == "wrist_roll_follower_so101_v1":
            geom.set("mesh", MOUNT)
            geom.set("material", f"{MOUNT}_material")
    mount, cam = bodies["wrist_camera_mount"], bodies["wrist_camera"]
    # same body names as before (telemetry, twin and collision bookkeeping use them); the geometry is the new part
    mount.set("pos", fmt(grip(PLATE)))
    z = -(TO_GRIP @ N)                                   # MuJoCo cameras look along -z
    y = TO_GRIP @ UP
    R = np.column_stack([np.cross(y, z), y, z])
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(R).as_quat()                # xyzw
    mount.set("quat", fmt([q[3], q[0], q[1], q[2]]))
    for e in list(mount):
        if e.tag in ("geom", "inertial"):
            mount.remove(e)
    mount.insert(0, ET.Element("inertial", pos="0 -0.02 0", mass="0.022", diaginertia="1e-5 1e-5 1e-5"))
    mount.insert(1, ET.Element("geom", {"class": "collision_box", "name": "cam_plate", "type": "box", "size": "0.017 0.017 0.004"}))
    for e in list(cam):
        cam.remove(e)
    cam.set("pos", fmt([0, 0, -0.014]))                  # mount frame: -z = viewing direction
    cam.set("quat", "1 0 0 0")
    ET.SubElement(cam, "inertial", pos="0 0 0.01", mass="0.060", diaginertia="1.2e-5 1.2e-5 1.2e-5")
    vis = dict(contype="0", conaffinity="0", group="2", density="0")
    ET.SubElement(cam, "geom", name="cam_pcb", type="box", size="0.016 0.016 0.0008", pos="0 0 0.0112", rgba="0.05 0.25 0.12 1", **vis)
    ET.SubElement(cam, "geom", name="cam_lens", type="cylinder", size="0.007 0.0055", pos="0 0 0.0058", rgba="0.07 0.07 0.07 1", **vis)
    ET.SubElement(cam, "geom", {"class": "collision_box", "name": "cam_body_col", "type": "box", "size": "0.016 0.016 0.006", "pos": "0 0 0.006"})
    ET.SubElement(cam, "camera", name="wrist_cam", pos="0 0 0", quat="1 0 0 0", fovy="85.7")
    asset = root.find("asset")
    for e in list(asset):
        if (e.get("file") or "").startswith("wrist_roll_follower"):
            e.set("file", f"{MOUNT}.stl")
        elif (e.get("file") or "").startswith(("wrist_camera_mount", "wrist_camera_so101")):
            asset.remove(e)
        elif e.get("name") == "wrist_roll_follower_so101_v1_material":
            e.set("name", f"{MOUNT}_material")
        elif (e.get("name") or "").startswith("wrist_camera"):
            asset.remove(e)
    ET.indent(t, space="  ")
    t.write(A / "so101_visor_v4.xml")
    s = (ROOT / "assets" / "visor_scene_so101.xml").read_text(encoding="utf-8")
    s = s.replace("so101/so101_visor.xml", "so101/so101_visor_v4.xml")
    s = s.replace("V.I.S.O.R. v2 sorting scene", "V.I.S.O.R. v4 sorting scene").replace(
        "Overhead camera 65 cm above the table centre, looking straight down (the real rig).",
        "Overhead webcam (Logitech C270 class): position, height and field of view come from config.yaml (cameras:).")
    s = s.replace('<camera name="overhead" pos="0 0.0 0.65" xyaxes="1 0 0 0 1 0" fovy="52"/>',
                  '<camera name="overhead" pos="0 0.06 0.78" xyaxes="1 0 0 0 1 0" fovy="28.63"/>')
    (ROOT / "assets" / "visor_scene_so101_v4.xml").write_text(s, encoding="utf-8")
    print("lens in the gripper frame (mm):", (grip(LENS) * 1000).round(1))


if __name__ == "__main__":
    main()
