"""Export the compiled MuJoCo scene for the browser twin: ``scene.glb`` and ``scene.json``.

Everything comes from ``MjModel`` after compilation (the arrays the physics and the MuJoCo viewer use), so the twin
shows exactly the simulated geometry. One node per body (named, identity pose: poses are streamed), one child node per
geom with its local pose, colour and MuJoCo metadata (group, type, contact flags) in ``extras``.
``scene.json`` holds the kinematic chain (for ghost arms), cameras, sites, limits, lights and table materials.

    python -m visor.app.export_scene        # -> visor/app/frontend/public/twin/
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import mujoco
import numpy as np

OUT = Path(__file__).resolve().parent / "frontend" / "public" / "twin"
G = mujoco.mjtGeom


def _merge(parts):
    P, N, F, o = [], [], [], 0
    for p, n, f in parts:
        P.append(p); N.append(n); F.append(np.asarray(f) + o)
        o += len(p)
    return np.concatenate(P), np.concatenate(N), np.concatenate(F)


def box(s):
    parts = []
    for ax in range(3):
        for sg in (-1, 1):
            n = np.zeros(3); n[ax] = sg
            u, v = np.roll([1, 0, 0], ax + 1), np.roll([1, 0, 0], ax + 2)
            c = [n * s + (a * u + b * v) * s for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            f = [[0, 1, 2], [0, 2, 3]] if sg > 0 else [[0, 2, 1], [0, 3, 2]]
            parts.append((np.array(c), np.tile(n, (4, 1)), np.array(f)))
    return _merge(parts)


def lathe(profile, normals, k=32):
    """Surface of revolution around z from (r, z) points with per-point normals."""
    a = np.linspace(0, 2 * np.pi, k + 1)
    P = np.array([[r * np.cos(t), r * np.sin(t), z] for t in a for r, z in profile])
    N = np.array([[nr * np.cos(t), nr * np.sin(t), nz] for t in a for nr, nz in normals])
    m, F = len(profile), []
    for i in range(k):
        for j in range(m - 1):
            q = i * m + j
            F += [[q, q + m, q + m + 1], [q, q + m + 1, q + 1]]
    return P, N, np.array(F)


def cylinder(r, h, k=32):
    return _merge([lathe([(r, -h), (r, h)], [(1, 0), (1, 0)], k), lathe([(r, h), (0, h)], [(0, 1), (0, 1)], k),
                   lathe([(0, -h), (r, -h)], [(0, -1), (0, -1)], k)])


def capsule(r, h, k=32):
    th = np.linspace(-np.pi / 2, np.pi / 2, 24)
    prof = [(r * np.cos(t), r * np.sin(t) + (h if t > 0 else -h)) for t in th]
    return lathe(prof, [(np.cos(t), np.sin(t)) for t in th], k)


def mesh_of(m, i):
    """Vertices / normals / faces of a compiled mesh with one vertex per (position, normal) pair."""
    va, vn = m.mesh_vertadr[i], m.mesh_vertnum[i]
    fa, fn = m.mesh_faceadr[i], m.mesh_facenum[i]
    na = m.mesh_normaladr[i]
    V, F = m.mesh_vert[va:va + vn], m.mesh_face[fa:fa + fn]
    NF, N = m.mesh_facenormal[fa:fa + fn], m.mesh_normal[na:na + m.mesh_normalnum[i]]
    pairs = np.stack([F.ravel(), NF.ravel()], 1)
    u, inv = np.unique(pairs, axis=0, return_inverse=True)
    return V[u[:, 0]].astype(float), N[u[:, 1]].astype(float), inv.reshape(-1, 3)


class GLB:
    def __init__(self):
        self.bin, self.views, self.acc, self.meshes, self.mats, self.nodes = bytearray(), [], [], [], [], []
        self.cache, self.mcache = {}, {}

    def _acc(self, a, ctype, kind, target):
        while len(self.bin) % 4:
            self.bin += b"\0"
        b = a.tobytes()
        self.views.append(dict(buffer=0, byteOffset=len(self.bin), byteLength=len(b), target=target))
        self.bin += b
        d = dict(bufferView=len(self.views) - 1, componentType=ctype, count=a.size if kind == "SCALAR" else len(a), type=kind)
        if target == 34962:
            d.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        self.acc.append(d)
        return len(self.acc) - 1

    def prim(self, key, P, N, F):
        if key not in self.cache:
            self.cache[key] = (self._acc(P.astype("<f4"), 5126, "VEC3", 34962), self._acc(N.astype("<f4"), 5126, "VEC3", 34962),
                               self._acc(F.astype("<u4").ravel(), 5125, "SCALAR", 34963))
        return self.cache[key]

    def material(self, name, rgba):
        k = (name, tuple(np.round(rgba, 4)))
        if k not in self.mcache:
            self.mcache[k] = len(self.mats)
            self.mats.append(dict(name=name, pbrMetallicRoughness=dict(baseColorFactor=[float(x) for x in rgba],
                                                                        metallicFactor=0.0, roughnessFactor=0.6)))
        return self.mcache[k]

    def mesh(self, key, name, geo, mat):
        p, n, f = self.prim(key, *geo)
        self.meshes.append(dict(name=name, primitives=[dict(attributes=dict(POSITION=p, NORMAL=n), indices=f, material=mat)]))
        return len(self.meshes) - 1

    def save(self, path, roots):
        while len(self.bin) % 4:
            self.bin += b"\0"
        doc = dict(asset=dict(version="2.0", generator="visor.app.export_scene"), scene=0, scenes=[dict(nodes=roots)],
                   nodes=self.nodes, meshes=self.meshes, materials=self.mats, accessors=self.acc, bufferViews=self.views,
                   buffers=[dict(byteLength=len(self.bin))])
        j = json.dumps(doc, separators=(",", ":")).encode()
        j += b" " * (-len(j) % 4)
        with open(path, "wb") as f:
            f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(j) + 8 + len(self.bin)))
            f.write(struct.pack("<II", len(j), 0x4E4F534A) + j + struct.pack("<II", len(self.bin), 0x004E4942) + bytes(self.bin))


def geometry(m, g):
    t, s = m.geom_type[g], m.geom_size[g]
    if t == G.mjGEOM_MESH:
        return ("mesh", int(m.geom_dataid[g])), mesh_of(m, m.geom_dataid[g])
    key = (int(t), *np.round(s, 6))
    if t == G.mjGEOM_BOX:
        return key, box(s)
    if t == G.mjGEOM_CYLINDER:
        return key, cylinder(s[0], s[1])
    if t == G.mjGEOM_CAPSULE:
        return key, capsule(s[0], s[1])
    if t == G.mjGEOM_SPHERE:
        return key, capsule(s[0], 0.0)
    if t == G.mjGEOM_PLANE:
        x, y = s[0] or 5, s[1] or 5
        return key, (np.array([[-x, -y, 0], [x, -y, 0], [x, y, 0], [-x, y, 0.0]]), np.tile([0, 0, 1.0], (4, 1)),
                     np.array([[0, 1, 2], [0, 2, 3]]))
    raise ValueError(f"geom type {t}")


def export(m, path: Path) -> int:
    b, roots, tris = GLB(), [], 0
    for bid in range(m.nbody):
        kids = []
        for g in np.flatnonzero(m.geom_bodyid == bid):
            key, geo = geometry(m, g)
            tris += len(geo[2])
            mat = int(m.geom_matid[g])
            rgba = m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[g]
            mname = m.material(mat).name if mat >= 0 else f"rgba_{g}"
            name = m.geom(g).name or f"geom_{g}"
            w, x, y, z = (float(v) for v in m.geom_quat[g])
            b.nodes.append(dict(name=name, mesh=b.mesh(key, name, geo, b.material(mname, rgba)),
                                translation=[float(v) for v in m.geom_pos[g]], rotation=[x, y, z, w],
                                extras=dict(geom=int(g), group=int(m.geom_group[g]), type=int(m.geom_type[g]),
                                            contype=int(m.geom_contype[g]), material=mname)))
            kids.append(len(b.nodes) - 1)
        b.nodes.append(dict(name=f"body:{m.body(bid).name}", children=kids, extras=dict(body=bid)) if kids
                       else dict(name=f"body:{m.body(bid).name}", extras=dict(body=bid)))
        roots.append(len(b.nodes) - 1)
    b.save(path, roots)
    return tris


def manifest(m) -> dict:
    from visor.control.ik import HOME_Q
    from visor.hw.joint_map import JointMap
    from visor.robot_spec import SPEC
    from visor.sim.scene import JAW_OPEN, Scene
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    tables = {}
    for i in range(m.nmat):
        n = m.material(i).name
        if n.startswith("table_"):
            tid = int(m.mat_texid[i][1])
            tables[n] = dict(rgba=m.mat_rgba[i].tolist(), texture=(f"{m.texture(tid).name}.png" if tid >= 0 else None),
                             repeat=m.mat_texrepeat[i].tolist())
    sc = Scene()
    v = m.vis
    return dict(
        source=str(SPEC.scene_xml.name if hasattr(SPEC.scene_xml, "name") else SPEC.scene_xml),
        timestep=0.002, bodies=[m.body(b).name for b in range(m.nbody)],
        parent=m.body_parentid.tolist(), body_pos=m.body_pos.round(7).tolist(), body_quat=m.body_quat.round(7).tolist(),
        body_mass=m.body_mass.round(6).tolist(), body_ipos=m.body_ipos.round(6).tolist(),
        joints=[dict(name=m.joint(j).name, body=int(m.jnt_bodyid[j]), axis=m.jnt_axis[j].tolist(), pos=m.jnt_pos[j].tolist(),
                     range=m.jnt_range[j].tolist()) for j in range(6)],
        actuators=[dict(name=m.actuator(a).name, kp=float(m.actuator_gainprm[a, 0]), kv=float(-m.actuator_biasprm[a, 2]),
                        force=m.actuator_forcerange[a].tolist(), ctrl=m.actuator_ctrlrange[a].tolist()) for a in range(6)],
        safe_limits=JointMap.load().limits_rad.tolist(),
        sites=[dict(name=m.site(s).name, body=int(m.site_bodyid[s]), pos=m.site_pos[s].tolist(),
                    quat=m.site_quat[s].tolist()) for s in range(m.nsite)],
        cameras=[dict(name=m.camera(c).name, body=int(m.cam_bodyid[c]), pos=m.cam_pos[c].tolist(),
                      quat=m.cam_quat[c].tolist(), **optics(sc, m, c)) for c in range(m.ncam)],
        lights=[dict(name=m.light(i).name, pos=m.light_pos[i].tolist(), dir=m.light_dir[i].tolist(),
                     diffuse=m.light_diffuse[i].tolist(), specular=m.light_specular[i].tolist(),
                     shadow=bool(m.light_castshadow[i]), spot=int(m.light_type[i]) == 0,
                     cutoff=float(m.light_cutoff[i]), exponent=float(m.light_exponent[i])) for i in range(m.nlight)],
        headlight=dict(ambient=np.asarray(v.headlight.ambient).tolist(), diffuse=np.asarray(v.headlight.diffuse).tolist()),
        znear=float(m.vis.map.znear * m.stat.extent), floor=m.geom_rgba[0].tolist() if m.geom_matid[0] < 0 else
        m.mat_rgba[m.geom_matid[0]].tolist(),
        tables=tables, home=HOME_Q.tolist(), jaw_open=float(JAW_OPEN), cube_half=0.0125, bin_half_inner=0.04,
        overhead=dict({k: (x.tolist() if hasattr(x, "tolist") else x) for k, x in sc.camera_params().items()}),
        geofence=dict(xmin=-0.30, xmax=0.30, ymin=-0.42, ymax=0.12, zmax=0.55, min_tip_z=0.005, mast=[-0.33, 0.11, 0.06]),
        reach=[0.10, 0.24], stats=dict(nq=m.nq, nv=m.nv, nu=m.nu, nbody=m.nbody, ngeom=m.ngeom, nmesh=m.nmesh))


def optics(sc, m, c: int) -> dict:
    """Vertical field of view, picture size and first distortion coefficient (the model renders wider than the webcam sees)."""
    for s in (getattr(sc, "specs", None) or {}).values():
        if s.mj_name == m.camera(c).name:
            return dict(fovy=float(np.degrees(2 * np.arctan(s.h / 2 / s.f))), w=s.w, h=s.h, k1=s.k1)
    return dict(fovy=float(m.cam_fovy[c]), w=640, h=480, k1=0.0)


def main() -> None:
    import cv2
    from visor.robot_spec import SPEC
    OUT.mkdir(parents=True, exist_ok=True)
    m = mujoco.MjModel.from_xml_path(str(SPEC.scene_xml))
    tris = export(m, OUT / "scene.glb")
    for t in range(m.ntex):
        a, h, w, c = m.tex_adr[t], m.tex_height[t], m.tex_width[t], m.tex_nchannel[t]
        img = m.tex_data[a:a + h * w * c].reshape(h, w, c)
        cv2.imwrite(str(OUT / f"{m.texture(t).name}.png"), cv2.cvtColor(img[::-1, :, :3].copy(), cv2.COLOR_RGB2BGR))
    (OUT / "scene.json").write_text(json.dumps(manifest(m)), encoding="utf-8")
    for f in sorted(OUT.iterdir()):
        print(f"{f.name:28s} {f.stat().st_size / 1e3:9.1f} kB")
    print("triangles", tris)


if __name__ == "__main__":
    main()
