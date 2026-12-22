"""Which pixels of the wrist picture are the gripper itself, for every jaw opening.

The camera is fixed to the gripper, so these masks never change: they are rendered once from the model
(``python -m visor.perception.wrist_masks``) and stored in ``assets/so101/wrist_masks.npz``.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

FILE = Path(__file__).resolve().parents[2] / "assets" / "so101" / "wrist_masks.npz"


def build(n: int = 25) -> None:
    import mujoco

    from visor.robot_spec import SPEC
    from visor.sim.scene import Scene
    sc = Scene()
    m, d, s = sc.m, sc.d, sc.specs["wrist"]
    lens = sc.lens["wrist"]
    ren = mujoco.Renderer(m, s.h, s.w)
    ren.enable_segmentation_rendering()
    jaws = np.linspace(-0.2, 1.0, n)
    out = []
    for a in jaws:
        mujoco.mj_resetData(m, d)
        d.qpos[:6] = SPEC.park_q
        d.qpos[5] = a
        mujoco.mj_forward(m, d)
        ren.update_scene(d, camera=s.mj_name)
        seg = ren.render()[..., 0]
        g = np.zeros(seg.shape, np.uint8)
        ok = seg >= 0
        g[ok] = sc.arm_geom[seg[ok]] & (seg[ok] < m.ngeom)
        out.append(cv2.remap(g, lens.map[0], lens.map[1], cv2.INTER_NEAREST))
    np.savez_compressed(FILE, jaws=jaws, masks=np.packbits(np.array(out), axis=-1), shape=np.array([s.h, s.w]))
    print("saved", FILE, np.array(out).mean((1, 2)).round(3))


class GripperMask:
    """``mask(jaw)`` -> (H, W) uint8, dilated by ``grow`` px for the tolerance of the mount. ``shift`` (px): where the
    fingers appear compared with the nominal camera mount (calibrated mounts)."""

    def __init__(self, grow: int = 2, shift=(0.0, 0.0)):
        z = np.load(FILE)
        h, w = z["shape"]
        M = np.unpackbits(z["masks"], axis=-1)[..., :w]
        k = np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)
        self.jaws, self.m = z["jaws"], [cv2.dilate(x, k) for x in M]
        if abs(shift[0]) > 0.5 or abs(shift[1]) > 0.5:
            A = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
            self.m = [cv2.warpAffine(x, A, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE) for x in self.m]

    def mask(self, jaw: float) -> np.ndarray:
        return self.m[int(np.argmin(np.abs(self.jaws - jaw)))]


if __name__ == "__main__":
    build()
