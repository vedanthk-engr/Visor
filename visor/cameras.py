"""The two physical cameras of v4: what they see and how their pictures look.

* overhead: fixed-focus USB webcam (Logitech C270 class: 55 deg diagonal, 1280x720, colour only) on its own stand,
  straight down, 78 cm above the table. At that height the picture covers 71 x 40 cm, so it is centred on the work area
  (6 cm towards the arm from the table centre), not on the 60 x 60 cm table.
* wrist: innomaker U20CAM-720P (102 deg horizontal, 4:3) on the official one-piece SO-101 mount.

All numbers come from ``config.yaml`` (``cameras:``). ``CameraRig`` lists the cameras a mode uses: nothing is rendered,
opened or streamed for a camera that the mode does not need.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

MODES = ("overhead_wrist", "overhead_only")
MODE_LABEL = {"overhead_wrist": "Overhead + Wrist", "overhead_only": "Overhead only"}
ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = dict(
    overhead=dict(name="Logitech C270 class webcam", diag_fov_deg=55.0, aspect=[16, 9], height=0.78, center=[0.0, 0.06],
                  capture=[1280, 720], process=[960, 540], k1=-0.04, fps=30),
    wrist=dict(name="innomaker U20CAM-720P", hfov_deg=102.0, capture=[640, 480], process=[320, 240], k1=-0.06, fps=30))


def mode_of(cfg: dict) -> str:
    """Camera mode of a configuration; configurations older than v4 have one camera."""
    m = cfg.get("camera_mode", "overhead_only")
    if m not in MODES:
        raise ValueError(f"camera_mode {m!r}: expected one of {MODES}")
    return m


@dataclass(frozen=True)
class CameraSpec:
    """Pinhole + radial distortion (``k1``) at the size perception works on."""
    key: str
    mj_name: str
    w: int
    h: int
    f: float                         # px
    k1: float
    capture: tuple = (0, 0)
    fps: int = 30
    name: str = ""
    pos: tuple | None = None         # fixed cameras: position above the table (m)
    margin: float = 1.06             # rendered field of view / final one, so the distorted picture has no empty corners

    @property
    def fovy_render(self) -> float:
        return math.degrees(2 * math.atan(self.margin * self.h / 2 / self.f))

    def params(self, pos, R) -> dict:
        """Calibrated-camera dictionary (OpenCV pixel centres, MuJoCo axes) as used by every estimator."""
        return dict(fx=self.f, fy=self.f, cx=self.w / 2 - 0.5, cy=self.h / 2 - 0.5, w=self.w, h=self.h, px_offset=0.0,
                    pos=np.asarray(pos, float), R=np.asarray(R, float), dist=np.array([self.k1, 0, 0, 0, 0.0]))


def load_specs(path: Path | None = None) -> dict[str, CameraSpec]:
    p = path or ROOT / "config.yaml"
    c = {k: dict(v) for k, v in DEFAULTS.items()}
    if p.exists():
        for k, v in ((yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("cameras") or {}).items():
            if k in c:
                c[k].update(v)
    o, w = c["overhead"], c["wrist"]
    ow, oh = o["process"]
    diag = math.hypot(*o["aspect"])
    fo = (ow / 2) / (math.tan(math.radians(o["diag_fov_deg"]) / 2) * o["aspect"][0] / diag)
    ww, wh = w["process"]
    # the data sheet's 102 deg includes the lens distortion: find the focal length whose distorted edge is at 51 deg
    t = math.tan(math.radians(w["hfov_deg"]) / 2)
    return dict(overhead=CameraSpec("overhead", "overhead", ow, oh, fo, float(o["k1"]), tuple(o["capture"]), int(o["fps"]), o["name"],
                                    (o["center"][0], o["center"][1], o["height"]), 1.03),
                wrist=CameraSpec("wrist", "wrist_cam", ww, wh, (ww / 2) / (t * (1 + float(w["k1"]) * t * t)), float(w["k1"]),
                                 tuple(w["capture"]), int(w["fps"]), w["name"], None, 1.14))


@dataclass
class CameraRig:
    """Active cameras of a mode."""
    mode: str
    specs: dict = field(default_factory=load_specs)

    @property
    def active(self) -> list[str]:
        return ["overhead", "wrist"] if self.mode == "overhead_wrist" else ["overhead"]

    def has(self, key: str) -> bool:
        return key in self.active

    def describe(self) -> list[dict]:
        return [dict(camera=k, name=s.name, w=s.w, h=s.h, capture=list(s.capture), fps=s.fps, active=self.has(k))
                for k, s in self.specs.items()]


# ---------------------------------------------------------------------- lens
def undistort_points(uv: np.ndarray, cam: dict) -> np.ndarray:
    """Distorted pixels (N,2) -> ideal pinhole pixels (N,2) (``dist`` in OpenCV order; no-op without distortion)."""
    d = cam.get("dist")
    uv = np.asarray(uv, np.float64).reshape(-1, 2)
    if d is None or not np.any(np.abs(d) > 1e-9) or not len(uv):
        return uv
    K = np.array([[cam["fx"], 0, cam["cx"]], [0, cam["fy"], cam["cy"]], [0, 0, 1.0]])
    return cv2.undistortPoints(uv.reshape(-1, 1, 2), K, np.asarray(d, float), P=K).reshape(-1, 2)


def distort_points(uv: np.ndarray, cam: dict) -> np.ndarray:
    """Ideal pinhole pixels -> pixels of the real (distorted) picture."""
    d = cam.get("dist")
    uv = np.asarray(uv, np.float64)
    if d is None or not np.any(np.abs(d) > 1e-9):
        return uv
    x, y = (uv[..., 0] - cam["cx"]) / cam["fx"], (uv[..., 1] - cam["cy"]) / cam["fy"]
    r2 = np.minimum(x * x + y * y, 3.0)
    s = 1 + d[0] * r2 + d[1] * r2 * r2
    return np.stack([x * s * cam["fx"] + cam["cx"], y * s * cam["fy"] + cam["cy"]], -1)


class Lens:
    """Turns an ideal wide render into the distorted picture of the lens."""

    def __init__(self, spec: CameraSpec, k1: float | None = None):
        self.spec = spec
        k1 = spec.k1 if k1 is None else k1
        cam = dict(fx=spec.f, fy=spec.f, cx=spec.w / 2 - 0.5, cy=spec.h / 2 - 0.5, dist=np.array([k1, 0, 0, 0, 0.0]))
        u, v = np.meshgrid(np.arange(spec.w, dtype=float), np.arange(spec.h, dtype=float))
        ideal = undistort_points(np.stack([u, v], -1), cam)
        fr = spec.f / spec.margin                                   # focal length of the render (same size, wider view)
        mx = (ideal[:, 0] - cam["cx"]) / spec.f * fr + spec.w / 2 - 0.5
        my = (ideal[:, 1] - cam["cy"]) / spec.f * fr + spec.h / 2 - 0.5
        self.map = cv2.convertMaps(mx.reshape(spec.h, spec.w).astype(np.float32), my.reshape(spec.h, spec.w).astype(np.float32),
                                   cv2.CV_16SC2)

    def __call__(self, img: np.ndarray) -> np.ndarray:
        return cv2.remap(img, self.map[0], self.map[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


# ---------------------------------------------------------------------- sensor
@dataclass
class Look:
    """Appearance of one camera during one episode (webcams differ and drift)."""
    gain: tuple = (1.0, 1.0, 1.0)     # colour cast
    exposure: float = 1.0
    drift: float = 0.0                # slow auto-exposure drift (relative amplitude)
    vignette: float = 0.10            # brightness loss in the corners
    blur: float = 0.5                 # px (sigma)
    noise: float = 3.0                # grey levels (sigma)
    jpeg: int = 85                    # 0 = no compression
    phase: float = 0.0

    @staticmethod
    def random(rng: np.random.Generator, level: float = 1.0, wrist: bool = False) -> "Look":
        L = level
        return Look(gain=tuple((1 + rng.uniform(-0.10, 0.10, 3) * L).round(4)), exposure=float(1 + rng.uniform(-0.2, 0.2) * L),
                    drift=float(rng.uniform(0, 0.08) * L), vignette=float(rng.uniform(0.0, 0.25) * L),
                    blur=float(rng.uniform(0.2, 1.1 if wrist else 0.9)), noise=float(rng.uniform(1.5, 3.0 + 3.0 * L)),
                    jpeg=int(rng.integers(60, 95)), phase=float(rng.uniform(0, 6.28)))


class Sensor:
    """Vignetting, exposure, colour cast, blur, noise and JPEG artefacts; about 4 ms for a 960x540 picture."""
    _bank: dict = {}
    PAD = 64

    def __init__(self, w: int, h: int, look: Look | None = None, seed: int = 0):
        self.w, self.h = w, h
        self.rng = np.random.default_rng(seed)
        u, v = np.meshgrid((np.arange(w) + 0.5) / w * 2 - 1, (np.arange(h) + 0.5) / h * 2 - 1)
        self.r2 = ((u * u + v * v) / 2).astype(np.float32)
        self.set_look(look or Look())

    def set_look(self, look: Look) -> None:
        self.look = look
        g = np.asarray(look.gain, np.float32) * look.exposure
        self.mult = (1 - look.vignette * self.r2)[..., None] * g[None, None]
        self.mult = self.mult.astype(np.float32)

    def __call__(self, rgb: np.ndarray, t: float = 0.0) -> np.ndarray:
        k = self.look
        e = 1.0 + k.drift * math.sin(0.35 * t + k.phase)
        img = cv2.multiply(rgb, self.mult, scale=e, dtype=cv2.CV_8U)
        if k.blur > 0.25:
            img = cv2.GaussianBlur(img, (5, 5), k.blur)
        if k.noise > 0:
            key = (self.h, self.w)
            if key not in Sensor._bank:
                r = np.random.default_rng(20261220)
                n = r.normal(0, 1.0, (self.h + self.PAD, self.w + self.PAD, 3))
                Sensor._bank[key] = (n * 32).astype(np.int16)
            a, b = self.rng.integers(0, self.PAD, 2)
            n = Sensor._bank[key][a:a + self.h, b:b + self.w]
            img = cv2.scaleAdd(n.astype(np.float32), k.noise / 32.0, img.astype(np.float32))
            img = np.clip(img + 0.5, 0, 255).astype(np.uint8)
        if k.jpeg:
            import simplejpeg
            j = simplejpeg.encode_jpeg(np.ascontiguousarray(img), quality=int(k.jpeg), colorspace="RGB", colorsubsampling="420", fastdct=True)
            img = simplejpeg.decode_jpeg(j, colorspace="RGB", fastdct=True, fastupsample=False)
        return img
