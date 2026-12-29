"""Camera interface: overhead RGB(-D) frames with timestamps, for the mock world and real USB webcams."""
from __future__ import annotations

import abc
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Frame:
    rgb: np.ndarray                    # (H, W, 3) uint8, RGB order
    t: float                           # capture timestamp (s)
    depth: np.ndarray | None = None    # (H, W) metres, if the camera provides depth
    seq: int = 0
    meta: dict = field(default_factory=dict)


class StreamFault:
    """Makes a simulated camera stream fail from time ``at`` on: ``drop`` (unplugged: the last picture gets old) or
    ``freeze`` (the driver repeats the last picture with fresh time stamps). Used by tests, the demo and rehearsals."""

    def __init__(self, kind: str = "", at: float = 0.0):
        self.kind, self.at, self.last = kind, at, None

    def __call__(self, t: float, take) -> Frame | None:
        if self.kind and t >= self.at:
            if self.last is None and self.kind == "freeze":
                self.last = take()
            f = self.last
            return f if f is None or self.kind == "drop" else Frame(rgb=f.rgb, t=t, seq=f.seq + 1)
        self.last = take()
        return self.last


class CameraInterface(abc.ABC):
    source = "abstract"

    @abc.abstractmethod
    def connect(self) -> None: ...

    @abc.abstractmethod
    def read(self) -> Frame: ...

    @abc.abstractmethod
    def intrinsics(self) -> dict:
        """fx, fy, cx, cy, w, h (+ dist coefficients if known)."""

    @abc.abstractmethod
    def disconnect(self) -> None: ...


class MockCamera(CameraInterface):
    """Renders the mock world's overhead camera from its TRUE pose (which may differ from the nominal/calibrated one),
    with sensor noise, blur and a colour-gain shift. ``with_depth`` emulates an optional RGB-D camera."""
    source = "mock"

    def __init__(self, world, w: int = 640, h: int = 480, with_depth: bool = False, camera: str = "overhead"):
        self.world = world
        self.w, self.h = w, h
        self.with_depth = with_depth
        self.camera = camera
        self.seq = 0
        self.fault = StreamFault()
        if getattr(world.scene, "webcam", False):
            s = world.scene.specs["wrist" if camera == "wrist" else "overhead"]
            self.w, self.h = s.w, s.h

    def _shoot(self) -> Frame:
        sc = self.world.scene
        self.seq += 1
        depth = None
        if self.camera != "wrist" and self.with_depth:
            sc.want_depth = True
            rgb, depth = sc.observe_camera()
            sc.want_depth = False
        else:
            rgb = sc._photo("wrist" if self.camera == "wrist" else "overhead")
        return Frame(rgb=rgb, t=self.world.time, depth=depth, seq=self.seq)

    def connect(self) -> None:
        pass

    def disconnect(self) -> None:
        pass

    def intrinsics(self) -> dict:
        sc = self.world.scene
        if sc.webcam:
            s = sc.specs["wrist" if self.camera == "wrist" else "overhead"]
            return dict(fx=s.f, fy=s.f, cx=s.w / 2 - 0.5, cy=s.h / 2 - 0.5, w=s.w, h=s.h, dist=[s.k1, 0, 0, 0, 0])
        p = sc.camera_params(self.camera, self.w, self.h)
        return dict(fx=p["fx"], fy=p["fy"], cx=p["cx"], cy=p["cy"], w=self.w, h=self.h, dist=[0.0] * 5)

    def heartbeat(self) -> float:
        """World time of the newest NEW picture of this (30 pictures/s) stream: now, or when its fault began."""
        t, f = self.world.time, self.fault
        return min(t, f.at) if f.kind and t >= f.at else t

    def read(self) -> Frame:
        sc, g = self.world.scene, self.world.gaps
        if sc.webcam:                                # v4: the webcam model, with the look drawn from the hidden gaps
            return self.fault(self.world.time, self._shoot)
        rgb = sc.render(self.camera, self.w, self.h).astype(np.float32)
        rgb *= np.asarray(g.color_gain, np.float32)[None, None]
        if g.blur_px > 0.05:
            k = 2 * int(np.ceil(2 * g.blur_px)) + 1
            rgb = cv2.GaussianBlur(rgb, (k, k), g.blur_px)
        if g.rgb_noise > 0:
            rgb += self.world.rng.normal(0, g.rgb_noise, rgb.shape).astype(np.float32)
        depth = None
        if self.with_depth:
            depth = sc.render(self.camera, self.w, self.h, depth=True)
            depth = depth + self.world.rng.normal(0, 0.0015, depth.shape).astype(np.float32)
        self.seq += 1
        return Frame(rgb=np.clip(rgb, 0, 255).astype(np.uint8), t=self.world.time, depth=depth, seq=self.seq)


_OPEN = threading.Lock()                    # DirectShow: one device is opened or set up at a time


class USBCamera(CameraInterface):
    """OpenCV webcam with locked exposure / gain / white balance (after a short auto warm-up) and a grab thread that
    always holds the newest frame (no stale buffered frames). Intrinsics come from ``calib/camera.yaml``."""
    source = "real"

    def __init__(self, index: int = 0, w: int = 1280, h: int = 720, fps: int = 30, exposure: float | None = None,
                 gain: float | None = None, wb_kelvin: float | None = 4500, warmup_s: float = 1.5,
                 calib_file: str = "calib/camera.yaml", out_size: tuple[int, int] | None = (640, 480),
                 auto_wb: bool = False, device: str | None = None):
        self.device = device                    # name in Windows; the number is looked up at every connection (visor/hw/dshow.py)
        self.index, self.w, self.h, self.fps = index, w, h, fps
        self.exposure, self.gain, self.wb = exposure, gain, wb_kelvin
        self.auto_wb = auto_wb                  # True: for cameras whose manual white balance has a colour cast
        self.warmup_s = warmup_s
        self.calib_file = calib_file
        self.out_size = out_size
        self.cap = None
        self._frame: Frame | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self.seq = 0
        self.locked_settings: dict = {}
        self._sig = None
        self.soft: np.ndarray | None = None     # gain per colour channel after the camera (fit_light), None = untouched
        self._want_exposure: float | None = None
        self.changed_t: float | None = None     # wall time of the newest picture that differs from the one before

    def connect(self) -> None:
        backend = cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else cv2.CAP_ANY
        with _OPEN:
            if self.device:
                from visor.hw.dshow import find
                self.index = find(self.device, self.index)
            self.cap = cv2.VideoCapture(self.index, backend)
            if not self.cap.isOpened():
                raise RuntimeError(f"camera {self.index} could not be opened")
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.w)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.h)
            self.cap.set(cv2.CAP_PROP_FPS, self.fps)
            if self.auto_wb:
                self.cap.set(cv2.CAP_PROP_AUTO_WB, 1)
        # warm up with auto exposure / white balance, then lock what auto settled on (or the configured values)
        t0 = time.time()
        while time.time() - t0 < self.warmup_s:
            self.cap.read()
        exp = self.exposure if self.exposure is not None else self.cap.get(cv2.CAP_PROP_EXPOSURE)
        gain = self.gain if self.gain is not None else self.cap.get(cv2.CAP_PROP_GAIN)
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)   # DirectShow/V4L2: 0.25 = manual
        self.cap.set(cv2.CAP_PROP_EXPOSURE, exp)
        self.cap.set(cv2.CAP_PROP_GAIN, gain)
        if not self.auto_wb:
            self.cap.set(cv2.CAP_PROP_AUTO_WB, 0)
        if self.wb is not None and not self.auto_wb:
            self.cap.set(cv2.CAP_PROP_WB_TEMPERATURE, self.wb)
        self.locked_settings = dict(exposure=exp, gain=gain, wb_kelvin=self.wb,
                                    w=self.cap.get(cv2.CAP_PROP_FRAME_WIDTH), h=self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._stop.clear()
        self._thread = threading.Thread(target=self._grab, name="usb-camera", daemon=True)
        self._thread.start()

    def _grab(self) -> None:
        while not self._stop.is_set():
            if self._want_exposure is not None:         # set by the thread that owns the device
                self.exposure, self._want_exposure = self._want_exposure, None
                self.cap.set(cv2.CAP_PROP_EXPOSURE, self.exposure)
                self.locked_settings["exposure"] = self.exposure
            ok, bgr = self.cap.read()
            t = time.time()
            if not ok:
                time.sleep(0.01)
                continue
            if self.out_size is not None:
                bgr = cv2.resize(bgr, self.out_size, interpolation=cv2.INTER_AREA)
            self.seq += 1
            sig = hash(bgr[::16, ::16].tobytes())        # a frozen driver repeats the picture exactly; noise changes it
            if sig != self._sig:
                self._sig, self.changed_t = sig, t
            if self.soft is not None:
                bgr = np.clip(bgr * self.soft[::-1].astype(np.float32), 0, 255).astype(np.uint8)
            with self._lock:
                self._frame = Frame(rgb=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), t=t, seq=self.seq)

    def set_exposure(self, v: float) -> None:
        """DirectShow counts exposure in powers of two: -5 is half the light of -4."""
        self._want_exposure = float(v)

    def heartbeat(self) -> float | None:
        """Wall time of the newest picture that changed (None before the first); read without taking a frame."""
        return self.changed_t

    def read(self) -> Frame:
        t0 = time.time()
        while time.time() - t0 < 2.0:
            with self._lock:
                f = self._frame
            if f is not None:
                return f
            time.sleep(0.01)
        raise RuntimeError("no frame from camera")

    def intrinsics(self) -> dict:
        from pathlib import Path

        import yaml
        p = Path(self.calib_file)
        if not p.exists():
            raise FileNotFoundError(f"{p}: run scripts/hw_calibrate.py intrinsics first")
        d = yaml.safe_load(open(p, encoding="utf-8"))
        return dict(fx=d["fx"], fy=d["fy"], cx=d["cx"], cy=d["cy"], w=d["w"], h=d["h"], dist=d.get("dist", [0] * 5))

    def disconnect(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        if self.cap is not None:
            self.cap.release()
