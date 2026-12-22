"""Small convolutional network on the wrist picture: where each cube is, what is held, where it would land.

Trained by ``scripts/train_wrist.py`` on randomised simulated pictures, run with ONNX on one thread. The geometric
estimator (:mod:`visor.perception.wrist_estimator`) does the same three jobs; ``results/v4/wrist_heads.json`` compares them
on validation pictures and ``wrist.json`` in the model folder says which one each job uses.
"""
from __future__ import annotations

import json
from pathlib import Path

try:
    import cv2
except ImportError:                 # the training environment has no OpenCV and does not need it
    cv2 = None
import numpy as np

W, H = 160, 120                    # input size (half of the perception size)
GW, GH = 40, 30                    # heatmap size
HELD = ("none", "red", "green", "blue")
LAND = ("none", "inside", "rim", "outside")


def build():
    """Torch module (training only)."""
    import torch
    import torch.nn as nn

    def block(a, b, s):
        return nn.Sequential(nn.Conv2d(a, a, 3, s, 1, groups=a, bias=False), nn.BatchNorm2d(a), nn.ReLU(inplace=True),
                             nn.Conv2d(a, b, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))

    class WristNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(nn.Conv2d(3, 24, 3, 2, 1, bias=False), nn.BatchNorm2d(24), nn.ReLU(inplace=True))
            self.s4 = nn.Sequential(block(24, 48, 2), block(48, 48, 1))
            self.s8 = nn.Sequential(block(48, 80, 2), block(80, 80, 1))
            self.s16 = nn.Sequential(block(80, 128, 2), block(128, 128, 1))
            self.l16, self.l8, self.l4 = nn.Conv2d(128, 48, 1), nn.Conv2d(80, 48, 1), nn.Conv2d(48, 48, 1)
            self.up = nn.Upsample(scale_factor=2, mode="nearest")
            self.heat = nn.Sequential(block(48, 48, 1), nn.Conv2d(48, 3, 1))
            self.cls = nn.Sequential(nn.Linear(128 * 4 * 5, 96), nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(96, 3 + 4 + 4))

        def forward(self, x):
            x = self.s4(self.stem(x))
            a = self.s8(x)
            b = self.s16(a)
            u = self.up(self.l16(b))[:, :, :a.shape[2]] + self.l8(a)
            u = self.up(u)[:, :, :x.shape[2]] + self.l4(x)
            p = nn.functional.avg_pool2d(b, 2, 2)[:, :, :4]
            p = nn.functional.pad(p, (0, 0, 0, 4 - p.shape[2]))
            return self.heat(u), self.cls(p.flatten(1))          # heatmaps; [visible x3, held x4, landing x4]
    return WristNet()


def prepare(rgb: np.ndarray) -> np.ndarray:
    x = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA) if rgb.shape[:2] != (H, W) else rgb
    return (x.astype(np.float32).transpose(2, 0, 1) / 255.0 - 0.45) / 0.25


def decode(heat: np.ndarray) -> np.ndarray:
    """Peak of every heatmap with sub-cell precision: (3, 2) pixels of the 320 x 240 picture."""
    out = np.zeros((3, 2))
    for i, h in enumerate(heat):
        y, x = np.unravel_index(int(np.argmax(h)), h.shape)
        y0, y1, x0, x1 = max(0, y - 2), min(GH, y + 3), max(0, x - 2), min(GW, x + 3)
        w = np.exp(h[y0:y1, x0:x1] - h[y, x])
        gy, gx = np.mgrid[y0:y1, x0:x1]
        out[i] = [(gx * w).sum() / w.sum(), (gy * w).sum() / w.sum()]
    return (out + 0.5) * 320 / GW - 0.5


class WristNetRunner:
    def __init__(self, onnx: str | Path):
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads = o.inter_op_num_threads = 1
        self.s = ort.InferenceSession(str(onnx), o, providers=["CPUExecutionProvider"])
        p = Path(onnx).with_suffix(".json")
        self.info = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def __call__(self, rgb: np.ndarray) -> dict:
        heat, c = self.s.run(None, {"x": prepare(rgb)[None]})
        c = c[0]
        soft = lambda v: np.exp(v - v.max()) / np.exp(v - v.max()).sum()
        return dict(uv=decode(heat[0]), visible=1 / (1 + np.exp(-c[:3])), held=soft(c[3:7]), landing=soft(c[7:]))
