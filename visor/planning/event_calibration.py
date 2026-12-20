"""Calibrated event probabilities (v4).

The event heads are trained with class weights, so their raw output is not a probability of anything in particular; v3's
collision head gave none of 19 real collisions more than 0.5. ``scripts/calibrate_v4.py`` fits a monotone map from the raw
output to the observed frequency on held-out data, and a veto threshold with at most 5 % false vetoes.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

EVENTS = ("grasp", "place", "collision", "drop")


class EventCalibration:
    def __init__(self, maps: dict, veto: float = 1.0):
        self.maps = {k: (np.asarray(v["x"], float), np.asarray(v["y"], float)) for k, v in maps.items()}
        self.veto = veto

    def __call__(self, ev: np.ndarray) -> np.ndarray:
        out = np.array(ev, dtype=float)
        for k, (x, y) in self.maps.items():
            i = EVENTS.index(k)
            out[:, i] = np.interp(out[:, i], x, y)
        return out

    @staticmethod
    def load(path: str | Path) -> "EventCalibration | None":
        p = Path(path)
        if not p.exists():
            return None
        d = json.loads(p.read_text(encoding="utf-8"))
        return EventCalibration(d["maps"], float(d.get("veto", 1.0)))
