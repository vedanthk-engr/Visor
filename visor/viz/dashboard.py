"""Headless dashboard video: overhead camera with imagination overlay, wrist camera,
candidate score bars with confidence, surprise meter, phase / progress / latency, surprise banner."""
from __future__ import annotations

from collections import deque

import cv2
import imageio
import numpy as np

from visor.viz.imagination import candidate_futures, draw_overlay, score_color

W, Hh = 1280, 720
FONT = cv2.FONT_HERSHEY_SIMPLEX


def put(img, text, org, scale=0.5, color=(235, 235, 235), th=1):
    cv2.putText(img, text, org, FONT, scale, color, th, cv2.LINE_AA)


class Dashboard:
    def __init__(self, title: str = "V.I.S.O.R.", every: int = 1):
        self.frames: list[np.ndarray] = []
        self.title = title
        self.every = every
        self.k = 0
        self.rec = None
        self.futures: list = []
        self.surprise_hist = deque(maxlen=60)
        self.banner = 0
        self.mode = ""

    # hooks for VisorAgent
    def on_plan(self, agent, rec) -> None:
        self.rec = rec
        self.mode = agent.mode
        self.futures = candidate_futures(agent, rec)
        self.surprise_hist.append((rec.surprise, rec.surprise_flag))
        if rec.surprise_flag:
            self.banner = 24

    def on_control_step(self, agent) -> None:
        self.k += 1
        if self.k % self.every:
            return
        self.frames.append(self.compose(agent))

    # ------------------------------------------------------------------
    def compose(self, agent) -> np.ndarray:
        # sim: the agent's scene; Mock hardware: the hidden world's scene (what the "real" camera/arm see)
        sc = agent.sc.scene if getattr(agent.sc, "scene", None) is not None else agent.sc
        frame = np.full((Hh, W, 3), 22, np.uint8)
        top = sc.render("overhead", 640, 480)
        if self.futures and hasattr(agent, "est"):
            top = draw_overlay(top, self.futures, agent.est)
        top = cv2.resize(top, (853, 640), interpolation=cv2.INTER_LINEAR)
        frame[56:696, 12:865] = top
        wrist = sc.render("wrist_cam", 320, 240)
        frame[56:296, 885:1205] = wrist
        put(frame, self.title + "  -  Vision-Informed Sorting via Outcome Reasoning", (14, 36), 0.75, (255, 255, 255), 2)
        put(frame, "overhead camera + imagined futures (green=high score, red=low, white=chosen)", (16, 714), 0.45, (180, 180, 180))
        put(frame, "wrist camera", (885, 50), 0.45, (180, 180, 180))
        x0, y0 = 885, 320
        rec = self.rec
        sorted_n = int(sc.sorted_mask().sum())
        put(frame, f"mode: {self.mode}   cubes sorted: {sorted_n}/3   t={sc.d.time:5.1f}s", (x0, y0), 0.5)
        if rec is not None:
            put(frame, f"phase: {rec.phase}", (x0, y0 + 22), 0.5, (120, 220, 255))
            put(frame, f"plan latency: {rec.latency_ms:5.0f} ms   step {rec.step}", (x0, y0 + 44), 0.5)
            # top candidate bars with confidence
            put(frame, "top candidates: score  |  confidence", (x0, y0 + 74), 0.45, (180, 180, 180))
            if rec.top:
                sc_ = np.array([t[1] for t in rec.top])
                unc = rec.scores["uncertainty"] if rec.scores is not None else None
                lo, hi = sc_.min(), sc_.max()
                for r, (c, s, _, _) in enumerate(rec.top):
                    y = y0 + 92 + r * 24
                    t = (s - lo) / (hi - lo + 1e-9)
                    wbar = int(20 + 150 * t)
                    col = score_color(t)
                    cv2.rectangle(frame, (x0, y), (x0 + wbar, y + 16), col, -1)
                    put(frame, f"{c.describe()[:18]:18s} {s:6.2f}", (x0 + 176, y + 13), 0.42)
                    if unc is not None:
                        u = float(unc[c.id]) if c.id < len(unc) else 0.0
                        conf = float(np.clip(1 - u / 0.02, 0, 1))
                        cv2.rectangle(frame, (x0 + 340, y + 3), (x0 + 340 + int(40 * conf), y + 13), (90, 170, 255), -1)
                        cv2.rectangle(frame, (x0 + 340, y + 3), (x0 + 380, y + 13), (120, 120, 120), 1)
            else:
                put(frame, "(no world model: " + ("random candidate" if self.mode == "random" else "scripted rules") + ")",
                    (x0, y0 + 100), 0.45, (200, 160, 160))
        # surprise meter
        y1 = y0 + 230
        put(frame, "surprise meter (prediction error vs threshold)", (x0, y1), 0.45, (180, 180, 180))
        ph, pw = 90, 370
        cv2.rectangle(frame, (x0, y1 + 8), (x0 + pw, y1 + 8 + ph), (60, 60, 60), 1)
        thr = agent.threshold
        ymax = max(3 * thr, max([s for s, _ in self.surprise_hist], default=0) * 1.1, 1e-6)
        ty = int(y1 + 8 + ph - ph * thr / ymax)
        cv2.line(frame, (x0, ty), (x0 + pw, ty), (60, 60, 230), 1)
        put(frame, f"thr {thr * 1000:.0f} mm", (x0 + pw - 70, ty - 4), 0.38, (120, 120, 255))
        hist = list(self.surprise_hist)
        for i, (s, f) in enumerate(hist):
            x = x0 + int(i * pw / 60)
            h = int(ph * min(s / ymax, 1))
            cv2.rectangle(frame, (x, y1 + 8 + ph - h), (x + 4, y1 + 8 + ph), (60, 60, 240) if f else (90, 200, 90), -1)
        if self.banner > 0:
            self.banner -= 1
            cv2.rectangle(frame, (12, 60), (865, 110), (30, 30, 200), -1)
            put(frame, "SURPRISE -> slowing down, re-observing, replanning", (30, 95), 0.9, (255, 255, 255), 2)
        return frame

    def save(self, path: str, fps: int = 20) -> None:
        if not self.frames:
            return
        imageio.mimsave(path, self.frames, fps=fps, codec="libx264", quality=7, macro_block_size=8)
