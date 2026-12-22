"""Exclusion-zone monitor on synthetic intrusions: true positives on hand frames, false positives on every other frame.

    python scripts/zone_eval.py [--episodes 12] [--every 4] [--out results/v5/safety/zone_eval.json] [--frames-out PATH]

Frames: the overhead webcam picture of the twin while the scripted controller sorts a validation scene (arm moving,
cubes carried, dropped and placed), in all six conditions (lighting, surface, base relocation, combined ...), seeds
1090000+ (v5 validation range). Positives: a synthetic hand + forearm composited for a few consecutive frames, entering
from a random picture edge (skin tones from very light to very dark, blue nitrile and black gloves), shaded with the
frame's own light and casting a soft shadow. Negatives: all other frames, including the frames right after a hand left.
Acceptance (prompt, Stage 4): TP >= 95 %, FP <= 2 %.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TONES = {"light": (226, 190, 160), "medium": (198, 140, 96), "tan": (165, 110, 70), "dark": (120, 76, 46),
         "very_dark": (82, 52, 36), "glove_blue": (60, 105, 200), "glove_black": (32, 32, 34)}
PX_PER_CM = 13.5          # C270 at 78 cm, 960 px across ~71 cm


def hand_mask(shape, rng, edge: str | None = None, depth: float | None = None, scale: float | None = None):
    """(mask float32 0..1, edge, palm centre) of a forearm + hand entering from ``edge`` ``depth`` of the way in."""
    h, w = shape[:2]
    edge = edge or rng.choice(["left", "right", "bottom", "top"])
    s = (scale or rng.uniform(0.85, 1.15)) * PX_PER_CM
    depth = depth if depth is not None else rng.uniform(0.18, 0.55)
    if edge in ("left", "right"):
        y = rng.uniform(0.2, 0.8) * h
        x = depth * w if edge == "left" else (1 - depth) * w
        start = np.array([0.0 if edge == "left" else w - 1.0, y + rng.uniform(-60, 60)])
    else:
        x = rng.uniform(0.2, 0.8) * w
        y = depth * h if edge == "top" else (1 - depth) * h
        start = np.array([x + rng.uniform(-60, 60), 0.0 if edge == "top" else h - 1.0])
    palm = np.array([x, y])
    d = palm - start
    d /= np.linalg.norm(d) + 1e-9
    n = np.array([-d[1], d[0]])
    m = np.zeros((h, w), np.uint8)
    wrist = palm - d * 5 * s
    cv2.line(m, tuple(np.int32(start - d * 40)), tuple(np.int32(wrist)), 1, int(7.5 * s))          # forearm
    cv2.ellipse(m, tuple(np.int32(palm)), (int(4.6 * s), int(5.2 * s)), float(np.degrees(np.arctan2(d[1], d[0]))), 0, 360, 1, -1)
    spread = rng.uniform(0.0, 0.25)
    for k, off in enumerate((-2.7, -0.9, 0.9, 2.7)):                                               # fingers
        ang = (k - 1.5) * spread
        fd = d * np.cos(ang) + n * np.sin(ang)
        base = palm + d * 4.2 * s + n * off * s
        L = rng.uniform(5.5, 7.5) * s
        cv2.line(m, tuple(np.int32(base)), tuple(np.int32(base + fd * L)), 1, int(1.7 * s))
    tb = palm + n * 4.2 * s
    cv2.line(m, tuple(np.int32(tb)), tuple(np.int32(tb + (n * 0.8 + d * 0.6) * 5 * s)), 1, int(2.0 * s))   # thumb
    mf = cv2.GaussianBlur(m.astype(np.float32), (5, 5), 0)
    return mf, edge, palm


def composite(rgb: np.ndarray, mask: np.ndarray, tone, rng) -> np.ndarray:
    """Paste a hand of colour ``tone`` lit like the frame, with a soft shadow beside it."""
    img = rgb.astype(np.float32)
    L = cv2.GaussianBlur(img.mean(2), (0, 0), 25)
    light = np.clip(L / max(1.0, float(np.percentile(L, 90))), 0.35, 1.2)[..., None]
    sh = np.roll(np.roll(mask, int(rng.integers(8, 25)), 0), int(rng.integers(8, 25)), 1)
    sh = cv2.GaussianBlur(sh, (0, 0), 9)
    img *= 1 - 0.35 * sh[..., None]
    tex = rng.normal(0, 6, img.shape[:2])[..., None]
    shade = 0.8 + 0.25 * cv2.GaussianBlur(rng.random(img.shape[:2]).astype(np.float32), (0, 0), 15)[..., None]
    hand = np.clip(np.asarray(tone, np.float32)[None, None] * light * shade + tex, 0, 255)
    a = mask[..., None]
    return np.clip(img * (1 - a) + hand * a, 0, 255).astype(np.uint8)


def capture(episodes: int, every: int, seed0: int = 1090000):
    """(rgb, joints, cam, base, condition, seed) frames from scripted sorting episodes on the twin."""
    from visor.hw.factory import make_sim_backend
    from visor.planning.mpc import VisorAgent
    from visor.paths import load_config
    from visor.seeds import guard_validation
    from visor.sim.randomize import sample_scene
    from visor.sim.scene import make_reach_check
    conds = ["standard", "lighting", "surface", "combined", "base_relocation", "layout"]
    seeds = [seed0 + 10 * k for k in range(episodes)]
    guard_validation(seeds)
    cfg = load_config()
    cfg["camera_mode"] = "overhead_only"
    be = make_sim_backend()
    be.use_depth = False
    out = []
    for k, seed in enumerate(seeds):
        cond = conds[k % len(conds)]
        ag = VisorAgent(be, cfg, None, mode="scripted", seed=seed)
        n = [0]
        frames = []
        step = be.step

        def hook(t, step=step, frames=frames, n=n):
            r = step(t)
            n[0] += 1
            if n[0] % every == 0:
                rgb, _ = be.observe_camera()
                frames.append((rgb.copy(), be.joints().copy()))
            return r
        be.step = hook
        scfg = sample_scene(seed, cond, make_reach_check(be.scene))
        try:
            ag.run_episode(scfg)
        finally:
            del be.step
        cam = be.camera_params()
        out.append(dict(seed=seed, condition=cond, base=tuple(scfg.base), cam=cam, frames=frames))
        print(f"[zone] episode {seed} {cond}: {len(frames)} frames", flush=True)
    return out


def evaluate(eps, rng_seed: int = 0, hand_every: int = 9, hand_len: int = 4, cfg=None) -> dict:
    from visor.safety.zone import ZoneConfig, ZoneMonitor
    from visor.sim.scene import Scene
    ik = Scene().ik
    rng = np.random.default_rng(rng_seed)
    tp = fn = fp = tn = 0
    per_tone = {t: [0, 0] for t in TONES}
    per_cond: dict = {}
    lat = []
    events = det_events = 0
    for e in eps:
        mon = ZoneMonitor(e["cam"], e["base"], ik, cfg or ZoneConfig())
        fr = e["frames"]
        mon.reset(fr[0][0], fr[0][1])
        k, t = 1, 0.0
        pc = per_cond.setdefault(e["condition"], dict(tp=0, fn=0, fp=0, tn=0))
        while k < len(fr):
            t += 0.2
            if k % hand_every == 0 and k + hand_len < len(fr):
                tone = list(TONES)[int(rng.integers(len(TONES)))]
                edge = rng.choice(["left", "right", "bottom", "top"])
                sc = rng.uniform(0.85, 1.15)
                events += 1
                hit = False
                for j in range(hand_len):           # the hand comes in deeper over a few frames
                    m, _, _ = hand_mask(fr[k][0].shape, rng, edge, 0.12 + 0.1 * j, sc)
                    img = composite(fr[k][0], m, TONES[tone], rng)
                    t0 = time.perf_counter()
                    r = mon.update(t, img, fr[k][1])
                    lat.append((time.perf_counter() - t0) * 1000)
                    per_tone[tone][1] += 1
                    if r["intrusion"]:
                        tp += 1; pc["tp"] += 1; per_tone[tone][0] += 1; hit = True
                    else:
                        fn += 1; pc["fn"] += 1
                    k += 1
                    t += 0.2
                det_events += hit
                mon.state, mon.free_since = "clear", None   # the operator confirmed; the next frames are negatives
                continue
            t0 = time.perf_counter()
            r = mon.update(t, fr[k][0], fr[k][1])
            lat.append((time.perf_counter() - t0) * 1000)
            if r["intrusion"]:
                fp += 1; pc["fp"] += 1
                mon.state, mon.free_since = "clear", None
            else:
                tn += 1; pc["tn"] += 1
            k += 1
    return dict(tp=tp, fn=fn, fp=fp, tn=tn, tp_rate=round(tp / max(1, tp + fn), 4), fp_rate=round(fp / max(1, fp + tn), 4),
                events=events, events_detected=det_events, per_tone={t: dict(detected=a, frames=b, rate=round(a / max(1, b), 3)) for t, (a, b) in per_tone.items()},
                per_condition=per_cond, ms_per_frame=dict(mean=round(float(np.mean(lat)), 2), p95=round(float(np.percentile(lat, 95)), 2)))


def clean_pass(eps, cfg=None, base="calibrated") -> dict:
    """The episodes as they are, without any hand: one alarm is enough to stop the arm, so episodes are counted, not
    frames. ``base``: calibrated = the true base; nominal = never told (the v5 bug before Stage 12)."""
    from visor.safety.zone import ZoneConfig, ZoneMonitor
    from visor.sim.scene import Scene
    ik = Scene().ik
    bad = []
    for e in eps:
        mon = ZoneMonitor(e["cam"], e["base"] if base == "calibrated" else (0.0, 0.22, 0.0), ik, cfg or ZoneConfig())
        mon.reset(*e["frames"][0])
        hits = [k for k, (rgb, q) in enumerate(e["frames"][1:], 1) if mon.update(0.2 * k, rgb, q)["intrusion"]]
        if hits:
            bad.append(dict(seed=e["seed"], condition=e["condition"], frames=len(hits), first=hits[0]))
    return dict(episodes=len(eps), stopped=len(bad), which=bad)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results/v5/safety/zone_eval.json")
    a = ap.parse_args()
    os.environ.setdefault("VISOR_QUIET", "1")
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(a.workers) as ex:              # six conditions per part, so every part sees all of them
        eps = sum(ex.map(capture, [6] * (a.episodes // 6), [a.every] * (a.episodes // 6),
                         [1090000 + 60 * k for k in range(a.episodes // 6)]), [])
    from visor.safety.zone import ZoneConfig
    r = evaluate(eps)
    old = evaluate(eps, cfg=ZoneConfig(uncover=False))
    r["clean_episodes"] = clean_pass(eps)
    r["before_fix"] = dict(tp_rate=old["tp_rate"], fp_rate=old["fp_rate"], per_tone=old["per_tone"],
                           clean_shadow_rule_off=clean_pass(eps, ZoneConfig(uncover=False)),
                           clean_as_shipped=clean_pass(eps, ZoneConfig(uncover=False), "nominal"))
    r.update(episodes=a.episodes, frames=sum(len(e["frames"]) for e in eps), conditions=sorted({e["condition"] for e in eps}),
             accept=dict(tp_rate=">= 0.95", fp_rate="<= 0.02", clean_episodes_stopped=0),
             passed=bool(r["tp_rate"] >= 0.95 and r["fp_rate"] <= 0.02 and r["clean_episodes"]["stopped"] == 0))
    p = ROOT / a.out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(r, indent=1))
    print(json.dumps({k: r[k] for k in ("tp_rate", "fp_rate", "events", "events_detected", "per_tone", "ms_per_frame", "clean_episodes", "before_fix", "passed")}, indent=1))


if __name__ == "__main__":
    main()
