"""Headless benchmark of the live runtime (no browser): real-time factor, camera rate, control jitter, pauses, delay.

    python scripts/bench_runtime.py --camera-mode overhead_wrist --episodes 2 --out results/v4/perf/runtime/bench.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402


def pct(x, *q):
    return [round(float(v), 2) for v in np.percentile(x, q)] if len(x) else [None] * len(q)


def main() -> None:
    from visor.app.server import pick_checkpoint
    from visor.paths import load_config
    from visor.runtime import wire
    from visor.runtime.supervisor import Supervisor
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--source", default="sim")
    ap.add_argument("--condition", default="combined")
    ap.add_argument("--mode", default="full")
    ap.add_argument("--out", default="results/v4/perf/runtime/bench.json")
    ap.add_argument("--wrist-fault", default="", choices=["", "drop", "freeze"], help="break the wrist camera after the 8th decision")
    from visor.modes import add_mode_arg, apply_mode
    add_mode_arg(ap)
    a = ap.parse_args()
    cfg = apply_mode(load_config("config.yaml"), a.camera_mode)
    sv = Supervisor(cfg, pick_checkpoint(cfg), ".").start()
    ev = wire.sub(sv.ctx, [sv.ports["world_ev"], sv.ports["planner_ev"]], hwm=5000)
    fr = wire.sub(sv.ctx, sv.ports["frames"], hwm=50)
    try:
        ready, t0 = set(), time.time()
        while len(ready) < 2 and time.time() - t0 < 120:
            for m in wire.drain(ev):
                if m.get("type") == "proc":
                    ready.add(m["name"])
            if sv.ring.latest() is not None:          # the world's one-off "ready" may precede our subscription
                ready.add("world")
            time.sleep(0.05)
        print(f"ready in {time.time() - t0:.1f} s", ready)
        runs = []
        for k in range(a.episodes):
            sv.send("planner", cmd="start", seed=990000 + 5 + 10 * k, condition=a.condition, mode=a.mode, source=a.source)
            st, broken, events = dict(done=False), not a.wrist_fault, []
            frames = {"overhead": [], "wrist": []}
            late, pauses, delay, fdelay, pubgap, lat = [], [], [], [], [], []
            t_start = wall0 = None
            last_n, last_done, np_ = sv.ring.n, 0, 0
            while not st["done"]:
                for m in wire.drain(ev):
                    if m["type"] == "session":
                        if m["state"] in ("done", "stopped", "error"):
                            st = dict(m, done=True)
                    elif m["type"] in ("mode_fallback", "wrist"):
                        events.append(m)
                    elif m["type"] == "decision":
                        lat.append(m["latency_ms"])
                        delay.append(1000 * (time.time() - m["wall"]))
                for m in wire.drain(fr):
                    if m["type"] == "frame":
                        frames[m["camera"]].append(time.perf_counter())
                        fdelay.append(1000 * (time.time() - m["wall"]))
                if not broken and len(lat) >= 8:
                    broken = True
                    for p in ("render", "planner"):
                        sv.send(p, cmd="wrist_fault", kind=a.wrist_fault)
                n = sv.ring.n
                for i in range(max(last_n + 1, n - 200), n + 1):
                    r = sv.ring.get(i)
                    if r is None or r["state"] != 1:
                        continue
                    if t_start is None or r["t"] < t_sim0:
                        t_start, t_sim0, np_, last_wall = r["wall"], r["t"], 0, None
                    if last_wall is not None:
                        pubgap.append(1000 * (r["wall"] - last_wall))
                    last_wall = r["wall"]
                    t_end, t_sim1 = r["wall"], r["t"]
                    if r["done"] != last_done:
                        last_done = r["done"]
                        late.append(float(r["late_ms"]))
                    if r["npause"] > np_:
                        np_ = r["npause"]
                        pauses.append(float(r["pause_ms"]))
                last_n = n
                time.sleep(0.004)
            fps = {c: round((len(f) - 1) / (f[-1] - f[0]), 1) if len(f) > 2 else 0 for c, f in frames.items()}
            res = dict(camera_mode=cfg.get("camera_mode"), wrist_messages=sum(m["type"] == "wrist" for m in events),
                       fallback=[dict(reason=m["reason"], age_ms=m["age_ms"]) for m in events if m["type"] == "mode_fallback"],
                       seed=990005 + 10 * k, result=st.get("message"), success=st.get("success"),
                       real_time_factor=round((t_sim1 - t_sim0) / (t_end - t_start), 4), camera_fps=fps,
                       state_hz=round(1000 / np.mean(pubgap), 1), state_gap_ms_p95_max=pct(pubgap, 95, 100),
                       control_jitter_ms_p50_p95_max=pct(late, 50, 95, 100), pause_ms_mean=round(float(np.mean(pauses)), 1),
                       pause_ms_p50_p95_max=pct(pauses, 50, 95, 100), n_pauses=len(pauses), decisions=len(lat),
                       pause_per_decision_ms_mean_p95=[round(sum(pauses) / max(1, len(lat)), 1),
                                                       pct(sorted(pauses) + [0.0] * max(0, len(lat) - len(pauses)), 95)[0]],
                       decision_latency_ms_mean=round(float(np.mean(lat)), 1) if lat else None, decision_latency_ms_p95=pct(lat, 95)[0],
                       event_delay_ms_p95=pct(delay, 95)[0], frame_delay_ms_p50_p95=pct(fdelay, 50, 95))
            print(json.dumps(res, indent=1))
            runs.append(res)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(dict(machine="Windows 11, 12 logical cores, AMD Radeon 740M", runs=runs), indent=1))
    finally:
        sv.close()


if __name__ == "__main__":
    main()
