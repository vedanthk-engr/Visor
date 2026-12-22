"""Stage 8 summary of both camera modes from the stored runs -> results/v4/perf/MODES.md and results/v4/modes_perf.json.

    python scripts/perf_modes_v4.py
"""
import json
from pathlib import Path

import numpy as np

P, MODES = Path("results/v4/perf"), ("overhead_wrist", "overhead_only")
NAME = {"overhead_wrist": "Overhead + Wrist", "overhead_only": "Overhead only"}


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def runtime(m):
    runs = load(P / f"runtime/{m}.json")["runs"]
    dl = [r["decision_latency_ms_mean"] for r in runs]
    return dict(dec_mean=np.mean(dl), dec_p95=max(r["decision_latency_ms_p95"] for r in runs),
                pause_p95=max(r["pause_per_decision_ms_mean_p95"][1] for r in runs), rtf=min(r["real_time_factor"] for r in runs),
                cam=min(min(v for k, v in r["camera_fps"].items() if m == "overhead_wrist" or k == "overhead") for r in runs), jitter=max(r["control_jitter_ms_p50_p95_max"][1] for r in runs),
                sorted=sum(bool(r["success"]) for r in runs), n=len(runs))


def soak(m):
    s = load(P / f"soak_{m}.json")
    rows = s["rows"]
    return dict(minutes=s["minutes"], episodes=s["episodes"], errors=len(s["console_errors"]), closed=s["websocket_closed"],
                fps_p5=min(r["ui_fps_p5"] for r in rows), rtf=min(r["real_time_factor"] for r in rows),
                cam=min(min(v for k, v in r["camera_fps"].items() if m == "overhead_wrist" or k == "overhead") for r in rows), dec=max(r["decision_ms_mean"] for r in rows),
                rss=(rows[0]["app_rss_MB"], rows[-1]["app_rss_MB"]), restarts=rows[-1].get("restarts", 0))


def main():
    R, S, A = {m: runtime(m) for m in MODES}, {m: soak(m) for m in MODES}, {m: load(P / f"app_{m}.json") for m in MODES}
    fb = load(P / "runtime/fallback.json")["runs"]
    op = {m: A[m]["workspaces"]["operate"] for m in MODES}
    rows = [
        ("Decision time, mean (planner, app closed)", {m: f"{R[m]['dec_mean']:.0f} ms" for m in MODES}, "60 ms"),
        ("Decision time, 95th percentile (app closed)", {m: f"{R[m]['dec_p95']:.0f} ms" for m in MODES}, "100 ms"),
        ("Decision time, mean / 95th percentile, Mission Control open", {m: f"{op[m]['decision_ms_mean']:.0f} / {op[m]['decision_ms_p95']:.0f} ms" for m in MODES}, "60 / 100 ms"),
        ("Pause between moves, 95th percentile", {m: f"{R[m]['pause_p95']:.0f} ms" for m in MODES}, "50 ms"),
        ("Camera pictures, slowest camera: episodes / worst minute of the soak", {m: f"{R[m]['cam']:.1f} / {S[m]['cam']:.1f} fps" for m in MODES}, "28 fps"),
        ("Simulation speed: episodes / worst minute of the soak", {m: f"{R[m]['rtf']:.3f} / {S[m]['rtf']:.3f} ×" for m in MODES}, "0.98 ×"),
        ("Control timing error, 95th percentile", {m: f"{R[m]['jitter']:.1f} ms" for m in MODES}, "5 ms"),
        ("App display rate, slowest 5 % (all workspaces)", {m: f"{A[m]['ui_fps_p5']:.0f} fps" for m in MODES}, "45 fps"),
        ("Age of the robot state on screen, 95th percentile", {m: f"{A[m]['data_age_ms_p50_p95'][1]:.0f} ms" for m in MODES}, "50 ms"),
        ("30-minute soak: episodes, console errors, restarts", {m: f"{S[m]['episodes']}, {S[m]['errors']}, {S[m]['restarts']}" for m in MODES}, "0 errors"),
        ("30-minute soak: highest decision mean of any minute", {m: f"{S[m]['dec']:.0f} ms" for m in MODES}, "60 ms"),
        ("30-minute soak: app memory, first → last minute", {m: f"{S[m]['rss'][0]} → {S[m]['rss'][1]} MB" for m in MODES}, "no growth"),
    ]
    met = lambda name: ""
    js = dict(rows=[dict(name=n, **v, budget=b) for n, v, b in rows])
    Path("results/v4/modes_perf.json").write_text(json.dumps(js, indent=1), encoding="utf-8")
    f = fb[0]
    md = ["# Performance of both camera modes (Stage 8)", "",
          f"Machine: {load(P / 'runtime/overhead_wrist.json')['machine']}. Sources: `results/v4/perf/runtime/<mode>.json` "
          f"({R['overhead_wrist']['n']} episodes per mode, no browser), `app_<mode>.json` (Mission Control in Chrome, 1920×1080, 25 s per "
          "workspace), `soak_<mode>.json` (30 minutes, one episode after another, one row per minute).", "",
          "| Measure | Overhead + Wrist | Overhead only | Target |", "|---|---|---|---|"]
    md += [f"| {n} | {v['overhead_wrist']} | {v['overhead_only']} | {b} |" for n, v, b in rows]
    md += ["", f"**Fallback** (`runtime/fallback.json`): the wrist camera was cut after the 8th decision; the episode finished "
           f"({f['result']}) on the overhead camera, reason recorded: {json.dumps(f.get('fallback'))}.", ""]
    Path(P / "MODES.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {P / 'MODES.md'} and results/v4/modes_perf.json")


if __name__ == "__main__":
    main()
