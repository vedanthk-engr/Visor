"""Joint tracking error |q - command| per control step, free motion vs steps with an arm contact (sim, validation
scenes). Measures whether "the arm lags its command" can stop a push into a wall within a chunk.

    python scripts/tracking_probe.py --sets contact --camera-mode overhead_only
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "results" / "v5" / "perf"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera-mode", default="overhead_only")
    ap.add_argument("--max", type=int, default=15)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    os.environ.setdefault("VISOR_QUIET", "1")
    from validate_v3 import override
    from validate_v5 import trials_for
    from visor.modes import apply_mode, load_mode
    from visor.paths import load_config
    from visor.planning.mpc import VisorAgent
    from visor.seeds import guard_validation
    from visor.sim.randomize import sample_scene
    from visor.sim.scene import Scene
    scenes = sorted({(t.seed, t.condition) for t in trials_for("contact")})[: a.max]
    guard_validation([s for s, _ in scenes])
    base = load_config(ROOT / "config.yaml")
    override(base, a.set)
    pack, cfg, wm, _ = load_mode(apply_mode(base, a.camera_mode))
    free, touch, per = [], [], []
    for seed, cond in scenes:
        sc = Scene()
        ag = VisorAgent(sc, cfg, wm, mode="full", seed=seed)
        st = dict(n=0, kind="")

        def on_step(ag_):
            e = float(np.abs(np.asarray(sc.joints())[:5] - np.asarray(ag_.sc.ctrl)[:5]).max())
            n = len(getattr(sc, "contact_kind", []))
            (touch if n > st["n"] else free).append(e)
            st["n"] = n

        ag.on_control_step = on_step
        r = ag.run_episode(sample_scene(seed, cond), episode_id=0)
        per.append(dict(seed=seed, condition=cond, contact_steps=len(sc.contact_kind), sorted=r.get("cubes_correct")))
        print(f"{seed} {cond}: contact steps {len(sc.contact_kind)}, sorted {r.get('cubes_correct')}", flush=True)
    F, T = np.degrees(free), np.degrees(touch)
    q = lambda x, p: round(float(np.percentile(x, p)), 2) if len(x) else None
    rep = dict(camera_mode=a.camera_mode, overrides=a.set, n_free=len(F), n_contact=len(T),
               free_deg={p: q(F, p) for p in (50, 95, 99, 99.9)}, contact_deg={p: q(T, p) for p in (5, 25, 50, 75)},
               false_stop_rate={str(t): round(float(np.mean(F > t)), 4) for t in (3, 4, 5, 6, 8)},
               contact_caught={str(t): round(float(np.mean(T > t)), 3) if len(T) else None for t in (3, 4, 5, 6, 8)}, scenes=per)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"tracking_probe_{a.camera_mode}{a.tag}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "scenes"}, indent=1))


if __name__ == "__main__":
    main()
