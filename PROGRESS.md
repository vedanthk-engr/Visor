# Progress: V.I.S.O.R. v3 (branch `v3`)

v1 and v2 are complete and frozen in `results/v1/`, `results/v2/`.

| Stage | Status | Notes |
|---|---|---|
| 0 Safeguard, baseline | done | `results/v3/perf/baseline/` |
| 1 Planner speed | done | `results/v3/perf/latency/` |
| 2 Multi-process runtime | done, soak pending | `results/v3/perf/runtime/bench.json` |
| 3 Models | in progress | choose, calibrate, write `model_selection.csv`, `world_model_eval.json`, review |
| 4 Planner upgrades on/off | pending | `results/v3/upgrades_v3.csv` |
| 5 Improvement rounds | in progress | 3 of at least 4 logged in `results/v3/rounds/` |
| 6 Design system | done | `docs/DESIGN_SYSTEM.md` |
| 7 Twin fidelity | done | `docs/images/v3/twin_vs_mujoco.png` |
| 8 Workspaces, Present, palette | done | e2e to re-run |
| 9 UI review rounds | in progress | round 1 captured; 3 needed |
| 10 Performance, soak, slow CPU | pending | `results/v3/perf/BEFORE_AFTER.md` |
| 11 Real path on Mock | pending | 20 episodes, fine-tune, 10-episode check |
| 12 Freeze and test once | pending | `scripts/evaluate_v3.py --freeze`, then `--run` |
| 13 Report and docs | pending | architecture doc written |
| 14 Launcher, videos, launch | pending | launcher written, not tested |
