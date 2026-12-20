# Progress: V.I.S.O.R. v4 (branch `v4`)

| Stage | Status | Notes |
|---|---|---|
| 0 Safeguard, verify, baseline | done | `reviews/stage_0.md`, `baseline_rgb_only.json` |
| 1 Camera-mode plumbing | done | `reviews/stage_1.md`, live fallback tested on Mock |
| 2 RGB-only overhead perception | done | `reviews/stage_2.md`: 60/60 without depth (v3 RGB-only: 56) |
| 3 Wrist perception branch | in progress | geometry works; small network and its comparison open |
| 4 Wrist-informed planning | in progress | fusion, release gate, grasp check work; on/off table open |
| 5 Fine-tuning, both modes | open |  |
| 6 Mission Control camera modes | open |  |
| 7 UI polish | open |  |
| 8 Performance, both modes | open |  |
| 9 Real-arm path on Mock | open |  |
| 10 Prediction and training evidence | open |  |
| 11 Freeze and one-time test | open |  |
| 12 Reports and docs | open |  |
| 13 Final launch | open |  |

Resume note: final test seeds start at 995200 (see DECISIONS.md, v4).

---

# Earlier: V.I.S.O.R. v3 (branch `v3`)

v1 and v2 are complete and frozen in `results/v1/`, `results/v2/`.

| Stage | Status | Notes |
|---|---|---|
| 0 Safeguard, baseline | done | `results/v3/perf/baseline/` |
| 1 Planner speed | done | `results/v3/perf/latency/` |
| 2 Multi-process runtime | done | `results/v3/perf/runtime/bench.json` |
| 3 Models | done | `model_selection.csv`, `reviews/stage_3.md` |
| 4 Planner upgrades on/off | done | `results/v3/upgrades_v3.csv`, `reviews/stage_4.md` |
| 5 Improvement rounds | done | 5 rounds in `results/v3/rounds/`, `reviews/stage_5.md` |
| 6 Design system | done | `docs/DESIGN_SYSTEM.md` |
| 7 Twin fidelity | done | `docs/images/v3/twin_vs_mujoco.png` |
| 8 Workspaces, Present, palette | done | 8 browser tests pass |
| 9 UI review rounds | done | `reviews/ui_round_1..3.md` |
| 10 Performance, soak, slow CPU | done, one budget missed | `results/v3/perf/BEFORE_AFTER.md` |
| 11 Real path on Mock | done | `reviews/stage_11.md`, `HARDWARE_TODO.md` |
| 12 Freeze and test once | done, run once | `reviews/stage_12.md`, `results/v3/summary.json` |
| 13 Report and docs | done | `scripts/make_report_v3.py`, `README.md`, `PITCH_NOTES.md` |
| 14 Launcher, videos, launch | done | `scripts/launch_v3.py`, `outputs/demo_v3_*.mp4`, `FINAL_SUMMARY.md` |
