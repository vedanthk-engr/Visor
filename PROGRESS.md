# Progress: V.I.S.O.R. v5 "Finale Edition" (branch `v5`)

Order follows the prompt's §18 priorities. Resume: read this table, then `results/v5/reviews/`. Heavy jobs one at a time (one 10-worker pool).

| Stage | Status | Notes |
|---|---|---|
| 0 Safeguard, push, seed registry, baseline | done | `reviews/stage_0.md`, `baseline.json`; v4 + tag pushed |
| 1 PS reporting gaps + compliance checker | done | `reviews/stage_1.md`, `check_ps_compliance.py` 20/25 (rest = later stages) |
| 4 Physical safety (Mock-verified) | done | `reviews/stage_4.md`; hands: 93.4 % of pictures, 227 of 232 events, no false alarm in 24 episodes |
| 5 Real data -> quick fine-tune -> freeze | done on Mock | `reviews/stage_5.md`; wrist ft accepted, overhead_only rolled back (contacts) |
| 6 Judge Mode trial runner + placement guide | done | `reviews/stage_6.md`; Mock 24+25 and 25+25; live view added |
| 11 Bring-up kit, runbook, preflight | done | `reviews/stage_11.md`, `docs/FINALE_RUNBOOK.md`, `docs/JUDGE_GUIDE.md` |
| 8 Judge pack | done | `reviews/stage_8.md`, `scripts/make_report_v5.py --pack judge_pack` |
| 2 Pause <= 50 ms | done, target missed | `reviews/stage_2.md`; 79 / 67 ms, was 112 / 108 |
| 3 Collisions, veto, fallback timing | done, collision target missed | `reviews/stage_3.md` |
| 7 Stand-out features | done | `reviews/stage_7.md`, clips in `outputs/`, two story chapters, bundle tested |
| 9 Fine-tuning | done, nothing taken over | `reviews/stage_9.md`, `finetune.csv` |
| 10 Mission Control v5 polish | done | `reviews/stage_10.md`; soaks in `perf/soak_<mode>.json` |
| 12 Freeze and test once | done, run once | `reviews/stage_12.md`, `summary.json`, tag `v5-frozen` |
| 13 Docs | done | README, PITCH_NOTES (30 questions), HARDWARE_TODO, ARCHITECTURE_V5, cards |
| 14 Final launch | done | `FINAL_SUMMARY.md` |

The test seeds of v5 are used up. From now on only `scripts/evaluate_v5.py --tables_only`.

---

# Progress: V.I.S.O.R. v4 (branch `v4`)

| Stage | Status | Notes |
|---|---|---|
| 0 Safeguard, verify, baseline | done | `reviews/stage_0.md`, `baseline_rgb_only.json` |
| 1 Camera-mode plumbing | done | `reviews/stage_1.md`, live fallback tested on Mock |
| 2 RGB-only overhead perception | done | `reviews/stage_2.md`: 60/60 without depth (v3 RGB-only: 56) |
| 3 Wrist perception branch | done | `reviews/stage_3.md`, `wrist_heads.json`, `wrist_geometry.json` |
| 4 Wrist-informed planning | done | `reviews/stage_4.md`, `wrist_features.csv`; 42 inputs, grasp check off |
| 5 Fine-tuning, both modes | done, stopped by rule | `reviews/stage_5.md`: 3 rounds per mode, none kept; veto measured, not used; self-reset 30/30 |
| 6 Mission Control camera modes | done | `reviews/stage_6.md` |
| 7 UI polish | done | `ui_round_1..3.md`, 16 browser tests |
| 8 Performance, both modes | done, pause missed | `perf/MODES.md`, `reviews/stage_8.md` |
| 9 Real-arm path on Mock | done | `reviews/stage_9.md` |
| 10 Prediction and training evidence | done | `reviews/stage_10.md` |
| 11 Freeze and one-time test | done, run once | `reviews/stage_11.md`, `summary.json` |
| 12 Reports and docs | done | `outputs/report_v4.html`, `reviews/stage_12.md` |
| 13 Final launch | done | videos in `outputs/`, launched, `FINAL_SUMMARY.md` |

Resume note: final test seeds start at 995200 (see DECISIONS.md, v4). Run heavy jobs one at a time (one 10-worker pool; two ran out of memory). If results/v4/eval_raw.json exists the test has run: only `--tables_only` from then on.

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
