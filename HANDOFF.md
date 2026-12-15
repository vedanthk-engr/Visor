# Handoff for the v3 build (working file; delete it in Stage 14)

Claimed by: overnight session, 2026-12-16 00:05 (Parts A, B, C)
(First thing a new session does: write its part and the time here, so no other session does the same work.)

Full spec: `VISOR_V3_BUILD_PROMPT.md`. Read only the stage you work on (grep `^## `). Status: `PROGRESS.md`. Reasons: `DECISIONS.md`.

## The user is asleep: no clicks overnight (2026-12-16, replaces any older instruction to stop after a part)
One session does Parts A, B and C in order, without stopping to offer a new session and without questions. Tick boxes and
commit after every item, so that work can restart here after a usage limit or a context summary. Keep the 30-min cron job
until Part C is done. Keep "Claimed by" set until then. Part C ends with the launch, which the user has approved.

An earlier "Part A session" was stopped and deleted by the user after a few minutes. It left `scripts/upgrades_table_v3.py`
and an edit to `scripts/model_table_v3.py`: read both before using them, nothing from it has been checked.

## What the user asked for and allowed
- Run Stages 0-14 to the end without questions; decide, log one line in DECISIONS.md, commit locally on `v3`.
- At the end open Mission Control, the MuJoCo viewer and the report on the screen, and leave them running.
- Save credits: fresh sessions, short outputs, no subagents. After a usage limit the work should restart by itself: create a
  CronCreate job (every 30 min) whose prompt continues from this file, and delete it when the session's part is done.
- Not allowed so far: pushing anything, or changing `main` / `v2`. Both lack `visor/data/` (an old .gitignore rule); mention it at the end.

## Rules from the spec that matter most
- Honest numbers only, from real runs. Never tune on test scenes. If the planner does not beat the scripted controller, say so.
- Test seeds 980000-989999 are unseen until Stage 12 and are used exactly once. Validation: 850000+, 960000+, 990000+. Mock/real templates: 940000+.
- Never write `results/v1`, `results/v2`. Real arm: Mock only, everything through RealSafety, nothing hardware-facing.
- Commit messages end with the Co-Authored-By line from the session's own instructions. Never stop processes you did not start.

## Practical
- Run from `V:/Project/Visor`. Python: `.venv/Scripts/python -W ignore` (CPU), `.venv_gpu/Scripts/python` (training). RAM is tight: at most 9 workers, one heavy job at a time.
- Filter output: `scripts/validate_v3.py ... 2>&1 | grep -v "^\[eval\]"`. 98 scenes take about 6 min.
- `.v2_eval/` is a git worktree with v2's code for the Stage 12 comparison. Do not `cd` into it.
- Start the app for tests: `.venv/Scripts/python -m visor.app --headless --port 8770`. Screens: `scripts/ui_shots.py --port 8770 --size 1920x1080 --out ...`.

## State now
- Planner model `checkpoints/v3/default.pt` = oc96_r0 (object-centric, 97/98 validation scenes, 293/294 cubes); `alt.pt` = flat512_r1 (96/98). All candidate models are within 95-97: a difference that size is noise, say so. Surprise limits recalibrated for it (held-out false alarms 4.8 %, detection 87 %).
- Scripted baseline with the same shared fixes: 97/98 scenes, 595 collision steps (`results/v3/val/r2fix_scripted.json`); planner 348 (r4) . Success is a tie on validation.
- Rounds 1-5 are in `results/v3/rounds/` (round 5 rejected).
- 51 non-browser tests passed before the stall-switch / contact-relaxation change. The browser tests (`tests/e2e`, 8) have not run since the early look and the external-run mode.

### Running in the first session (results land in files)
1. Upgrades on/off: `results/v3/val/up_*.json`: base, no_expert, no_prior, no_touch, no_conformal, no_stall, no_switch, no_unjam, no_early, value (84 scenes each, about 6 min each, started 23:50 on 2026-12-15). Wait for `up_value.json`.
2. `scripts/model_table_v3.py` -> `world_model_eval.json`, `model_selection.csv`, after re-scoring the round 0 models (`results/v3/wm_eval/*_on_all.json`). If those four files are missing, run: `.venv_gpu/Scripts/python -W ignore scripts/train_v3.py --dirs data/v3/branch_r0 data/v3/branch_r1 --tag all --eval checkpoints/v3/{flat256_r0,flat512_r0,oc96_r0,oc128_r0}.pt`, then the table script.

## Part A: stages 3-5 wrap-up and 9
- [x] `results/v3/upgrades_v3.csv` from up_*.json (scenes, cubes, collision steps, time, stalls per switch). Keep a switch only if it does not hurt; change `config.yaml` accordingly. Value head: train r0+r1 version only if up_value helps. Not built, to be stated: P4 information-gain look (a fixed look rule exists), 2-step beam, distilled student (latency is already in budget), P3 nudge. P7 self-reset: check or say not verified.
- [x] Reviews `results/v3/reviews/stage_3.md`, `stage_4.md`, `stage_5.md` (short, honest, what changed).
- [x] `pytest -q tests --ignore tests/e2e`, then `tests/e2e`.
- [x] Stage 9: round 1 screenshots exist without a review file. Three rounds at 1920x1080, 2560x1440, 1366x768; write `results/v3/reviews/ui_round_{1,2,3}.md`, fix what is found, rebuild `visor/app/frontend` (npm run build). Look at Present and Replay with a real recorded run.
## Part B: stages 2, 10, 11
- [x] Fix `docs/ARCHITECTURE_V3.md`: the physics step is 2 ms (500 Hz), not 1 kHz.
- [x] `scripts/bench_runtime.py`; UI frame rate -> `results/v3/perf/app_v3.json` (the Results page reads it); 30-min soak with the app open; 4x CPU throttle; `results/v3/perf/BEFORE_AFTER.md`. Nothing else may run meanwhile. Known miss: pauses p95 66-77 ms against a 50 ms budget.
- [x] Runtime children now exit when the app is killed (`_die_with_parent` in `visor/runtime/supervisor.py`): test it.
- [x] Stage 11 on Mock: 20 episodes (`collect_real.py`), fine-tune with v3 models, 10-episode check, HARDWARE_TODO.md.
## Part C: stages 12-14
- [ ] (frozen; test started 2026-12-16, do NOT start it again, use --tables_only if eval_raw.json exists) Commit, `evaluate_v3.py --freeze`, then `--run` once. v2 code path verified: it reproduces two recorded v2 episodes exactly. Single-process latency with `profile_decision.py`; `prediction_evidence.py` with at least 200 decisions (it still writes v2 image names).
- [ ] `scripts/make_report_v3.py` (does not exist yet; model it on make_report_v2.py), README, PITCH_NOTES (25 questions), PROGRESS, HARDWARE_TODO, HTML report.
- [ ] `scripts/launch_v3.py` is written but untested. Videos, launch, FINAL_SUMMARY.md, remove the `.v2_eval` worktree, delete this file.
