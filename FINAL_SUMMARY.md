# V.I.S.O.R. v5 "Finale Edition": final summary

v5 is ready for the assembly on 28 December: calibration, recording, fine-tuning, freeze, scored trials, scoreboard and report run as one
workflow, rehearsed end to end on Mock hardware. **Nothing has run on a physical SO-101 yet.** In simulation v5 sorts all 50 scenes of the
finale protocol in both camera modes. So do v4 and the scripted controller: these scenes no longer separate good systems.

## Do this after assembly

Everything is in [`docs/FINALE_RUNBOOK.md`](docs/FINALE_RUNBOOK.md), with a table of failures and fixes. The order:

1. Install on the finale laptop from `dist/visor_v5_offline.zip` (`install.bat`, no internet needed, Python 3.12 has to be there).
2. `python scripts/launch_v5.py`, then Hardware → **Bring-up wizard**: servos, directions, cameras, lens, table, base, joints, wrist, colours.
3. `python scripts/preflight.py --real --save-ref`, then `python scripts/preflight.py --real`: every line green.
4. **Press every stop device once.** Then hold a hand over the table with torque off and check that the red banner appears.
5. `python scripts/run_real.py --shadow` (arm still), then `--real --slow --profile demo --episodes 3`, then `--real --profile trial`.
6. Record about 30 episodes per camera mode, fine-tune, freeze. A rejected fine-tune is a normal result.
7. Rehearse six trials with practice seeds. Then `python scripts/judge_mode.py --backend real --real --freeze active --operator human --app --screen`.
8. `python scripts/make_report_v5.py --pack judge_pack` for the judges.

Look at cubes near a bin edge yourself before you confirm a score: the robot's own count was wrong there in simulation.

## Results (frozen at `c9bd132`, tag `v5-frozen`, 739 trials, run once, no technical errors)

| Scenes with all three cubes sorted | v5, two cameras | v5, one | v4, two | v4, one | Scripted, two | Scripted, one |
|---|---|---|---|---|---|---|
| 25 standard + 25 changed | 50 | 50 | 50 | 50 | 50 | 50 |
| 24 disturbed on purpose | 23 | 23 | 23 | 24 | 24 | 24 |
| 30 harder close-look scenes | 29 | 30 | 28 | 30 | 30 | 29 |
| 10 scenes, prediction on / off | 10 / 0 | 10 / 0 | | | | |
| 10 on Mock, 5 without recalibration, 5 with the wrist camera unplugged | 10, 5, 5 | 10, 5 | | | | |

No difference between v5, v4 and the scripted controller is larger than chance (p = 1.0). Prediction on against off: p = 0.002.

## What was built

| Area | Result |
|---|---|
| PS requirements | `scripts/check_ps_compliance.py`: 25 of 25 software items pass; 4 need the arm (real data, real trials, force limits on real servos, the demo) |
| Finale trials | Judge Mode: seeded scenes, printed true-scale sheets, camera-checked placement, crash-safe runner, override with reason, live scoreboard and live view |
| Real data to freeze | recorder with labels, fine-tune that rejects itself if it is not better, freeze that refuses changed code or models |
| Safety | stop by keyboard, app, foot pedal or button board; hand detection with hold and confirmation; speed profiles; operator stops, hard stops and holds counted separately |
| Stand-out features | What-If, Imagination Theatre, twin divergence, uncertainty map, scorecards, pre-flight in the app |
| App | 5 new pages, safety banner, projector text sizes and contrast, v5 results; reviewed at 1920, 1366 and 1280 pixels; 23 browser tests |
| Endurance | 30 minutes per camera mode, 147 episodes: no console error, no restart, no memory growth |
| Offline bundle | installed and tested in a clean environment without internet |

## Missed or not shown

| Target | Result |
|---|---|
| Pause between moves at most 50 ms (95th percentile) | 79 ms (two cameras) and 67 ms (one); v4 had 112 and 108. About 84 % of hand-overs have no pause |
| Fine-tuned model better than v4's | none of 12 comparisons; better predictions, fewer scenes sorted. v5 keeps the v4 model (`reviews/stage_9.md`) |
| Half as many collisions | no: fewer in finale scenes (4 against 9, 59 against 86), more in disturbed ones |
| Disturbances at least as good as the scripted controller | one scene short in each mode |
| Wrist camera visibly better on harder scenes | not shown (29 against 30 of 30) |
| Hands detected in 95 % of pictures | 93.4 %; 5 of 232 simulated hands were missed completely. Tape and a person at the stop button stay necessary |
| Camera pictures in the app at least 28 per second | two simulated cameras: 17 of 30 minutes below, worst 20.8; one camera: 1 of 30, worst 27.5. Display and decisions kept their pace |
| Force supervisor | gave false alarms in closed loop; off |

## Good to know

- Part of the planner's candidates come from the scripted controller, with a small fixed bonus. It takes them in about 71 % of decisions. Say so when asked; `PITCH_NOTES.md` has the wording.
- Two problems would have hurt at the venue and were found late: the arm's own shadow counted as a hand and stopped 12 of 41 Mock episodes, and
  `requirements.txt` lacked three packages, so a fresh laptop could not have started the program. Both are fixed and tested.
- `outputs/demo_v5_judge_mode.mp4` is a second take. In the first, the robot counted three sorted cubes where two were, and the operator corrected it.
- The frozen v3 and v4 models and results are unchanged. `launch_v4.py` still works; it got one new line, so that it uses `config_v4.yaml`.

## Housekeeping

- **Push:** `v4` and the tag `v4-final` are on GitHub. `v5` is committed locally only, because pushing it was not part of the task:
  `git push -u origin v5` and `git push origin v5-frozen`.
- Please delete `V:\tmp_ref2.json` by hand (a stray file from an earlier version).
- Not in git because of size: `outputs/` (videos, report), `judge_pack/`, `dist/`. Copy them to the USB stick.
- Videos: `outputs/demo_v5_{operate_wrist,theatre,whatif,safety_intrusion,judge_mode}.mp4`. Report: `outputs/report_v5.html`. For judges: `judge_pack/INDEX.html`.

---

# V.I.S.O.R. v4: final summary

v4 sorts cubes from a plain webcam (no depth) and, optionally, a wrist camera, in two separately trained and frozen camera modes.
Both modes sorted every unseen and every close-look test scene; they tie with each other and with the scripted rules. Nothing has
run on a physical SO-101 yet.

## Results (frozen at code commit `cdee16f`, test run once, `results/v4/summary.json`)

| Test | Overhead + Wrist | Overhead only | Scripted, one / two cameras | v3 (depth) | Random choice |
|---|---|---|---|---|---|
| 25 unseen scenes | 25 | 25 | 25 / 25 | 25 | |
| 24 disturbed scenes | 22 | 23 | 24 / 24 | | |
| 18 close-look scenes | 18 | 18 | 17 / 16 | | |
| 10 Mock hardware scenes | 10 | 9 | 9 / 10 | | |
| 5 scenes, wrist camera cut after 8 s | 5 (fallback) | | | | |
| 10 scenes, prediction on and off | 10 | 10 | | | 0 / 0 |

Two modes paired over 92 scenes: one scene each way (p = 1.0). Prediction on against off: p = 0.002 in both modes.

## Stages

| Stage | Result | Evidence |
|---|---|---|
| 0-2 | v3 regression guard passes; colour-only perception 60/60 on validation (v3 without depth: 56) | `reviews/stage_0..2.md` |
| 3 | Wrist offset 0.9 mm mean, landing 99 %, held 100 % (network), hidden cubes 94 % found, 22 → 3 mm | `wrist_heads.json`, `wrist_geometry.json` |
| 4 | Fusion, refine, release gate kept; grasp check off; 42 model inputs, not 57 | `wrist_features.csv`, `reviews/stage_4.md` |
| 5 | Three rounds per mode, none kept (better prediction, fewer scenes); collision veto measured (AUROC 0.97 / 0.96) and off; self-reset 30/30 per mode | `finetune_<mode>.csv`, `reviews/stage_5.md` |
| 6-7 | Mode switch, fallback banner, Hardware per mode; three UI review rounds at three sizes; 16 browser tests pass | `reviews/stage_6.md`, `ui_round_1..3.md` |
| 8 | Decisions 42 / 43 ms, cameras 30 fps, 1.00 × real time, 30-minute soaks without errors; **pause 112 / 108 ms against 50 ms (missed)** | `perf/MODES.md` |
| 9 | Mock: shadow, slow 3/3, normal 10/10 per mode, wrist unplug 2/2 | `reviews/stage_9.md` |
| 10 | 389 / 385 decisions with executed alternatives; 0.8 s error 6.9 / 7.4 mm | `prediction_evidence_<mode>.json` |
| 11 | Frozen, rehearsed, tested once | `freeze.json`, `reviews/stage_11.md` |
| 12 | `outputs/report_v4.html`, README, PITCH_NOTES, HARDWARE_TODO, DECISIONS, `docs/ARCHITECTURE_V4.md` | `reviews/stage_12.md` |
| 13 | `scripts/launch_v4.py/.bat/.sh`; videos `outputs/demo_v4_operate_wrist.mp4`, `_operate_overhead.mp4`, `_fallback.mp4`, `_two_eyes.mp4` | this file |

## Honest limits

- No physical arm; simulated pictures without real glare. The test cannot separate the two modes or beat the scripted rules.
- Models trained on v4 data predicted better but sorted fewer scenes, so both modes run v3's world model with v4 planning and perception.
- Pause between moves misses its target; the fallback switches 0.4-0.8 s after the last wrist picture (target 0.5 s).
- A seed mistake used test seeds 995000-995110 and 996000-996110 in a perception check before the test; the test starts at 995200.

## Housekeeping

- Branch `v4` is committed locally and **not pushed** (only v3 and its tag were pushed, as asked).
- `main` and `v2` lack `visor/data/`; use `v4`.
- Left on disk: `V:\tmp_ref2.json` (a stray reference file of mine, deletion was refused by the sandbox) and the worktree
  `.v3_final` (detached at the v3 tag, used to record the v3 reference): `git worktree remove .v3_final` removes it.
- Videos in `outputs/` are not committed (size).

---

# V.I.S.O.R. v3: final summary

v3 sorted all 25 unseen test scenes, up from 20 for v2 on the same scenes, in half the time. It is level with the hand-written scripted
controller, not better. Nothing has run on a physical SO-101 yet.

## Results

Frozen at commit `5c0731f2`; the test ran once. A scene counts when all three cubes are in the right bin.

| Test | v3 | Scripted controller | v2 | Random choice |
|---|---|---|---|---|
| 25 unseen scenes | 25 | 24 | 20 | not run |
| 24 disturbed scenes | 22 | 23 | not run | 0 |
| 10 scenes, prediction on and off | 10 | not run | not run | 0 |
| 10 scenes on Mock hardware | 10 | 9 | not run | not run |

v3 against the scripted controller: p = 1.0 in both large tests. v3 against v2: p = 0.06. With and without prediction: p = 0.002.
On their own earlier tests v1 sorted 20 of 25 (another arm) and v2 17 of 25.

## Speed

| Measure | v2 | v3 | Target | Met |
|---|---|---|---|---|
| Decision, mean / 95th percentile, planner alone | 154 / 291 ms | 34 / 38 ms | 100 / 200 ms | yes |
| Pause between moves, 95th percentile | not measured | 72-81 ms | 50 ms | **no** |
| Simulation speed with the app open | 0.88 x real time | 1.00 x | 0.98 x | yes |
| Camera pictures in the app | 8.7 fps | 30 fps | 28 fps | yes |
| App display | 60 fps | 60 fps | 58 fps | yes |

With the MuJoCo viewer running beside the app, a decision took about 100 ms. All measurements: `results/v3/perf/BEFORE_AFTER.md`.

## What was built

- A faster planner and a runtime in four processes, so the simulation never waits for the screen or the planner.
- A new world model, trained on what other moves would have done, chosen from ten by sorted scenes.
- Scripted proposals in the planner, recovery from jams and stalls, and grasping out of a bin.
- A rebuilt Mission Control with eleven pages, a faithful 3-D twin, replay and a guided tour (Present).
- The real-arm path rehearsed on Mock: shadow, slow, normal speed, practice, fine-tuning, evaluation.

## Kept, dropped, not built

- **Kept on:** all planner parts. Only the stall detector helps by more than chance (83 against 77 of 84 validation scenes).
- **Dropped:** the learned estimate of remaining work (82 of 84), training on the planner's own runs (95 against 97 of 98), and the model
  fine-tuned on Mock (7 against 9 of 10).
- **Not built:** nudging a cube free, choosing looks by what they would reveal, searching two moves ahead, a smaller copy of the model.

## Weak points

- A cube left on a bin rim: one of three scenes sorted. These are v3's only failures in the test.
- The model gave none of 19 real collisions a probability above 50 %. Found after the freeze, so reported and not fixed.
- v3 had no unwanted contact on the 25 unseen scenes, but about as much as the scripted controller under disturbance.
- The robot empties its own bins in 7 of 10 tries. Practice scenes are reset by hand.
- Simulation and Mock use camera depth; the real camera has colour only.

## Needs a decision

`main` and `v2` lack the source folder `visor/data/`: an ignore rule hid it from every commit, so a fresh clone of either cannot run. It is fixed on
`v3` only; those branches were left alone as instructed. Nothing has been pushed.

## Next steps on the physical arm

Follow `HARDWARE_TODO.md` in order: unpowered checks, calibration, shadow mode, slow mode at 30 % speed. Normal speed unlocks after three clean
scenes in a row. Then practice episodes, fine-tuning and the fixed evaluation in `docs/REAL_EVAL_PROTOCOL.md`.

## Where things are

`python scripts/launch_v3.py` opens everything. Report: `outputs/report_v3.html`. Videos: `outputs/demo_v3_operate.mp4`,
`demo_v3_disturbance.mp4`, `demo_v3_present.mp4`, `demo_v3_twin.mp4`. Pitch and 25 questions: `PITCH_NOTES.md`. `outputs/` is not in the repository.

---

# V.I.S.O.R. v2 — final summary

V.I.S.O.R. moved from the v1 SO-ARM100 simulation to the **SO-101**: a calibrated MuJoCo twin, the complete real-arm
code path verified on Mock hardware, upgrades A–K measured one at a time, three improvement rounds, and **VISOR
Mission Control**. Every number below comes from files in `results/v2/`. **Nothing has run on a physical SO-101
yet.** HARDWARE_TODO.md lists what remains.

## What was built
- **SO-101 twin + hardware layer:** LeRobot SO101 driver, USB camera, Mock backends hiding a randomized-gap MuJoCo
  world, and the RealSafety layer (limits, velocity/acceleration caps, geofence, load/temperature holds, watchdog,
  e-stop, slow mode).
- **Sim-to-real tools:** camera, table, base, joint and colour calibration with printables; Nelder-Mead system
  identification; RGB-only perception.
- **Real-arm scripts:** `run_real.py` (typed confirmation, shadow → slow → unlock), `collect_real.py`,
  `train_v2.py --real` (fine-tune vs residual), `eval_real.py` plus protocol.
- **Upgrades:** A touch, C stall detector and E per-phase conformal surprise are on. B value head and J IK table were
  measured and switched off. I explanations are logged. K residual was compared. F self-reset is experimental.
  D, G and H were not built.
- **Mission Control:** FastAPI + 20 Hz WebSocket telemetry, React/three.js twin, 11 panels, e-stop, replay.

## Results (frozen `dffaa10c422b627a`, test seeds used once)
| | result |
|---|---|
| sim test, 25 scenes | **17/25 full, 64/75 cubes (85 %)** · no prediction 1/75 · scripted 71/75 · flat-MLP 69/75 · v1 decision layer 59/75 |
| prediction on vs off | +2.52 cubes/scene, CI [2.2, 2.8], p < 10⁻⁷; ablation 22/30 vs 0/30, p = 0.004 |
| disturbances, 24 scenes | 16/24, 59/72 cubes · scripted 68/72 · no prediction 2/72 |
| Mock hardware, 10 episodes | 6/10, 26/30 cubes through the real-arm code path |
| upgrades (validation) | all off 6/14 → A + C + E 12/14; C alone +3 |
| sysID (Mock) | tracking 6.32 → 2.89 mrad (−54 %) |
| perception | 1.5–1.6 mm, 100 % detection |
| real-path on Mock | shadow ≤ 0.026 rad motion; slow 5/7 full; unlock logic refused correctly; fine-tune +16 gripper 26 → 6 mm |
| prediction evidence | +16 moving-cube error 14.6 mm (chosen) / 15.6 mm (counterfactual); touch 99.1 %; value corr 0.88 |

## Honest reading
Prediction is what makes the planner work, but on the test scenes the full v2 system is **not** better than a
hand-written scripted controller with the same perception, nor than the flat-MLP planner (trained on more data).
The upgrades' validation gain did not carry over measurably (vs v1 decision layer: +0.2 cubes/scene, p = 0.51).
Latency is about 600 ms per decision, far above the 120 ms target. The worst case is a cube starting in a wrong bin (0/3).

## Where things are
`README.md` (v2 then v1) · `outputs/report_v2.html` · `outputs/demo_v2_*.mp4` · `PITCH_NOTES.md` ·
`DECISIONS.md` · `HARDWARE_TODO.md` · `docs/REAL_EVAL_PROTOCOL.md` · launch everything:
`python scripts/launch_all_v2.py`.

---

# Appendix — v1 final summary (unchanged)


Simulation prototype for CodeRed26 Track 4 PS-1: an SO-ARM100 (MuJoCo) sorts red/green/blue cubes into matching bins
by planning with a learned action-conditioned world model. Every number below comes from files in `results/`.

## What was built
- Randomized MuJoCo scene (layout, lighting, table surface, base relocation, combined), noisy overhead RGB-D perception,
  wiggle self-calibration, IK + action-chunk primitives + safety filter.
- Data: 300 scripted-expert episodes (95.3 % expert success, 18 % injected failures, exploration) + 120 on-policy
  planner episodes (DAgger-style). Split by whole episode / scene configuration.
- World models: object-centric transformer ensemble (5 × 287 k params, chosen on validation) and flat-MLP ensemble
  (5 × 184 k params). Predict state at +8/+16 steps and grasp/place/collision/drop probabilities.
- MPC planner: ~80 imagined 16-step candidates per decision (phase-relevant proposals + CEM), predicted-outcome scoring
  with uncertainty penalty, execute 8, replan; surprise monitor; active perception; JSONL logs per decision.

## Results (frozen checkpoint `776b04208756dd96`, test seeds never used before)
| | result |
|---|---|
| generalization, 25 trials | **20/25 (80 %)** full success — standard 5/5, layout 4/5, lighting 4/5, surface 3/5, base relocation 3/3, combined 1/2 |
| ablation, 10 paired scenes | world model **9/10** (28/30 cubes) vs prediction-disabled random candidates **0/10** (0/30); +2.8 cubes/scene, sign test p = 0.002 |
| scripted controller, same 10 scenes | 9/10 (29/30 cubes) — **the world model is on par with, not better than, a hand-written controller** |
| flat MLP in the planner | 6/10 (20/30) |
| base relocation without / with calibration | 0/5 vs 5/5 (calibration error 0.1–1.3 mm) |
| world model, held-out test episodes | moving-cube error 5.6 / 7.8 / 11.1 mm at +8 / +16 / +32 steps (physics baseline 26.4 mm at +16); AUROC grasp 0.995, place 1.000, collision 0.968, drop 0.976; uncertainty–error ρ 0.84 |
| counterfactual prediction | actions not taken, executed from snapshots: 7.9 mm from the true state (chosen 8.0 mm); from the perceived state 18.2 / 14.7 mm — perception dominates the closed-loop error |
| latency | 167 ms mean / 346 ms p95 per decision (single CPU process) |

## Deliverables
- `outputs/report.html` — full report with figures (architecture, training curves, prediction error, uncertainty,
  correct/incorrect prediction evidence, trials, ablation, failure analysis, limitations, hardware path).
- `outputs/demo_dashboard.mp4` (combined-condition scene, 3/3 sorted) and `outputs/demo_surprise.mp4` (cube pushed
  away mid-grasp, surprise → replan, 3/3 sorted).
- `results/eval_trials.csv`, `results/ablation.csv`, `results/summary.json`, `results/eval_raw.json`, `results/freeze.json`,
  `results/world_model_eval.json`, `results/prediction_evidence*.json`, `logs/<run>/episode_*.jsonl`.
- `README.md`, `DECISIONS.md`, `PROGRESS.md`, `PITCH_NOTES.md`, `scripts/launch_all.py` / `.bat`.

## Honest caveats
- Simulation only; no LeRobot leader/follower hardware was used.
- The world-model planner does not beat a hand-written scripted controller on these scenes; it beats the
  prediction-disabled baseline required by the brief by a wide margin.
- Planner fixes were made on 14 validation scenes (6/14 → 13/14); test performance (20/25) is lower than validation, as expected.
- Object-centric training took 15.4 min (round 1); round 0 took ~30 min, over the 20-minute target.
- Evaluation episodes ran 10 in parallel, so latencies in the tables (~500–750 ms) are higher than single-process latency.
