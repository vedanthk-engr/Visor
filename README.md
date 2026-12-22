# V.I.S.O.R. — Vision-Informed Sorting via Outcome Reasoning

**A robot arm that sorts cubes by imagining the future, and checks what it imagined.** Before each move, V.I.S.O.R. predicts
what about 80 possible moves would do, makes the best one, and compares the result with the prediction.

CodeRed26 · Track 4 · PS-1 *World-Model-Based Robotic Sorting*.

<p align="center"><img src="docs/images/v5/operate_1920.png" width="900" alt="Mission Control in Overhead + Wrist mode: live twin, both camera pictures, and the reason for the current decision"></p>

**Everything here ran in simulation or on Mock hardware**, a second simulation with hidden errors behind the real arm's
interface. Nothing has run on a physical SO-101 yet. [`HARDWARE_TODO.md`](HARDWARE_TODO.md) lists the steps for that.

> **Use the `v5` branch** (or `v4`). The `main` and `v2` branches lack the `visor/data/` package (it was caught by an ignore rule there),
> so their code does not run from a fresh clone.

## v5: ready for the finale

v5 adds what a team needs on the day: calibration steps, recording on the real arm, a quick fine-tune that rejects itself if it is not
better, a freeze, a trial runner with a scoreboard, and safety around people. The planner and the world model are v4's, with smaller fixes.

### Results of the one-time test (simulation)

Both camera modes, the configuration and the code were frozen first. The test ran once, on scenes nobody had used.

| Scenes with all three cubes sorted | v5, two cameras | v5, one camera | v4, two | v4, one | Scripted, two | Scripted, one |
|---|---|---|---|---|---|---|
| Standard scenes | 25/25 | 25/25 | 25/25 | 25/25 | 25/25 | 25/25 |
| Changed scenes (layout, light, table, base, all) | 25/25 | 25/25 | 25/25 | 25/25 | 25/25 | 25/25 |
| Disturbed on purpose | 23/24 | 23/24 | 23/24 | 24/24 | 24/24 | 24/24 |
| Harder close-look scenes | 29/30 | 30/30 | 28/30 | 30/30 | 30/30 | 29/30 |
| Prediction on / off, 10 scenes | 10 / 0 | 10 / 0 |  |  |  |  |
| Mock hardware | 10/10 | 10/10 |  |  |  |  |
| Base moved, no recalibration step | 5/5 | 5/5 |  |  |  |  |
| Wrist camera unplugged | 5/5 |  |  |  |  |  |
| Mean time per finale scene | 17.9 s | 19.3 s | 18.5 s | 19.5 s | 18.1 s | 19.6 s |
| Collision steps, finale scenes | 4 | 59 | 9 | 86 | 47 | 160 |

- **v5, v4 and the scripted rules are level.** No difference in the table is larger than chance (p = 1.0 in every comparison).
- **Prediction is what makes the planner work.** Choosing at random among the same moves sorts none of the 10 scenes (p = 0.002).
- **These scenes are too easy to rank good systems.** A perfect score here says little about the physical arm.
- **Not tried twice.** 739 trials, none lost to a technical error, none repeated.

### Quick start

```bash
python -m venv .venv && .venv\Scripts\activate && pip install -r requirements.txt
python scripts/launch_v5.py                # Mission Control, the MuJoCo viewer, the report and the judge pack
python scripts/launch_v5.py --theatre      # also the Imagination Theatre on the second screen
python scripts/launch_v5.py --judge        # Judge Mode: trials and scoreboard
```

Without internet: `python scripts/bundle_offline.py build` makes a zip with the code, the models and every Python package.
`install.bat` inside it installs without a connection. Python 3.12 has to be on the laptop already.

### On finale day

[`docs/FINALE_RUNBOOK.md`](docs/FINALE_RUNBOOK.md) has the day plan, the packing list, every command and a table of failures with fixes. In short:

| Step | Command |
|---|---|
| Calibrate | Mission Control → Hardware → Bring-up wizard |
| Check | `python scripts/preflight.py --real` |
| Watch without moving, then slowly | `python scripts/run_real.py --shadow`, then `--real --slow` |
| Record | `python scripts/collect_real.py --camera-mode overhead_wrist --n 30` |
| Fine-tune, freeze | `python scripts/quick_finetune_real.py --data <folder>`, `python scripts/freeze_real.py --packs <folder>` |
| Scored trials | `python scripts/judge_mode.py --backend real --real --freeze active --app` |
| Report for the judges | `python scripts/make_report_v5.py --pack judge_pack` |

Every step was rehearsed on Mock hardware. Nothing moves the arm without `--real` and a typed confirmation.

### New in the app

- **What-If:** pick a past decision, choose another move, and see it played out from the same moment next to what the model imagined.
- **Imagination Theatre:** a full-screen view for an audience.
- **Judge Mode:** placement guide, live scoreboard, every trial with its record.
- **Safety:** a hand in the workspace stops the arm; a person has to confirm before it goes on.
- **Twin divergence, Real Data, Pre-flight, uncertainty map.** Text sizes and contrast for projectors are in Settings.

### Limitations

- No result from a physical arm.
- In simulation v5 does not sort more scenes than v4 or the scripted rules.
- The planner's candidates include a suggestion from the scripted controller, with a small fixed bonus. It was chosen in about 71 % of decisions on validation.
- The hand detector missed 5 of 232 simulated hands. Tape and an operator at the stop button stay necessary.
- The pause between moves misses its target of 50 ms: 95 % are shorter than 79 ms (two cameras) and 67 ms (one). About 84 % of the hand-overs have no pause at all.
- The force supervisor gave false alarms in closed loop and is off.
- Contacts with the bin walls did not get fewer. The goal was half as many.

Design: [`docs/ARCHITECTURE_V5.md`](docs/ARCHITECTURE_V5.md). For judges: [`docs/JUDGE_GUIDE.md`](docs/JUDGE_GUIDE.md).

---

# v4 (kept as published)

## v4: two camera modes

v4 sees the way the real kit will: a plain webcam above the table (colour only, no depth) and, optionally, a small camera on the
gripper. It runs in one of two modes, each with its own validated and frozen models (`checkpoints/frozen/v4/<mode>/`):

* **Overhead + Wrist** (default): the wrist camera finds cubes the overhead camera cannot see, corrects the last centimetres of a
  grasp, and checks before the jaws open that the cube will land inside the bin.
* **Overhead only**: the webcam alone. If the wrist camera fails during a run, V.I.S.O.R. switches to this mode by itself and says so.

The mode changes between episodes only, with `--camera-mode overhead_wrist|overhead_only` or the switch in Mission Control's top bar.

### Results of the one-time test

Both modes were frozen before the test, and the test ran once on scenes nobody had used. Every system got the same scenes.

| Test | Overhead + Wrist | Overhead only | Scripted rules, one / two cameras | v3 (depth camera) |
|---|---|---|---|---|
| 25 unseen scenes | 25 sorted, 75/75 cubes, 18.0 s | 25, 75/75, 20.6 s | 25 / 25 | 25 |
| 24 scenes disturbed on purpose | 22 sorted, 69/72 | 23, 71/72 | 24 / 24 | |
| 18 scenes that need a close look | 18 sorted, 54/54 | 18, 54/54 | 17 / 16 | |
| 10 scenes on Mock hardware | 10 sorted | 9 | 9 / 10 | |
| Wrist camera cut after 8 s (5 scenes) | 5 finished in fallback | | | |
| 10 scenes, prediction on and off | 10 against 0 | 10 against 0 | | |

- **The two modes tie.** Paired over 92 scenes, each sorted one scene the other did not. The overhead webcam alone is already
  good enough for these scenes; with the wrist camera the arm is faster on unseen scenes (18.0 against 20.6 s) but had more contact in
  the close-look scenes.
- **Neither mode beats the scripted rules.** Two and one disturbed scenes fewer, one or two close-look scenes more; none of it is
  larger than chance.
- **Prediction is what makes the planner work.** With random choice among the same proposals it sorts nothing (p = 0.002).
- **What the wrist camera does, on validation:** switched off one use at a time on 182 scenes, fusion, refine and the release gate
  each cost scenes (`results/v4/wrist_features.csv`). Hidden cubes: 94 % found, error 22 → 3 mm.

<p align="center"><img src="results/v4/plots/modes_overview.png" width="900" alt="Both modes and the baselines on the three test sets"></p>

| Speed (laptop, 12 cores, integrated graphics) | Overhead + Wrist | Overhead only | Target |
|---|---|---|---|
| Decision time, mean / 95th percentile | 42 / 49 ms | 43 / 70 ms | 60 / 100 ms |
| Camera pictures | 30 fps | 30 fps | 28 fps |
| Simulation speed with the app open | 1.00 × | 1.00 × | 0.98 × |
| Pause between moves, 95th percentile | **112 ms** | **108 ms** | 50 ms (missed) |
| 30-minute run: console errors, restarts | 0, 0 | 0, 0 | |

Full table: [`results/v4/perf/MODES.md`](results/v4/perf/MODES.md). Report: `outputs/report_v4.html`.

### Quick start

```bash
python -m venv .venv && .venv\Scripts\activate && pip install -r requirements.txt
python scripts/launch_v4.py                               # Mission Control, the MuJoCo viewer and the report
python scripts/launch_v4.py --camera-mode overhead_only   # the same with one camera
python -m visor.app --camera-mode overhead_wrist          # Mission Control alone (--browser for a browser tab)
```

The frozen models in `checkpoints/frozen/v4/` are used automatically.

| Task | Command |
|---|---|
| Tests (including the v3 regression guard) | `python -m pytest -q tests` |
| Test tables and plots from the stored test run | `python scripts/evaluate_v4.py --tables_only`, `python scripts/plots_v4.py` |
| Evidence for the predictions, per mode | `python scripts/prediction_evidence_v4.py --camera-mode overhead_wrist` |
| Real arm (shadow, then slow, then normal) | `python scripts/run_real.py --shadow --camera-mode overhead_wrist` (see `HARDWARE_TODO.md`) |
| Report, videos | `python scripts/make_report_v4.py`, `python scripts/make_videos_v4.py` |

Design: [`docs/ARCHITECTURE_V4.md`](docs/ARCHITECTURE_V4.md). Reasons for decisions: [`DECISIONS.md`](DECISIONS.md).

### Limitations

- No result from a physical arm; the webcam and wrist pictures are simulated (lens, noise, exposure, blur), without real glare or printed colours.
- The two camera modes tie on the test, and so does the scripted rule set.
- Models trained or fine-tuned on v4 data predicted better but sorted fewer validation scenes, so both modes use v3's world model.
- The calibrated collision veto cost scenes and is off; the safety filter protects the arm.
- The pause between moves misses its target (112 ms against 50 ms), and the fallback takes 0.4–0.8 s, not 0.5 s at most.

---

# v3 (kept as published)

## v3 results

The system was frozen before the test, and the test ran once on scenes nobody had used before.

| Test | V.I.S.O.R. v3 | Scripted controller | Others |
|---|---|---|---|
| 25 unseen scenes | **25 sorted, 75/75 cubes, 20.8 s** | 24 sorted, 74/75, 23.2 s | v2: 20 sorted, 70/75, 41.7 s |
| 24 scenes disturbed on purpose | 22 sorted, 70/72, 28.4 s | **23 sorted**, 70/72, **24.7 s** | random choice: 0 sorted |
| 10 scenes, prediction on and off | **10 sorted, 30/30** | not run | random choice: 0 sorted, 1/30 |
| 10 scenes on Mock hardware | 10 sorted, 30/30 | 9 sorted, 29/30 | |

- **v3 is level with the hand-written scripted controller.** Both differences are within chance (p = 1.0).
- **The prediction is what makes the planner work.** With random choice among the same proposals it sorts nothing (p = 0.002).
- **v3 is better than v2** on the same scenes, by five scenes (p = 0.06, just short of the usual limit).
- The scripted controller's next move is one of the proposals the planner scores. Without it, v3 sorts just as many validation
  scenes (83 of 84).

<p align="center"><img src="results/v3/plots/test_overview.png" width="800" alt="Cubes in the right bin for each system"></p>

| Speed on a laptop without a graphics card | v2 | v3 |
|---|---|---|
| Decision time, mean / 95th percentile | 154 / 291 ms | 34 / 38 ms |
| Simulation speed with the app open | 0.88 × real time | 1.00 × |
| Camera pictures in the app | 8.7 fps | 30 fps |

The decision times are for the planner alone. With Mission Control and the MuJoCo viewer running side by side, as `launch_v3.py`
starts them, a decision took about 100 ms; use `--no-viewer` for a faster display. One speed target was missed: the pause between moves is 72–81 ms at the 95th percentile, and the target was 50 ms.

## Quick start

```bash
python -m venv .venv && .venv\Scripts\activate && pip install -r requirements.txt
python scripts/launch_v3.py          # Mission Control, the MuJoCo viewer and the report
python -m visor.app                  # Mission Control alone (--browser for a browser tab)
```

In a fresh clone, copy the frozen models to the working folder first: copy `checkpoints/frozen/v3/*.pt` to `checkpoints/v3/`, and
`visor_wm.pt` there once more as `default.pt`.

| Task | Command |
|---|---|
| Tests | `python -m pytest -q tests` |
| Evidence for the predictions | `python scripts/prediction_evidence.py` |
| Test tables and plots from the stored test run | `python scripts/evaluate_v3.py --tables_only` |
| Videos, report | `python scripts/make_videos_v3.py`, `python scripts/make_report_v3.py` |

Design and code: [`docs/ARCHITECTURE_V3.md`](docs/ARCHITECTURE_V3.md), [`docs/DESIGN_SYSTEM.md`](docs/DESIGN_SYSTEM.md). Reasons for
decisions: [`DECISIONS.md`](DECISIONS.md). Real arm: follow [`HARDWARE_TODO.md`](HARDWARE_TODO.md) in order.

## Limitations

- No result from a physical arm.
- A cube left on a bin rim is the open weakness: one of three such scenes sorted.
- The model ranks risky moves above safe ones but gave none of 19 real collisions a probability above 50 %. The safety filter
  protects the arm, not the model.
- On the 25 unseen scenes v3 had no unwanted contact with bins, table or cubes. Under disturbance it had about as much as the
  scripted controller.
- Simulation and Mock runs also use camera depth. The real camera has colour only.
- The robot empties its own bins in only 7 of 10 tries, so practice scenes are reset by hand.

---

# v2 (kept as published)

## v2 results

The system was frozen before any test seed ran (`results/v2/freeze.json`, world model `dffaa10c422b627a`).
Test seeds 950000+ (generalization) and 970000+ (disturbances) were used exactly once.

| Test | VISOR v2 (A + C + E) | Comparison (same scenes) |
|---|---|---|
| **Generalization, 25 scenes** (seeds 950000+) | **17/25 full sorts, 64/75 cubes (85 %)**, 45.9 s; standard 4/5, layout 2/5, lighting 5/5, surface 3/5, base relocation 3/3, combined 0/2 | no prediction (random candidates) 0/25, 1/75 cubes · **scripted controller 23/25, 71/75** · flat-MLP world model 21/25, 69/75 · v1 decision layer (all upgrades off) 15/25, 59/75 |
| Paired vs no prediction (25 scenes) | +2.52 cubes per scene, 95 % CI [+2.2, +2.8], sign test p < 10⁻⁷ | |
| Paired vs scripted / flat MLP / v1 method | −0.28 / −0.20 / +0.20 cubes per scene; none significant (p = 0.11 / 0.51 / 0.51) | |
| **Ablation, 10 paired scenes** (955000+) | 5/10 full, 22/30 cubes | prediction disabled 0/10, 0/30; +2.2 cubes per scene, CI [+1.5, +2.8], p = 0.004 |
| **Disturbances, 24 scenes** (970000+, 8 types × 3) | **16/24, 59/72 cubes**; knock during carry, lighting change and occlusion 3/3 each; wrong bin 0/3 | scripted 21/24, 68/72 (planner −0.38 cubes per scene, p = 0.06) · no prediction 0/24 |
| **Mock hardware, 10 episodes** (975000+, hidden gaps) | **6/10, 26/30 cubes**, through the real-arm code path | |
| Planning latency | 604 ms mean per decision (one CPU process, 4 episodes in parallel) | v1: 167 ms with the smaller SO-ARM100 IK problem |

**How to read this honestly.** The world model is what makes the planner work: with predictions switched off, it
sorts 1 cube in 75. But on these test scenes the full v2 system is *not* better than a hand-written scripted
controller with the same perception (23/25), nor than the same planner using the flat-MLP model (21/25; that ensemble was trained on more data, expert plus on-policy episodes, while the object-centric model is the round-0 expert-only one). It is level
with the v1 decision layer (15/25), so the upgrades' validation gain (6/14 → 12/14) did not carry over to the test
seeds at a measurable level. Test success (68 %) is below validation (86 %): the upgrades were chosen on 14
validation scenes, and that selection overfits. Failures are loops near bin walls on new layouts, both combined
scenes, and a cube that starts in the wrong bin (0/3, the same bin-wall problem as F).

<p align="center"><img src="results/v2/plots/test_overview.png" width="760" alt="test overview"><br>
<img src="results/v2/plots/test_disturbance.png" width="760" alt="disturbance test by type"></p>

### Upgrades: each one switched on and off (14 validation scenes, same seeds, `results/v2/upgrades.csv`)

| Upgrade | What it does | Validation, on → off | Kept |
|---|---|---|---|
| **A** touch | 6 proprioceptive features (jaw position, command, gap, velocity, servo load, gripper height) → MLP contact type (none / cube / bin wall / table); vetoes "holding a cube" when the jaw is blocked by a wall | 12/14 vs 12/14 (40.3 s vs 43.0 s); contact accuracy 95.6 % (99.1 % on executed chunks) | yes |
| **B** value head | learned V(s) = discounted cubes left to sort, added to the score as V(s₊₁₆) − V(s) | 11/14 on vs 12/14 off; correlation with the truth at +16: 0.88 | no (no gain) |
| **C** stall detector | spots repeated or no-progress decisions, adds a boredom penalty and forces a fresh look | 12/14 vs **9/14** | yes |
| **E** conformal surprise | per-phase (reach / grasp / carry / place) split-conformal thresholds, α = 0.05 | 12/14 vs 11/14 (40.3 s vs 48.4 s); false alarms 4.6–7.3 % in every phase (pooled threshold: 0.2–15.8 %) | yes |
| **I** explanations | every decision records its score terms vs the runner-up, plus a one-line reason (shown in the app) | no behaviour change by design | yes |
| **J** IK table | precomputed top-down IK initial guesses (IK was 80 % of decision time) | latency 922 → 372 ms, but 10/14 vs 12/14 | no |
| **K** residual model | sim model frozen, learn the real-minus-sim correction | on Mock-hardware data, a plain fine-tune beat it (+16 gripper error 6.0 vs 9.6 mm; sim-only 26.3 mm) | hardware path |
| **F** self-reset | un-sort the cubes for unattended practice | could not reliably pick cubes out of bins | experimental |
| D, G, H | information-gain looks, perception-aware model, surprise replay | not implemented | – |
| **all off** | the v1 decision layer on the SO-101 twin | 12/14 with A + C + E vs **6/14** with none | |

### Sim-to-real pipeline (run end to end on Mock hardware)

| Step | Result on Mock hardware | Command |
|---|---|---|
| Calibration: intrinsics, ArUco table, base, joints, colours | table points 0.9–1.2 mm; base 1.6 mm | `python scripts/hw_calibrate.py all` |
| System identification (Nelder-Mead per joint, held-out excitation) | tracking error 6.32 → 2.89 mrad (**−54 %**); latency within 1.9 ms | `python scripts/sysid.py` |
| RGB-only perception (like the real USB camera) | 1.5–1.6 mm cube error, 100 % detection | `python scripts/eval_perception.py` |
| Shadow mode (real observations, commands go only to the twin) | 136–152 planned commands; arm moved ≤ 0.026 rad | `python scripts/run_real.py --shadow --backend mock` |
| Slow mode (30 %, time-stretched chunks) | 5 of 7 episodes fully sorted (19/21 cubes) | `python scripts/run_real.py --real --slow --backend mock` |
| Normal-speed unlock | needs 3 *consecutive* clean slow episodes: reached once, then reset by a 2-cube episode, as designed; normal speed was refused when locked | `python scripts/run_real.py --real --backend mock` |
| Data collection (expert + planner, manual-reset fallback) | 20 episodes, 11 full sorts | `python scripts/collect_real.py --backend mock --n 20` |
| Fine-tune vs residual (held-out Mock episodes) | +16 gripper error 26.3 → 6.0 mm, moving cube 36.3 → 29.8 mm (fine-tune chosen) | `python scripts/train_v2.py --real --data data/mock_real/episodes --tag mock` |

### Prediction evidence v2 (8 validation scenes, 257 decisions, 982 executed candidates)

- Moving-cube error at +16 steps: **14.6 mm** for chosen actions (12.5 mm from the true state). For counterfactual actions, executed from a simulator snapshot, it is **15.6 mm** (12.1 mm).
- Touch contact type: 99.1 % correct over 4,536 closed-jaw steps; a bin wall was read correctly in 13 of 26 cases.
- Value head: predicted vs true V at +16, correlation 0.88.
- Figures: [`docs/images/v2_prediction_evidence_correct.png`](docs/images/v2_prediction_evidence_correct.png), [`docs/images/v2_prediction_evidence_incorrect.png`](docs/images/v2_prediction_evidence_incorrect.png).

### Improvement rounds (validation only)

| Round | Hypothesis | Validation | Outcome |
|---|---|---|---|
| 0 | baseline: model trained on expert data | 9/14 (36/42 cubes) | accepted |
| 1 | the loops come from states the expert never visits: add 120 on-policy episodes | 3/14 (25/42) | **rejected**, reverted |
| 2 | the failures are decision-level, not prediction error: r0 model + A + C + E | **12/14** (40/42), 40.3 s | accepted |

<p align="center"><img src="results/rounds/progress.png" width="600" alt="validation success per round"></p>

---

## VISOR Mission Control

A local desktop app (FastAPI + WebSocket telemetry at 20 Hz, React + three.js, pywebview window) for the sim, the Mock
rig or the real arm. Panels: 3-D digital twin with imagined futures, camera views, decision inspector (candidates,
score terms, chosen vs runner-up with the reason), prediction vs reality with the surprise meter, joint telemetry
(position, velocity, load, temperature, voltage), episode timeline with markers, performance, calibration (runs
`hw_calibrate.py` steps), labelling, results. The E-STOP button and the space bar stop the arm through the safety layer.

```bash
python -m visor.app                 # window (pywebview); --browser for a browser tab; --headless for server only
```

| | |
|---|---|
| <img src="docs/images/app_decision.png" width="430"> | <img src="docs/images/app_pred.png" width="430"> |
| <img src="docs/images/app_twin.png" width="430"> | <img src="docs/images/app_joints.png" width="430"> |

Recordings replay identically (`source: replay`), which is how the app's screenshots and tests were checked.

---

## v2 quick start

```bash
python -m venv .venv && .venv\Scripts\activate && pip install -r requirements.txt
python scripts/launch_all_v2.py     # builds + opens outputs/report_v2.html, starts Mission Control with a live
                                    # combined episode, and the MuJoCo viewer (Windows: scripts\launch_all_v2.bat)
python scripts/status.py --watch    # progress of long background jobs, read from logs/v2
```

| Step | Command | Output |
|---|---|---|
| Validation run with upgrade switches | `python scripts/validate.py --tag X --set stall=0` | `results/v2/val_X_sim.json`, `validation_log.csv` |
| Upgrade table | `python scripts/upgrades_table.py` | `results/v2/upgrades.csv` |
| Disturbance suite (validation) | `python scripts/disturbance_suite.py --seeds 2` | `results/v2/disturbance_val.csv` |
| Prediction evidence | `python scripts/prediction_evidence.py` | `results/v2/prediction_evidence.json`, figures |
| Freeze, then test once | `python scripts/evaluate_v2.py --freeze` then `--run` | `results/v2/summary.json`, CSVs, plots |
| Videos | `python scripts/make_videos_v2.py` | `outputs/demo_v2_*.mp4` |
| Report | `python scripts/make_report_v2.py` | `outputs/report_v2.html` |

### On the real SO-101

Follow [`HARDWARE_TODO.md`](HARDWARE_TODO.md) in order and stop at the first failed check. Only `run_real.py`,
`collect_real.py`, `hw_calibrate.py --real` and `eval_real.py` talk to the motors. Each one needs `--real` plus a
typed confirmation, sends every command through `RealSafety` (joint, velocity and acceleration limits, geofence,
load and temperature holds, watchdog, e-stop) and starts in shadow mode. Normal speed stays locked until 3
consecutive clean slow episodes. Tests, training and evaluation never send motor commands. Real evaluation follows
[`docs/REAL_EVAL_PROTOCOL.md`](docs/REAL_EVAL_PROTOCOL.md).

### Limitations (v2)

- No physical-arm results yet. Mock hardware cannot model cable drag, servo deadband under load, camera
  auto-exposure or print tolerances.
- Decision latency is 370–900 ms on this CPU, far above the 120 ms target, so the arm waits while the planner thinks.
- On the disturbance suite, the hand-written scripted controller with the same perception is more robust than the
  planner, especially after lighting changes and with a cube already in the wrong bin.
- The on-policy round made the model worse, and the sysID-randomized retraining was not done. The accepted model
  learned from expert data only.
- D, G and H were not built, F does not work in bins, and B and J did not help in closed loop.

---

## v1 — simulation prototype (SO-ARM100)

The v1 README is kept unchanged below. Its numbers are frozen in `results/` and `checkpoints/frozen/v1/` and were not
re-run or edited for v2. Its section links refer to the v1 headings.

### Contents

1. [Results at a glance](#1-results-at-a-glance)
2. [The simulated robot and test conditions](#2-the-simulated-robot-and-test-conditions)
3. [How it works](#3-how-it-works)
4. [The world model](#4-the-world-model)
5. [Training data and training](#5-training-data-and-training)
6. [World-model evaluation (held-out test episodes)](#6-world-model-evaluation-held-out-test-episodes)
7. [Future-prediction evidence: right and wrong](#7-future-prediction-evidence-right-and-wrong)
8. [Closed-loop evaluation: 25 generalization trials](#8-closed-loop-evaluation-25-generalization-trials)
9. [Ablation: world model vs prediction disabled](#9-ablation-world-model-vs-prediction-disabled)
10. [Surprise-driven replanning](#10-surprise-driven-replanning)
11. [Logging](#11-logging)
12. [Development history: what failed and how it was fixed](#12-development-history-what-failed-and-how-it-was-fixed)
13. [Limitations](#13-limitations)
14. [Path to hardware](#14-path-to-hardware)
15. [Installation and usage](#15-installation-and-usage)
16. [Repository layout](#16-repository-layout)
17. [Reproducibility and honesty rules](#17-reproducibility-and-honesty-rules)

---

### 1. Results at a glance

All numbers are produced by the scripts in this repository and stored in `results/`; the checkpoint was **frozen before
any test scene was run** (`results/freeze.json`, sha256 `776b04208756dd96`) and test seeds (900000+) were never used for
training or tuning.

| Evaluation | Result |
|---|---|
| **Generalization, 25 test trials** | **20 / 25 fully sorted (80 %)** — standard 5/5, layout 4/5, lighting 4/5, surface 3/5, base relocation 3/3, combined 1/2 |
| **Ablation, 10 paired scenes** | world model **9/10** (28/30 cubes) vs prediction-disabled baseline **0/10** (0/30); +2.8 cubes per scene, 95 % CI [+2.4, +3.0], sign test p = 0.002 |
| Scripted rule-based controller (same 10 scenes) | 9/10 (29/30 cubes) — **on par with the world model, not worse or better** |
| Flat-MLP world model in the same planner | 6/10 (20/30 cubes) |
| Base relocation without / with wiggle self-calibration | 0/5 vs **5/5** (calibration error 0.1–1.3 mm) |
| World-model accuracy (moving cubes, held-out test episodes) | **5.6 / 7.8 / 11.1 mm** at +8 / +16 / +32 steps (physics baseline: 26.4 mm at +16) |
| Event prediction AUROC | grasp 0.995 · place 1.000 · collision 0.968 · drop 0.976 |
| Counterfactual accuracy (actions *not* taken, executed from a snapshot) | 7.9 mm (vs 8.0 mm for chosen actions) from the true state |
| Uncertainty usefulness | Spearman ρ = 0.84 between ensemble disagreement and actual error |
| Planning latency | **167 ms mean / 346 ms p95** per decision, one CPU process |
| Training time (final ensemble, CPU) | 15.4 min (object-centric ×5), 2.1 min (flat MLP ×5) |

---

### 2. The simulated robot and test conditions

The arm is the **SO-ARM100** from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
(`trs_so_arm100`, licence in `assets/so_arm100/LICENSE`), mounted at the back of a 60 × 60 cm table. We added a grasp
site between the jaws, a wrist camera and a magenta calibration marker on the wrist. The robot sees the scene through
an **overhead RGB-D camera** (640 × 480, ~1.1 mm/pixel) with synthetic sensor noise; the other camera angles below are
for humans only.

Every scene is fully determined by `(seed, condition)` (`visor/sim/randomize.py`) and is checked to be kinematically
reachable before use.

| Condition | What changes |
|---|---|
| `standard` | random cube positions/yaws and bin order; nominal light, table and base |
| `layout` | any cube or bin anywhere in the reachable ring (14.5–25.5 cm from the base, ±78°) |
| `lighting` | random light direction, intensity 0.4–1.6×, colour tint, shadows on/off |
| `surface` | random table material: dark, light, checker, wood, noise, random colour |
| `base_relocation` | robot base moved ±4 cm in x/y and rotated ±15° — the robot is **not told** |
| `combined` | all of the above at once |

#### Every condition from six angles

The first tile in each grid is the robot's own overhead camera.

**Standard**
![standard](docs/images/condition_standard.png)

**Layout**
![layout](docs/images/condition_layout.png)

**Lighting**
![lighting](docs/images/condition_lighting.png)

**Surface**
![surface](docs/images/condition_surface.png)

**Base relocation**
![base relocation](docs/images/condition_base_relocation.png)

**Combined**
![combined](docs/images/condition_combined.png)

#### Overview: robot camera and oblique view per condition

![conditions overview](docs/images/conditions_overview.png)

#### 20 random scenes per condition (overhead camera)

| standard | layout |
|---|---|
| ![](docs/images/grid_standard.png) | ![](docs/images/grid_layout.png) |
| **lighting** | **surface** |
| ![](docs/images/grid_lighting.png) | ![](docs/images/grid_surface.png) |
| **base relocation** | **combined** |
| ![](docs/images/grid_base_relocation.png) | ![](docs/images/grid_combined.png) |

---

### 3. How it works

```
 overhead RGB-D ──► perception ──► state (robot, 3 cubes, 3 bins)
                                        │
            ┌───────────────────────────┘
            ▼
   candidate generator ──► ~80 action chunks (16 joint targets each)
            │
            ▼
   world-model ensemble (×5) ──► predicted state at +8 / +16 steps + P(grasp, place, collision, drop) + disagreement
            │
            ▼
   scorer ──► best chunk ──► safety filter ──► execute 8 of 16 steps (0.4 s) ──► observe again
                                                        │
                              surprise monitor: observed vs predicted +8 ──► above threshold? fresh look, half speed, replan
```

#### 3.1 Perception (no ground truth)

`visor/perception/state_estimator.py`. The depth image is back-projected to 3-D; cubes and bins are found with
rg-chromaticity colour masks plus height masks and connected components. Cube positions use the median of the top
face (robust to the 1.5 mm depth noise); yaw comes from a minimum-area rectangle. Bins are found as coloured rings at
the start of the episode.

- **Held cube:** if the gripper is commanded closed but blocked open, a cube is between the jaws. Its identity is kept
  while the jaw stays blocked, and its position comes from forward kinematics (the jaw hides it from the camera).
- **Occlusion memory:** a cube hidden under the arm keeps its last observed position.
- **Active perception:** if a cube stays unseen for 10 observations, or after a failed grasp, the arm folds out of view,
  looks again and returns. This rule is identical in every mode, including the baselines.

Measured over 30 scenes with sensor noise: 30/30 detections, cube error ~0.7–1.0 mm (max 1.8 mm), bins ~0.3 mm,
yaw ~0.5°.

![perception](docs/images/perception.png)

#### 3.2 Wiggle self-calibration

`visor/perception/wiggle_calib.py`. The robot never assumes where its own base is. At the start of every episode it
moves its wrist marker through 6 poses, detects the marker in the camera, and fits the base pose with a 2-D Kabsch
alignment between commanded (robot frame) and observed (camera frame) positions. Median error 0.8 mm / 0.06° on
relocated bases. Without it, all 5 relocated test scenes fail; with it, all 5 succeed.

![wiggle](docs/images/sequence_00.png)

#### 3.3 Action chunks and candidates

`visor/planning/candidates.py`, `visor/control/primitives.py`, `visor/control/ik.py`.

- An **action** is a chunk of 16 joint-position targets at 20 Hz (0.8 s); only the first 8 are executed before
  replanning.
- Chunks are built from motion templates — `reach`, `descend`, `grasp`, `lift`, `carry`, `place`, `release`, `look`,
  `home` — with random offsets (±1.5 cm), height changes, speeds and 90° yaw flips, solved with damped-least-squares IK
  for a top-down gripper.
- Proposals are **phase-relevant but not decisive**: for example `place` is only proposed while holding a cube near a
  bin, and `descend` only above a cube. *Which* cube, *which* bin, and *when* to grasp or release is decided by scoring
  predicted outcomes.
- Each decision: ~48 candidates + 2 perturbations of the previous plan + 2 rounds of cross-entropy-method refinement
  (16 each) ≈ **80 imagined futures**.

#### 3.4 Scoring

`visor/planning/scorer.py`:

```
score = 10·Δprogress + 1.0·P(grasp) + 1.5·P(place) − 3·P(collision) − 2·P(drop) − 20·ensemble_disagreement (+0.3 commitment)

progress(s) = Σ_cubes [ 2·sorted_i − 3·(1 − sorted_i)·‖cube_i − matching_bin_i‖ + 0.5·held_i·(1 − sorted_i) ]
              − 3·(nothing held)·‖gripper − nearest unsorted cube‖
```

`sorted_i` = predicted "in correct bin" probability (through a 0.3–0.8 confidence dead-zone) **×** whether the
*predicted position* lies inside the matching bin. The sorting order is never scripted; it emerges from which imagined
future scores best.

#### 3.5 Safety filter

`visor/control/safety.py`, applied to every single command: joint limits, joint speed ≤ 2 rad/s, fingertip ≥ 5 mm above
the table (except inside bins), workspace box, and a soft e-stop that holds the current pose when a command is unsafe.

#### 3.6 A full episode, step by step

The frozen planner sorting a standard scene (validation seed). Left: close-up; middle: the robot's overhead camera;
right: wrist camera.

| | |
|---|---|
| reach | ![](docs/images/sequence_01.png) |
| descend | ![](docs/images/sequence_02.png) |
| grasp | ![](docs/images/sequence_03.png) |
| carry | ![](docs/images/sequence_04.png) |
| place (red → red bin) | ![](docs/images/sequence_05.png) |
| place (blue → blue bin) | ![](docs/images/sequence_06.png) |
| release | ![](docs/images/sequence_07.png) |
| place (green → green bin) | ![](docs/images/sequence_08.png) |
| done: 3/3 sorted | ![](docs/images/sequence_09.png) |

#### 3.7 The dashboard

`visor/viz/dashboard.py` composes overhead camera + imagined trajectories (coloured by score, chosen = white), the wrist
camera, the top candidates with scores and confidence, plan latency, and the surprise meter.

| | |
|---|---|
| ![](docs/images/demo_dashboard_0.png) | ![](docs/images/demo_dashboard_1.png) |

---

### 4. The world model

Two architectures were trained with the same data, targets and loss; the planner uses the one that won on
**validation** data.

#### Object-centric transformer (used by the robot) — `visor/models/object_centric.py`

- **Tokens:** 1 robot token (joints + gripper position), 1 action token (the 16×6 chunk as deltas from the current
  joints), 3 cube tokens (shared encoder; position, held, in-correct-bin, vector to its matching bin, position relative to
  the gripper), 3 bin tokens (shared encoder).
- **Cube tokens carry no colour.** Colour only enters through "where is my matching bin", so the same learned physics
  applies to every cube and every ordering.
- 2 transformer layers, 4 heads, width 96, pre-norm; per-cube decoder, robot decoder, global event head.
- **Predicts:** change in every cube position at +8 and +16 steps, held and in-correct-bin probabilities, robot state,
  and 4 event probabilities in the window — grasp success, place success, collision, drop.
- 287,360 parameters per member; **ensemble of 5**.

#### Flat MLP (comparison) — `visor/models/flat_mlp.py`

The whole state + action as one vector → 3 × 256 hidden layers (LayerNorm, SiLU) → the same outputs.
184,372 parameters per member; ensemble of 5.

#### Ensemble and uncertainty — `visor/models/ensemble.py`

Each member is trained with a different seed on a bootstrap resample of the training data. The planner runs every
candidate through all 5 members; the spread of their predicted cube positions (+ event-probability variance) is the
uncertainty that the scorer penalises. Longer horizons (+32) are predicted by chaining two 16-step predictions.

---

### 5. Training data and training

#### Data — all from our own simulation

| Source | Episodes | How |
|---|---|---|
| Scripted expert | 300 | Rule-based controller (acting on the simulator's true state — it is the stand-in for a human teleoperator) across all 6 conditions; **95.3 %** success; failures deliberately injected in **18 %** of grasp attempts (offset grasp, early close, drop) and **15 %** random exploration chunks, so the model sees what failure looks like. Collected in 878 s with 10 workers. |
| On-policy (DAgger-style) | 120 | The world-model planner itself (20 % random choices) on fresh scenes; its own experience recorded in the same format, so the model learns the states its planner actually visits. 1,044 s. |

A training example = state at time *t* + the next 16 joint commands → state at *t*+8 and *t*+16 + events in the window.
**82,591 training / 17,603 validation windows.**

**Split by whole episode / scene configuration** (stratified by condition, separately per source, verified that no
scene configuration appears in two splits): 293 train · 63 validation · 64 test episodes.

#### Training — `visor/train/train_wm.py`, `scripts/train.py`

- Loss: mean-squared error on normalised position/joint deltas + BCE on held / in-bin flags + positive-weighted BCE on events
  (rare drops and collisions weighted up; the weighting is undone at inference so probabilities stay calibrated).
- Adam, lr 1e-3, batch 512, input noise σ = 4 mm (robustness to perception error), early stopping on validation loss
  (patience 10), at most 3.5 min per member.
- PyTorch on CPU: **15.4 min** for the 5-member object-centric ensemble, **2.1 min** for the flat MLP. (Round 0 on expert
  data only took ~30 min — over our 20-minute target — hence the per-member cap.)

![training curves](docs/images/training_curves.png)

---

### 6. World-model evaluation (held-out test episodes)

`results/world_model_eval.json`. Error = distance between predicted and true cube position, for cubes that actually
moved (more than 5 mm) in the window.

| Model | Params / member | +8 steps | +16 steps | +32 steps (chained) | AUROC grasp / place / collision / drop | Uncertainty–error ρ |
|---|---|---|---|---|---|---|
| **Object-centric** (chosen) | 287,360 | **5.6 mm** | **7.8 mm** | **11.1 mm** | 0.995 / 1.000 / 0.968 / 0.976 | 0.84 |
| Flat MLP | 184,372 | 7.3 mm | 10.4 mm | 15.4 mm | 0.992 / 0.998 / 0.932 / 0.962 | 0.88 |
| Baseline: nothing moves | – | 41.8 mm | 61.8 mm | 82.3 mm | – | – |
| Baseline: held cube follows the gripper (FK) | – | 16.3 mm | 26.4 mm | 62.5 mm | – | – |

Held-flag accuracy at +16: 99.1 %; in-correct-bin accuracy: 99.9 %.
Per condition (object-centric, +16): standard 6.9 · lighting 7.3 · surface 7.6 · layout 8.3 · combined 9.0 · base
relocation 9.3 mm. Per source: expert episodes 6.9 mm, on-policy episodes 9.6 mm (harder states).

| Error vs horizon | Uncertainty vs actual error |
|---|---|
| ![](docs/images/prediction_error_vs_horizon.png) | ![](docs/images/uncertainty_vs_error.png) |

---

### 7. Future-prediction evidence: right and wrong

`scripts/prediction_evidence.py` → `results/prediction_evidence.json`. At 188 planning decisions in 6 validation-seed
scenes we **snapshotted the simulator and actually executed several of the candidates the planner imagined** — the
chosen one and the best alternative of each other kind (724 executions) — and compared each with its prediction.

| Candidates | n | Moving-cube error from the **true** state | from the **perceived** state | Place events caught |
|---|---|---|---|---|
| chosen | 188 | 8.0 mm | 14.7 mm | 16 / 17 |
| counterfactual (never executed in the episode) | 536 | **7.9 mm** | 18.2 mm | 12 / 18 |

**What this shows:** given the true state, the model is as accurate for actions it never took as for the ones it took
(and as on the test set). End-to-end, the error roughly doubles — the biggest error source is **perception**
(occluded cubes remembered at stale positions; a jaw blocked by a bin wall read as holding a cube), not the dynamics
model. Rare accidental events of non-chosen actions are mostly missed (accidental grasps 1/11, drops 0/7).

**Correct:** four different futures from the same state, all predicted within 4–8 mm; the chosen `place` was predicted
P(place) = 1.00 and happened.
![correct prediction](docs/images/prediction_evidence_correct.png)

**Incorrect:** the worst miss. Perception believed the blue cube was held (the jaw was blocked by the green bin wall);
the model predicted it would travel with the gripper; in reality it stayed put — a 198 mm miss caused by a wrong input
state.
![incorrect prediction](docs/images/prediction_evidence_incorrect.png)

---

### 8. Closed-loop evaluation: 25 generalization trials

`scripts/evaluate.py` → `results/eval_trials.csv`, `results/summary.json`. Frozen checkpoint, fresh test seeds, max 120
decisions per episode.

| Condition | Trials | Full success | Cubes correct | Avg. sim time | Retries | Safety holds | Surprises |
|---|---|---|---|---|---|---|---|
| standard | 5 | **5/5** | 100 % | 33.7 s | 2.0 | 2.4 | 11.2 |
| layout | 5 | 4/5 | 80 % | 49.1 s | 2.4 | 2.2 | 16.8 |
| lighting | 5 | 4/5 | 93 % | 38.2 s | 1.8 | 3.2 | 11.8 |
| surface | 5 | 3/5 | 80 % | 52.9 s | 2.8 | 4.8 | 19.4 |
| base relocation | 3 | **3/3** | 100 % | 32.4 s | 2.0 | 3.0 | 9.0 |
| combined | 2 | 1/2 | 67 % | 58.4 s | 2.5 | 2.5 | 21.0 |
| **total** | **25** | **20/25 (80 %)** | 89 % | | | | |

"Safety holds" counts commands the safety filter refused (e-stop holding the pose for that step), e.g. a fingertip
that would have gone below the table; the episode continues after replanning.

<details>
<summary>All 25 trials</summary>

| # | condition | seed | success | cubes | sim time s | retries | safety holds | surprises | look-again | calib error mm |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | standard | 900000 | ✅ | 3/3 | 27.6 | 2 | 1 | 10 | 0 | 0.57 |
| 1 | standard | 900001 | ✅ | 3/3 | 27.6 | 0 | 3 | 6 | 1 | 0.49 |
| 2 | standard | 900002 | ✅ | 3/3 | 38.8 | 4 | 3 | 13 | 3 | 0.60 |
| 3 | standard | 900003 | ✅ | 3/3 | 35.6 | 1 | 3 | 10 | 2 | 0.52 |
| 4 | standard | 900004 | ✅ | 3/3 | 38.8 | 3 | 2 | 17 | 2 | 0.56 |
| 5 | layout | 901000 | ✅ | 3/3 | 42.4 | 2 | 2 | 18 | 2 | 0.53 |
| 6 | layout | 901001 | ❌ | 0/3 | 71.6 | 1 | 0 | 32 | 7 | 0.55 |
| 7 | layout | 901002 | ✅ | 3/3 | 28.8 | 1 | 0 | 9 | 1 | 0.52 |
| 8 | layout | 901003 | ✅ | 3/3 | 34.4 | 3 | 2 | 12 | 2 | 0.57 |
| 9 | layout | 901004 | ✅ | 3/3 | 68.4 | 5 | 7 | 13 | 7 | 0.43 |
| 10 | lighting | 902000 | ✅ | 3/3 | 65.2 | 5 | 3 | 17 | 7 | 0.71 |
| 11 | lighting | 902001 | ✅ | 3/3 | 34.8 | 1 | 3 | 12 | 2 | 0.55 |
| 12 | lighting | 902002 | ❌ | 2/3 | 30.0 | 1 | 2 | 11 | 1 | 0.40 |
| 13 | lighting | 902003 | ✅ | 3/3 | 33.2 | 1 | 4 | 11 | 2 | 0.43 |
| 14 | lighting | 902004 | ✅ | 3/3 | 28.0 | 1 | 4 | 8 | 1 | 0.49 |
| 15 | surface | 903000 | ❌ | 2/3 | 73.6 | 1 | 3 | 33 | 8 | 0.49 |
| 16 | surface | 903001 | ✅ | 3/3 | 32.8 | 3 | 3 | 12 | 2 | 0.50 |
| 17 | surface | 903002 | ✅ | 3/3 | 28.4 | 2 | 2 | 11 | 1 | 0.47 |
| 18 | surface | 903003 | ✅ | 3/3 | 62.0 | 5 | 9 | 20 | 5 | 0.51 |
| 19 | surface | 903004 | ❌ | 1/3 | 67.6 | 3 | 7 | 21 | 5 | 0.47 |
| 20 | base relocation | 904000 | ✅ | 3/3 | 28.0 | 1 | 2 | 10 | 1 | 0.26 |
| 21 | base relocation | 904001 | ✅ | 3/3 | 38.0 | 4 | 3 | 11 | 2 | 0.90 |
| 22 | base relocation | 904002 | ✅ | 3/3 | 31.2 | 1 | 4 | 6 | 2 | 1.17 |
| 23 | combined | 905000 | ✅ | 3/3 | 37.2 | 3 | 1 | 13 | 2 | 1.06 |
| 24 | combined | 905001 | ❌ | 1/3 | 79.6 | 2 | 4 | 29 | 11 | 1.38 |

</details>

#### Failure analysis

| Trial | Sorted | What went wrong |
|---|---|---|
| layout 901001 | 0/3 | reach / re-plan loop (reach ×60, perturb ×24) without committing to a descend; 7 look-again actions |
| lighting 902002 | 2/3 | perception judged all three cubes sorted after 46 decisions and the episode ended, but the green cube was resting on its bin's rim (3.7 cm high), not inside |
| surface 903000 | 2/3 | repeated `look` actions (×69): a cube not found reliably on this table texture |
| surface 903004 | 1/3 | reach/descend loops near a bin wall, 7 safety holds |
| combined 905001 | 1/3 | reach/descend/perturb loops, 11 look-again actions (occlusion + relocated base + new layout) |

Common thread: hover/re-grasp loops in crowded or near-wall configurations and perception trouble (unusual surfaces,
a cube on a bin rim counted as sorted) — states that are rare in the training data.

---

### 9. Ablation: world model vs prediction disabled

10 paired scenes (same seed, same perception, same candidate generator and number of candidates, same safety filter and
active-perception rule). The baseline picks a random candidate instead of the world-model-scored best.

| Pair | Condition | World model | Prediction disabled |
|---|---|---|---|
| 0 | standard | 3/3 | 0/3 |
| 1 | layout | 3/3 | 0/3 |
| 2 | lighting | 3/3 | 0/3 |
| 3 | surface | 3/3 | 0/3 |
| 4 | base relocation | 1/3 | 0/3 |
| 5 | combined | 3/3 | 0/3 |
| 6 | standard | 3/3 | 0/3 |
| 7 | layout | 3/3 | 0/3 |
| 8 | lighting | 3/3 | 0/3 |
| 9 | combined | 3/3 | 0/3 |
| **total** | | **28/30, 9/10 full** | **0/30, 0/10 full** |

Mean difference **+2.8 cubes per scene** (bootstrap 95 % CI [+2.4, +3.0]); world model better in 10/10 pairs; two-sided
sign test p = 0.002.

**Extra comparisons on the same scenes**

| Run | Full success | Cubes | Avg. sim time |
|---|---|---|---|
| World model (object-centric) | 9/10 | 93 % | 43.9 s |
| Prediction disabled (random candidate) | 0/10 | 0 % | 60.2 s |
| Scripted rule-based controller, same perception | 9/10 | 97 % | 39.5 s |
| World model = flat MLP | 6/10 | 67 % | 57.6 s |
| Relocated base, **no** calibration (5 scenes) | 0/5 | 0 % | 63.8 s |
| Relocated base, with calibration (same 5) | 5/5 | 100 % | 36.6 s |

**Caveat, stated plainly:** a random choice among candidates is a weak baseline. A hand-written controller that uses
the same perception performs as well as the world-model planner on these scenes. The world model's contribution is that
it reaches that level **without hand-coded rules** for retries, recovery and ordering — those emerge from predicted
outcomes — and it makes a large difference versus prediction-free action selection. The object-centric architecture
also clearly beats the flat MLP in closed loop (9/10 vs 6/10).

---

### 10. Surprise-driven replanning

After every executed half-chunk VISOR compares what it now observes with what it predicted 8 steps earlier (max cube
error + 3 cm × held mismatch). The threshold is the **95th percentile of that error on validation episodes: 12.3 mm**
(median 3.6 mm, 8,581 windows; `results/surprise_threshold.json`). Above it the robot takes a fresh look, executes the
next two chunks at half speed and replans from the new observation.

In the surprise demo a cube is pushed 4.5 cm away just as the gripper descends onto it. The surprise meter spikes, the
banner appears, and the robot re-targets the cube and still sorts all three.

<p align="center">
  <img src="docs/images/demo_surprise.gif" width="720" alt="surprise demo">
</p>

| early in the episode | surprise detected → slow down, re-observe, replan | later in the episode |
|---|---|---|
| ![](docs/images/demo_surprise_0.png) | ![](docs/images/demo_surprise_1.png) | ![](docs/images/demo_surprise_2.png) |

---

### 11. Logging

`visor/logging/jsonl_logger.py` writes one JSON line per decision to `logs/<run_id>/episode_<n>.jsonl`, plus an episode
summary line. Each record contains: episode and scene-configuration id, condition, **checkpoint hash**, mode, step, sim
time, timestamp, the **observed state**, **every candidate** with its parameters, score, predicted progress, event
probabilities and uncertainty, the **chosen** candidate, the **predicted** state, the **executed** joint targets, the
**actual** state afterwards, the **prediction error**, surprise flag, planning latency, safety events and retries.

A real record (test trial 25, step 2, trimmed): the planner chose `grasp`, predicting the red cube held with probability
0.93 — it was, and the +8 prediction was off by 0.6 mm.

```json
{"episode_id": 25, "condition": "standard", "checkpoint_id": "776b04208756dd96", "mode": "full", "step": 2, "sim_time": 10.0,
 "observed_state": {"cube_pos": [[-0.103, -0.132, 0.013], [0.085, -0.176, 0.013], [-0.015, -0.145, 0.013]],
                    "held": [false, false, false], "visible": [false, true, true], "sorted": [false, false, false]},
 "candidates": [{"id": 0, "kind": "reach", "cube": 0, "score": -1.05, "P_grasp": 0.0005, "P_collision": 0.003, "uncertainty": 0.0014},
                {"id": 1, "kind": "reach", "cube": 1, "score": -1.66, "P_grasp": 0.0015, "P_collision": 0.049, "uncertainty": 0.0052},
                "... 78 more"],
 "chosen": {"id": 3, "kind": "grasp"},
 "predicted_state_summary": {"held_16": [0.929, 0.000, 0.001], "gripper_16": [-0.102, -0.131, 0.019]},
 "actual_state_after": {"held": [true, false, false], "sorted": [false, false, false]},
 "prediction_error": 0.00064, "surprise_flag": false, "latency_ms": 689.7, "safety_events": [], "retries": 0}
```

---

### 12. Development history: what failed and how it was fixed

The full list is in [`DECISIONS.md`](DECISIONS.md). The important ones:

| Problem observed | Fix |
|---|---|
| Top-down grasps infeasible near/far from the base (measured with an IK sweep) | Objects sampled only inside the reachable ring (14.5–25.5 cm) |
| Home pose occluded the centre bin from the camera | Upright "park" pose for observation |
| Noisy depth biased cube height by +4 mm | Median / percentile statistics of the top face |
| Carried cubes slipped (carry used the measured jaw angle as command) | Jaw commands snapped to open / closed |
| Collision probability over-estimated (0.64 for a safe descend, verified by executing it) | Undo the positive-class weighting of event logits at inference |
| Planner "hallucinated" progress from small flag probabilities | Confidence dead-zone on predicted flags |
| Planner thrashed between targets | Phase-relevant candidates + small commitment bonus |
| Planner acted on stale cube memory | Active-perception rule (applies to every mode) |
| Planner drives the arm into states the expert never visits | **DAgger-style round:** 120 on-policy episodes, retrain |
| Red cube placed in the green bin on the way past (validation seed 850100) | Count a cube as sorted only if its **predicted position** is also inside its matching bin |
| Off-bin releases and no-op descends stalled the planner | Release only near a bin; descend only above grasp height |
| Held-cube identity swapped when carrying one cube over another | Keep the held identity while the jaw stays blocked |
| Planning took 317 ms per decision (IK dominated) | IK warm-starts from the nearest recent solution → 167 ms |

Validation success over these fixes (14 validation scenes, seeds 850000+): **6/14 → 7/14 (on-policy round) → 11/14 →
13/14**. Tuning stopped there to avoid over-fitting the validation set; the test set gives 20/25.

---

### 13. Limitations

- **Simulation only.** No LeRobot leader/follower hardware was used; the scripted expert stands in for teleoperation.
- The world model works in **object-state space** (positions and flags from perception), not raw pixels.
- **Perception is the largest closed-loop error source:** occluded cubes are remembered at stale positions, and a jaw
  blocked by a bin wall can be mistaken for a held cube.
- Uniformly coloured cubes; top-down grasps only, inside the arm's 14–26 cm reachable ring.
- Rare events of untried actions (accidental grasps, drops) are poorly predicted.
- **The world-model planner matches, but does not beat, a hand-written controller** on our test scenes.
- Evaluation episodes ran 10 in parallel on one machine, so latencies in the evaluation tables (~500–750 ms) are higher
  than single-process latency (167 ms).

---

### 14. Path to hardware

1. Same SO-ARM100 follower + overhead RGB-D camera (e.g. Intel RealSense D405/D435); camera intrinsics/extrinsics
   replace the simulated ones. The wrist marker enables the same self-calibration.
2. Collect demonstrations with the **LeRobot leader arm** in the same state/action format (16-step joint-target
   chunks), including deliberate failures.
3. Pre-train the world model in simulation, fine-tune on ~1 h of real data; re-fit the surprise threshold on real
   validation episodes.
4. Perception, planner, safety filter and logging carry over unchanged.

---

### 15. Installation and usage

Requires Python 3.12. CPU is enough (no GPU needed).

```bash
python -m venv .venv
.venv\Scripts\activate              # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt     # if pip picks a CUDA torch build, use --index-url https://download.pytorch.org/whl/cpu
```

**One command:**

```bash
python scripts/launch_all.py            # opens outputs/report.html and the live MuJoCo viewer
python scripts/launch_all.py --rebuild  # reruns the whole pipeline first (~2-3 h on CPU)
```

On Windows you can double-click `scripts\launch_all.bat`. On macOS the viewer needs `mjpython scripts/run_demo.py --viewer`.

**Step by step:**

| Step | Command | Output |
|---|---|---|
| Render random scenes | `python scripts/render_scenes.py` | `outputs/scenes/` |
| Tests: grasp, IK corners, calibration | `python tests/grasp_test.py` · `tests/corners_test.py` · `tests/calib_test.py` | pass/fail printout |
| Expert demonstrations | `python scripts/collect_data.py` | `data/episodes/` |
| Train both world models | `python -u scripts/train.py` | `checkpoints/`, `results/world_model_eval.json`, plots |
| On-policy round, then retrain | `python -u scripts/collect_onpolicy.py --n 120`, then `scripts/train.py` again | `data/episodes_onpolicy/` |
| Surprise threshold | `python scripts/calibrate_surprise.py` | `results/surprise_threshold.json` |
| Validation runs (for tuning) | `python scripts/evaluate.py --val` | `results/val_run_*.json` |
| **Frozen test evaluation** | `python scripts/evaluate.py` | `results/eval_trials.csv`, `ablation.csv`, `summary.json`, `freeze.json` |
| Prediction evidence | `python scripts/prediction_evidence.py` | `results/prediction_evidence*.json`, figures |
| Demo videos | `python scripts/run_demo.py --condition combined --seed 870101` · `python scripts/run_demo.py --perturb --seed 870200 --out outputs/demo_surprise.mp4` | `outputs/*.mp4` |
| Live viewer | `python scripts/run_demo.py --viewer` | interactive window |
| Report | `python scripts/make_report.py` | `outputs/report.html` |
| README images | `python scripts/make_readme_images.py` | `docs/images/` |

Every parameter (simulation, control, data, model, planner weights, evaluation counts) is in [`config.yaml`](config.yaml).

---

### 16. Repository layout

```
config.yaml                  all parameters
assets/                      MJCF scene + SO-ARM100 (MuJoCo Menagerie, with grasp site, wrist camera, marker)
visor/sim/                   scene, randomization (6 conditions)
visor/control/               IK (damped least squares, warm starts), action-chunk primitives, safety filter
visor/perception/            RGB-D state estimator, wiggle self-calibration
visor/data/                  scripted expert, data collection, on-policy recorder, dataset and splits
visor/models/                flat MLP, object-centric transformer, ensemble
visor/train/                 training loop
visor/planning/              candidates, scorer, MPC agent (surprise monitor, active perception)
visor/eval/                  world-model metrics, parallel episode runner
visor/viz/                   dashboard video, imagination overlay, viewer geometry
visor/logging/               JSONL logger
scripts/                     entry points (table above)
tests/                       grasp, IK-corner and calibration tests
results/                     all measured numbers (JSON / CSV) and plots
checkpoints/frozen/          the frozen evaluation checkpoints
docs/images/                 images used in this README
```

Other documents: [`DECISIONS.md`](DECISIONS.md) (every judgement call and why) · [`PROGRESS.md`](PROGRESS.md) ·
[`FINAL_SUMMARY.md`](FINAL_SUMMARY.md) · `PITCH_NOTES.md` · `outputs/report.html` (self-contained HTML report).

---

### 17. Reproducibility and honesty rules

- **Seeds:** training data 1000+ (expert) and 200000+ (on-policy); validation 850000+; prediction evidence and README
  images 870000+; **test 900000+, used only once, after freezing**.
- The checkpoint (sha256 `776b04208756dd96`) and git commit were recorded in `results/freeze.json` before the test run;
  no training, new demonstrations or tuning happened after it.
- Architecture selection and every planner fix used validation data only.
- No success is hard-coded and the planner never reads simulator ground truth; ground truth is used only to label
  training data, to score episodes and in the prediction-evidence analysis.
- If a number is not in `results/`, it was not measured.
