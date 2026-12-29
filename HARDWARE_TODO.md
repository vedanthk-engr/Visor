# HARDWARE_TODO: everything that can only be verified on the physical SO-101

**v5: follow [`docs/FINALE_RUNBOOK.md`](docs/FINALE_RUNBOOK.md) for the order of work** (Mission Control → Hardware → Bring-up wizard
runs the same steps). The sections below explain each step and its pass limit. What only the real rig can tell us:

| Open question | How to answer it | If it fails |
|---|---|---|
| Does the exclusion zone see real hands, and stay quiet without them? | one sorted episode without hands (0 holds), then ten reaches with the arm parked and torque off | `safety.zone` thresholds; keep people behind the tape |
| Do the stop devices cut torque? | press each one once in shadow mode, then once at slow speed | do not run at normal speed until each works |
| Is the force supervisor quiet at rest? | `preflight.py --force-calibrate` | leave it off (the default) |
| Does the wrist picture help on real pictures? | 10 practice trials per mode, seeds 1300000+ | score with `overhead_only` |
| Is the pause between moves about as on Mock? | `judge_mode.py` scoreboard, pause column | not a safety matter; report the measured value |
| Does real data improve the model? | `quick_finetune_real.py` decides on held-out real episodes and rolls back by itself | keep the base model |
| Is the lock-step twin in step? | Twin page, divergence panel below 5° | re-run `hw_calibrate.py joints` |

**Rehearsed on Mock with v3 (2026-12-16):** shadow, then 3 of 3 slow episodes (which unlocked normal speed), then 3 of 3 at
normal speed. 20 practice episodes, 15 fully sorted with failures injected on purpose. Fine-tuning ran. The 10-trial
protocol run gave 9 of 10 scenes, 29 of 30 cubes. Files: `results/v3/real/`, `results/v3/real_eval/`.

Everything below was built and run end to end against **Mock hardware** (`--backend mock`: a hidden MuJoCo world
with randomized sim-to-real gaps: encoder offsets, backlash, latency, friction, mass, camera pose and focal error,
lighting). The real-arm path is the same code with `--backend real`. Nothing in this file has been run on the
physical arm yet. Each step has a command and a pass/fail number. Stop at the first failure.

Safety rules that apply to every step: only `scripts/run_real.py`, `scripts/collect_real.py`,
`scripts/hw_calibrate.py --real` and `scripts/eval_real.py` talk to the motors. Each one needs a typed confirmation
and routes every command through `RealSafety`. The real-arm path never runs from tests, training or evaluation.
Keep the power switch within reach. Nobody's hands go in the workspace while torque is on.

## 0. Prerequisites
- [ ] SO-101 follower assembled, servos ID'd 1–6 and configured with LeRobot's `lerobot-setup-motors`. Set the
      port in `config.yaml → hw.port` (default `COM3`). Mission Control recognises the servo board on any port; the Hardware page overrules it.
- [ ] LeRobot calibration file for `hw.robot_id` (`visor_so101`) exists (`lerobot-calibrate --robot.type=so101_follower`).
      VISOR's joint map (`visor/hw/joint_map.py`) converts LeRobot degrees and range to twin radians.
- [ ] **Overhead webcam** (Logitech C270 class, 55° diagonal view) about 0.78 m above the table, straight down, centred on
      the work area, rigid. It sees about 71 × 40 cm from there.
- [ ] **Wrist webcam** (innomaker U20CAM-720P) on the official one-piece SO-101 wrist mount, cable with slack for a full
      wrist turn. Needed for `overhead_wrist` only.
- [ ] Plug the two webcams into ports of different USB controllers. Run `python scripts/hw_cameras.py`: it shows a picture of
      each camera, saves which is which and locks exposure and white balance (`calib/cameras.yaml`). Then run
      `python scripts/hw_cameras.py --check`. Pass: both cameras at 28 pictures per second or more for 10 s.
- [ ] Printables from `docs/print/` printed at **100 % scale**. Check the 10 cm ruler on each sheet with a caliper
      (±0.5 mm). Glue the boards to something flat.
- [ ] Wrist marker: 20 mm magenta disc on the printed clip (`assets/calib/wrist_marker_clip.stl`), on the wrist
      as in the twin.
- [ ] Cubes are 25 mm and red/green/blue. Bins are 8 × 8 cm inner, with 3 cm walls in the matching colours.

> **Base pose on moving runs:** `run_real.py --real` and `collect_real.py` wiggle-calibrate the base at the start of
> every episode (`calib: wiggle` in the results). `calib/base_pose.json` is used only in `--shadow`. On Mock, the
> stored pose combined with unapplied joint encoder offsets caused failed grasps (DECISIONS.md, Stage 11). If
> `hw_calibrate.py joints` reports offsets > 1°, re-zero the LeRobot calibration before step 4.

## 1. First power-on (torque OFF)
| step | command | pass |
|---|---|---|
| read test | `python scripts/run_real.py --shadow --backend real` (type SHADOW) | joints read at ≥ 15 Hz, no comm errors, positions change smoothly when the arm is moved by hand |
| joint-map sign check | in shadow mode, move each joint by hand and watch the twin in Mission Control (`--app`) | every twin joint moves in the same direction as the real one, within ~5° |
| temperature/voltage | same run | voltage 11.5–12.6 V, temperature < 45 °C |

## 2. Camera and table calibration (arm stays still)
| step | command | pass |
|---|---|---|
| intrinsics | `python scripts/hw_calibrate.py intrinsics --real` (show the checkerboard at 15 poses) | reprojection RMS < 0.8 px |
| table | `python scripts/hw_calibrate.py table --real` (ArUco board at the table origin) | reprojection mean < 1.5 px; table points < 2 mm (Mock: 0.9–1.2 mm) |
| colours | `python scripts/hw_calibrate.py colors --real` | every cube and bin detected; hue windows written to `calib/colors.yaml` |

| wrist focus, lens, tilt (`overhead_wrist` only) | `python scripts/hw_calibrate.py wrist --real` | sharpness passes at 8 to 15 cm (turn the M12 lens until it does); lens RMS < 0.8 px; tilt fit RMS < 1.5 mm |

**Which mode?** Every command below takes `--camera-mode overhead_wrist` (default) or `--camera-mode overhead_only`. With two
cameras the program checks the wrist stream before the arm may move. If the stream is dead, slow, frozen or black, it stops and
names the one-camera command. If the wrist camera fails during an episode, VISOR finishes it with the overhead camera.
Wrist pictures from the real camera have never been tested. If "held" or the offset looks wrong in the app, label about 100
pictures: `python scripts/label_real.py --capture 100`, then `python scripts/label_real.py`, then
`python scripts/train_wrist.py real` and `train`.

## 3. Single-joint moves, base and joint check (arm MOVES, slow)
| step | command | pass |
|---|---|---|
| base | `python scripts/hw_calibrate.py base --real` (type MOVE) | marker FK-vs-camera RMS < 4 mm (Mock: 0.5–0.9 mm) |
| joints check | `python scripts/hw_calibrate.py joints --real` | RMS < 5 mm, every pose < 10 mm. If not, redo the LeRobot calibration; the offsets are not identifiable from markers (see DECISIONS) |
| safety | during the moves: `[safety]` lines | no `geofence`/`load_hold`/`temperature_stop`; clamps are info level only |

## 4. Shadow, then slow, then normal
| step | command | pass |
|---|---|---|
| shadow | `python scripts/run_real.py --shadow --app` | all 3 cubes and bins detected in the overlay; planned twin motion is sensible; decision latency < 400 ms |
| slow ×3 | `python scripts/run_real.py --real --slow --episodes 3 --app` | 3 **consecutive clean** episodes (3/3 cubes, no e-stop or hard safety stop) → `calib/unlock.json` says `unlocked: true` |
| normal | `python scripts/run_real.py --real --episodes 3 --app` | refused before unlock (verified on Mock); after unlock ≥ 2/3 episodes sort all cubes |

E-stop: the space bar in Mission Control, Ctrl-C in the terminal, or the power switch. Each one ends in
`safety.stop(torque_off=True)`.

## 5. Real data collection
- [ ] `python scripts/collect_real.py --n 60` (alternates the scripted expert with 18 % failure injection and the
      planner with 20 % exploration). The operator re-lays each scene from `docs/print/layout_templates.pdf`
      (manual reset). Every 10 episodes, follow the prompt to change lighting, surface or base (after a base move,
      re-run step 3 "base").
- [ ] Pass: ≥ 60 episodes in `data/real/episodes`; no hard safety stops; ≥ 30 % full sorts (the expert ones).
- [ ] Self-reset (`--self_reset`) is **experimental**. In simulation it emptied the bins in 7 of 10 scenes
      (`results/v3/self_reset.json`), which is not enough to leave the arm alone. Manual reset is the default.

## 6. Real fine-tuning
- [ ] `python scripts/finetune_v3.py --data data/real/episodes --tag real` compares the simulation model, a 1:1
      fine-tune and a learned correction. It chooses on validation episodes and reports the error on separate test
      episodes (`results/v3/real/finetune_real.json`). The simulation model is never overwritten.
- [ ] Pass: the chosen variant's real-validation H16 moving-cube error is below sim-only's. Better predictions
      are not enough: on Mock the fine-tuned model predicted better (33.6 against 36.4 mm) but sorted 7 of 10 scenes
      against 9 of 10. Compare both with `eval_real.py --ckpt` before you copy one to `checkpoints/v3/default.pt`.

## 7. Real evaluation (see docs/REAL_EVAL_PROTOCOL.md)
- [ ] Decide the camera mode before the first trial, or run both modes on the same seeds.
- [ ] Unplug test, once per session with the arm in slow mode: pull the wrist camera's plug during an episode. Pass: the app
      shows the orange notice within a second and the arm keeps working.
- [ ] `python scripts/eval_real.py`: 25 generalization + 10 paired ablation + no-recalibration trials from the
      printed templates (seeds 940100+, 940300+ and 940500+). No human help during a trial.
- [ ] Report cube accuracy, full success, time, retries, safety holds, surprises, stalls and latency, alongside the
      sim numbers.

## 8. Things that differ on hardware and need a look
- Gripper load signal: the touch classifier (upgrade A) was trained on sim actuator forces with a Mock-matched
  noise model. Check its confusion on 10 real grasps (hand-labelled), and retrain with `scripts/train_touch.py` on
  real episodes if bin-wall vs cube recall < 85 %.
- Latency: real USB camera exposure plus 1 Mbps servo bus. Measure `robot_state` age in Mission Control's
  performance panel (target < 60 ms).
- Lighting: colour windows are per rig. Re-run `hw_calibrate.py colors` after any lighting change.
