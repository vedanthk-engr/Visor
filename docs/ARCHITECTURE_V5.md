# V.I.S.O.R. v5 architecture

For engineers who want to change the code. v5 keeps the v4 core: two camera modes, a learned world model, planning by imagined outcomes. [`ARCHITECTURE_V4.md`](ARCHITECTURE_V4.md) describes that core, its processes and one decision step by step. This page covers what v5 adds around it for the finale.

## What v5 adds

| Area | Files | What it does |
|---|---|---|
| Finale trials | `visor/finale/`, `scripts/judge_mode.py` | Scenes from fixed seeds, printed placement sheets, camera-checked placement, crash-safe trial runner, live scoreboard |
| Physical safety | `visor/safety/` | Stop devices, exclusion zone, force supervisor, speed profiles; all act through `RealSafety` |
| Real data | `visor/realdata/`, `scripts/realdata_collect.py`, `scripts/quick_finetune_real.py`, `scripts/freeze_real.py` | Record on the rig, label, fine-tune in minutes, accept only if better, freeze |
| Bring-up | `visor/hw/preflight.py`, `scripts/preflight.py`, wizard in the app | Checks before every run, each failure with the fix |
| Smoother motion | `StreamHardwareBackend` in `visor/hw/backend.py` | Looks and plans while the last 100 ms of a move still run |
| Twin divergence | `visor/hw/twin.py` | An ideal simulated arm replays every command; a large difference counts as a surprise |
| Explanation | `scripts/whatif.py`, `scripts/uncertainty_map.py`, Theatre | Re-simulates the options that were not chosen; shows where the model is unsure; audience display |
| Evidence | `scripts/make_report_v5.py`, `scripts/make_scorecards.py`, `scripts/check_ps_compliance.py` | Report, one page per trial, compliance table, all built from result files |

## Path of one command to the arm

```
VisorAgent ──▶ planner safety filter ──▶ StreamHardwareBackend ──▶ HardwareBackend ──▶ RealSafety ──▶ servos
   ▲            (workspace, bins)         (last 100 ms queued)       │                    ▲
   │                                                                 ├─▶ TwinShadow       │ hold / torque off
   └── pictures, joints ◀── cameras, encoders ◀─────────────────────┴─▶ SafetyGuard ─────┘
                                                                        zone, stop devices, force, profile
```

- Only `RealSafety` talks to the servos. The app and the terminal can stop the arm at any time.
- Two kinds of interruption exist. A *hold* keeps the pose and can be released. A *stop* cuts torque and needs a new start.
- During a hold the agent waits for up to `upgrades.hold_wait_s` and then starts again from a fresh look. It does not use up planning steps on moves that nobody executes.
- A confirmation from the app or terminal is only a request. The control loop carries it out at its next picture, so one thread alone uses the servo bus.

## Live view during trials

`visor/finale/liveview.py` passes the telemetry of the running trial to the app. It is wrapped: the first display error switches it off for that trial, and the
trial goes on. Do not call anything in the app from the trial runner without this wrapper.

## Exclusion zone

`visor/safety/zone.py` compares each overhead picture with a learnt background. It ignores the area where the arm must be, computed from the joint angles. Three details matter if you change it:

1. The arm's place in the picture depends on the calibrated base pose. `VisorAgent.reset` passes it on after the base calibration; until then the ignored area is wider.
2. The parked arm's shadow is part of the background. A pixel that gets brighter and has the table's colour means the table was uncovered, so it is not an intruder.
   On the real (wooden) table also: a margin around the arm that grows with height and ignores only what looks like the arm; anything lighter than the table ever was; anything large that moves (`ZoneConfig`, `_margin`, `_lit`, `_sweep`).
3. The background is learnt again for every new scene (`SafetyGuard.new_scene`).

`scripts/zone_eval.py` measures detected hands and, separately, how many hand-free episodes would be stopped.

## Real arm in Mission Control (v5.1)

- `visor/telemetry/live.py` sends joints (40 Hz) and pictures (25 Hz) to the window from threads of its own, so the window does not wait for the planner. A decision is sent before its move starts (`VisorAgent.on_decided`).
- `upgrades.adaptive_lead`: the look starts early enough that looking and planning end together with the move.
- `hw.grasp_aim`: where this gripper has to aim across the jaw, measured on its own grasps (`scripts/real_grasps.py`).
- `visor/hw/devices.py`: port and cameras are recognised by USB chip and by Windows name. The operator's choice is kept in `calib/devices.yaml`.
- `scripts/bench_station.py` measures run time, pause and delay on an emulated arm.

## Configuration

Every v5 change of behaviour has its own key in `config.yaml`. `config_v4.yaml` lacks these keys, so v4 runs as before; `tests/test_v3_regression.py` and `tests/test_v4_regression.py` check that decisions stay bit-identical.

| Key | Meaning |
|---|---|
| `upgrades.pipeline_fresh`, `early_look_hw`, `surprise_fresh_once` | Shorter pauses |
| `upgrades.twin_lockstep`, `twin_surprise_mm` | Twin divergence and its limit |
| `upgrades.hold_wait_s` | How long the planner waits during a safety hold |
| `perception.wrist_deadline_ms` | Age of the newest wrist picture at which VISOR goes on with one camera |
| `safety.*` | Speed profile, stop devices, zone, force supervisor (off by default) |

## Models

A model set per camera mode lies in `checkpoints/v5/<mode>/`, with a `manifest.json` that holds the hash of every file. `scripts/evaluate_v5.py --freeze` copies both sets and the config to `checkpoints/frozen/v5/` and writes `results/v5/freeze.json`.

## Seeds

`visor/seeds.py` and `results/seed_registry.json` record which scene numbers were used for what. Validation tools refuse test ranges. A test range can be checked out once, and only after the freeze.

## Test once

`scripts/evaluate_v5.py --run` runs the simulation and Mock tests. Every finished trial is written at once and never repeated. Only infrastructure errors, such as running out of memory, are run again, and each one is logged.
