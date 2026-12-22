# V.I.S.O.R. v4 architecture

V.I.S.O.R. sorts three cubes into colour-matched bins with an SO-101 arm. Before every move it imagines what dozens of
candidate moves would do, using a learned world model, and executes the best one. v4 works with ordinary colour webcams and
has two camera modes. This page is for engineers who want to change the code.

## Camera modes

| | `overhead_wrist` (default) | `overhead_only` |
|---|---|---|
| Cameras | webcam above the table and webcam on the wrist | webcam above the table |
| Models | `checkpoints/v4/overhead_wrist/` | `checkpoints/v4/overhead_only/` |
| Extra steps | combine both cameras, re-centre the grasp, check the landing spot, check what is held | none |

Each model set has a `manifest.json` with its mode and the hash of every file. `visor/modes.py` refuses a set that belongs to
the other mode or that was changed. After the freeze the copies in `checkpoints/frozen/v4/` are used.

The mode is chosen with `--camera-mode`, in `config.yaml`, or in the app, and changes only between episodes. There is one
exception: if the wrist camera sends no new picture for 500 ms, or repeats the same one, the agent changes to `overhead_only`
with its own models at the next decision and finishes the episode.

`VISOR_PROFILE=v3` switches the simulated world, cameras and perception back to v3. `tests/test_v3_regression.py` checks that
v3 then gives bit-identical results.

## Processes

```
                ring buffer (shared memory, newest state always readable)
  world ────────────────┬──────────────────────┬─────────────────────────┐
  MuJoCo 500 Hz, control │                      │                         │
  20 Hz, safety filter  ▼                      ▼                         ▼
    ▲   ▲            render                 planner                   gateway ──WebSocket──▶ Mission Control
    │   │            webcams, 30 fps        perception, world model   60 Hz state,           (React + three.js,
    │   │            JPEG                   MPC                       events, recording        WebGL twin)
    │   └──────────── targets ─────────────────┘                         │
    └──────────────── pause, e-stop, speed, disturb ─────────────────────┘
```

| Process | File | Job | If it dies |
|---|---|---|---|
| world | `visor/runtime/world_proc.py` | Physics in real time, control steps, pause, e-stop | Restarted; the episode ends with an error |
| render | `visor/runtime/render_proc.py` | The cameras of the current mode for the app | Restarted; the arm keeps going |
| planner | `visor/runtime/planner_proc.py` | Runs the same `VisorAgent` as offline evaluation | Restarted; the arm holds its position |
| gateway | `visor/app/gateway.py` | Starts and watches the others, serves the app, records | All processes stop |

## One decision

1. **Look from above.** Colour picture → cube and bin positions (`visor/perception/state_estimator.py`,
   `visor/perception/rgb_estimator.py`). There is no depth: the outline of a cube of known size gives its position.
2. **Look from the wrist** (`overhead_wrist`). `visor/perception/wrist_estimator.py` fits cubes and bin walls in the picture
   and returns their offset from the jaws. A small network (`wrist_net.py`) says which cube is held.
3. **Combine** (`visor/planning/wrist_fusion.py`). Positions are averaged by their uncertainty; contradicting measurements are
   dropped. A cube hidden from above is followed by the wrist camera. Near a grasp, the measured offset moves every candidate.
4. **Propose.** 48 candidate moves (`visor/planning/candidates.py`), the scripted controller's next move with two variations,
   and, for a cube that no finger can reach around, a push that frees it (`visor/planning/nudge.py`).
5. **Imagine.** Five models predict the state 0.4 s and 0.8 s ahead and the chance of a grasp, a place, a collision and a drop
   (`visor/models/fused.py`, one ONNX graph). The raw chances are mapped to observed frequencies
   (`visor/planning/event_calibration.py`).
6. **Score** (`visor/planning/scorer.py`). Progress, events and the models' disagreement. Moves above the collision limit get a
   large penalty. Two refinement rounds resample around the best candidates.
7. **Release gate** (`overhead_wrist`). A move that opens the gripper runs only if the cube would land inside the bin; otherwise
   the planner re-centres it first.
8. **Act and compare.** The safety filter limits the move, 8 of its 16 steps (0.4 s) run, and the next look is compared with the
   prediction. A larger error than the calibrated limit is a *surprise*: look again, plan again, move at half speed.

A new look happens while the last 100 ms of the running move execute, so most decisions do not stop the arm.

## Data and training

| Step | Script | Output |
|---|---|---|
| Collect: at every decision the simulator is saved, the chosen move and others are executed, and it is restored | `scripts/collect_v4.py` | `data/v4/<mode>/r<k>/` |
| Train five world models (GPU environment) | `scripts/train_v4.py` | `checkpoints/v4/cand/` |
| Calibrate collision chances and surprise limits | `scripts/calibrate_v4.py` | `events.json`, `conformal.json` |
| Validate, and accept only an improvement | `scripts/round_v4.py` | `results/v4/finetune_<mode>.csv` |
| Wrist network | `scripts/train_wrist.py`, `scripts/label_real.py` | `wrist.onnx` |
| Freeze and test once | `scripts/evaluate_v4.py` | `results/v4/trials.csv`, `summary.json` |

Extra candidates bent towards bin walls (`bump` in `visor/data/branch.py`) supply the collisions that the planner itself avoids.

## Simulation, Mock and the real arm

`VisorAgent` only sees a backend (`visor/hw/backend.py`): simulation, Mock hardware (MuJoCo with hidden offsets, backlash, delay
and a shifted wrist camera behind the real robot's interface) or the SO-101. Real commands always pass `RealSafety`, and real
runs start only from `scripts/run_real.py` with a typed confirmation, in shadow mode first. In `overhead_wrist` the script checks
the wrist stream before the arm may move. While such a run is going, the app can watch it and trigger the e-stop, nothing else.

## Where things are

| Path | Contents |
|---|---|
| `config.yaml` | Every setting, including a switch for each planner upgrade and each use of the wrist camera |
| `checkpoints/v4/<mode>/`, `checkpoints/frozen/v4/<mode>/` | Working and frozen models |
| `results/v4/` | All measurements; `results/v1/` to `results/v3/` are never written |
| `logs/<run>/stream.bin` | Recording: the messages the app received, replayed as they were |
| `tests/`, `tests/e2e/` | Unit tests and browser tests |
