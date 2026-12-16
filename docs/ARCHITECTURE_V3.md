# V.I.S.O.R. v3 architecture

V.I.S.O.R. sorts three cubes into colour-matched bins with an SO-101 arm. Before every move it imagines what dozens of
candidate moves would do, using a learned world model, and executes the best one. This page is for engineers who want to
change the code.

## Processes

```
                ring buffer (shared memory, newest state always readable)
  world ────────────────┬──────────────────────┬─────────────────────────┐
  MuJoCo 500 Hz, control │                      │                         │
  20 Hz, safety filter  ▼                      ▼                         ▼
    ▲   ▲            render                 planner                   gateway ──WebSocket──▶ Mission Control
    │   │            2 cameras, 30 fps      perception, world model   60 Hz state,           (React + three.js,
    │   │            JPEG                   MPC                       events, recording        WebGL twin)
    │   └──────────── targets ─────────────────┘                         │
    └──────────────── pause, e-stop, speed, disturb ─────────────────────┘
```

| Process | File | Job | If it dies |
|---|---|---|---|
| world | `visor/runtime/world_proc.py` | Physics in real time, control steps, pause, e-stop | Restarted; the episode ends with an error |
| render | `visor/runtime/render_proc.py` | Overhead and wrist cameras for the app | Restarted; the arm keeps going |
| planner | `visor/runtime/planner_proc.py` | Runs the same `VisorAgent` as offline evaluation | Restarted; the arm holds its position |
| gateway | `visor/app/gateway.py` | Starts and watches the others, serves the app, records | All processes stop |

The physics never waits for a browser, a camera or the planner. A slow browser skips states and frames but never loses a
decision or an event.

## One decision

1. **Look.** Overhead colour and depth image → cube and bin positions (`visor/perception/state_estimator.py`). The look
   happens while the last 100 ms of the running move execute ("early look"), and the state is moved forward by the
   commands that are already on their way.
2. **Propose.** 48 candidate moves over all unsorted cubes and bins (`visor/planning/candidates.py`), plus the scripted
   controller's next move and two variations of it.
3. **Imagine.** Five models each predict the state 0.4 s and 0.8 s ahead, and the chance of a grasp, a place, a
   collision and a drop. They are fused into one ONNX graph (`visor/models/fused.py`).
4. **Score.** Predicted progress, events and disagreement between the models (`visor/planning/scorer.py`). Two
   refinement rounds resample around the best candidates.
5. **Check and act.** The safety filter limits the chosen move. The first 8 of its 16 steps (0.4 s) are executed.
6. **Compare.** The next look is compared with the prediction. A larger error than the calibrated limit is a *surprise*:
   look again, plan again, move at half speed.

Fixed rules run in every mode, including the scripted baseline: fold away and look when a cube has not been seen for a
while, and let go and rise when the gripper is blocked (*un-jam*).

## Data and training

`visor/data/branch.py` plays episodes and, at every decision, saves the simulator, executes the chosen move and six
others, and restores it. The model therefore sees what *would* have happened, not only what did. 60 % of episodes use
randomised physics and lighting, 45 % contain a disturbance. `visor/train/train_v3.py` trains every model type on exactly
the same samples.

## Simulation, Mock and the real arm

`VisorAgent` only sees a backend (`visor/hw/backend.py`): simulation, Mock hardware (MuJoCo with hidden offsets, backlash
and delay behind the real robot's interface) or the SO-101. Real commands always pass `RealSafety`, and real runs start
only from `scripts/run_real.py --real` with a typed confirmation, in shadow mode first. While such a run is going, the app
can watch it and trigger the e-stop, nothing else.

## Where things are

| Path | Contents |
|---|---|
| `config.yaml` | Every setting, including a switch for each planner upgrade |
| `checkpoints/v3/`, `checkpoints/frozen/v3/` | Working and frozen models |
| `results/v3/` | All measurements; `results/v1/` and `results/v2/` are never written |
| `logs/<run>/stream.bin` | Recording: the messages the app received, replayed as they were |
| `tests/`, `tests/e2e/` | Unit tests and browser tests |
