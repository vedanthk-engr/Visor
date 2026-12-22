# Stage 0 review: what v3 really used

## Inputs consumed by perception and planning (read from the code, v3-final)
- **Perception**: overhead colour image, overhead *depth* image, joint encoders, gripper opening, servo load.
- **Planner / world model**: the estimated state built from those. Nothing else.
- **Wrist camera: display only.** It is rendered or read in `visor/runtime/render_proc.py`,
  `visor/telemetry/agent_bridge.py` and `visor/viz/dashboard.py`. No estimator, planner or model reads it.

## Where v3 used camera depth
| Place | Use |
|---|---|
| `visor/sim/scene.py` `observe_camera` | renders depth |
| `visor/hw/backend.py` `observe_camera` | passes it on |
| Mock camera (`run_eval.py`, `remote.py`) | `with_depth=True`: Mock also had depth |
| `visor/perception/state_estimator.py` | cube height and position, bin search (height map), base marker |
| `visor/perception/wiggle_calib.py` | base calibration from arm motion |
| `visor/data/branch.py`, `visor/runtime/planner_proc.py` | data collection, warm-up |
| `scripts/eval_perception*.py` | evaluation |

The real overhead webcam has no depth, so all of these differ from the real arm.

## RGB-only reality check (60 validation scenes 990000-990059, v3 frozen)
| System | Scenes sorted | Cubes | Median final error |
|---|---|---|---|
| v3 full, depth | 60/60 | 180/180 | 0.6 mm |
| v3 full, RGB only | **56/60** | 176/180 | 1.7 mm |
| v3 scripted, depth | 60/60 | 180/180 | 0.6 mm |
| v3 scripted, RGB only | **30/60** | 94/180 | see file |

Time rises from 20.8 to 28.1 s, contact steps from 51 to 704, stalls from 26 to 99.
Source: `results/v4/baseline_rgb_only.json`. The mean position error in that file is meaningless for RGB only (a cube
fell off the table); use median and p95.

## What a senior engineer would criticise
- v3's 25/25 was measured with a sensor the real arm will not have. The table above is the honest starting point for v4.
- The "existing learned fallback segmenter" named in the v4 plan does not exist in v3: its fallback is a looser colour rule.

## Changed as a result
- `VISOR_PROFILE=v3` pins the exact v3 world, so the v4 cameras and arm geometry cannot alter v3 results.
- `tests/test_v3_regression.py` replays 10 scenes and compares candidates, actions and outcomes bit for bit. Passing.
