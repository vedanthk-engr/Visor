# Stage 11 review: the real-arm path, on Mock

Mock is a second simulation with hidden differences (zero errors, backlash, delay, friction, camera position, light). It
runs the same code as the real arm, the safety layer included. It is not evidence about the physical SO-101.

| Step | Result |
|---|---|
| Shadow mode | 12 decisions planned, arm not moved |
| Slow, 30 % speed | 3/3 scenes, normal speed unlocked |
| Normal speed | 3/3 scenes |
| 20 practice episodes | 15 fully sorted (half scripted with injected failures, half planner with exploration) |
| 10-trial protocol run, simulation model (slow) | 9/10 scenes, 29/30 cubes |
| The same with the fine-tuned model (slow) | 7/10 scenes, 27/30 cubes |

| Error of a moving cube at +16, held-out test episodes | |
|---|---|
| simulation model | 36.4 mm |
| fine-tuned on 1:1 simulation and Mock data (chosen on validation) | 33.6 mm |
| simulation model plus learned correction | 36.9 mm |

The fine-tuned model predicts slightly better and did not sort better, so it is not used. Ten trials cannot separate 9 from 7.
Errors are several times larger than in simulation (about 10 mm) because the labels are perceived positions, which are wrong
while a cube is hidden.

**Found and fixed on the way**
- Mock calibration ran with the arm in front of the board in the first episode of each process (see `stage_5.md`).
- `eval_real.py` used the stored base pose, which an earlier decision had ruled out for any run that moves the arm.
- `collect_real.py` drew practice layouts from the seed range reserved for the v3 test.

**Weak:** the live app runs Mock and simulation. The physical arm is driven by `run_real.py`, which serves the same app for
watching and for the emergency stop only.
