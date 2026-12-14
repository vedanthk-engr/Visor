# VISOR — pitch notes

**One-liner:** VISOR looks, imagines what each possible move would do, picks the move whose imagined future sorts the
most cubes safely, and replans the moment reality disagrees with its imagination.

## 2-minute pitch (≈ 280 words)

> **[0:00]** Sorting coloured cubes sounds trivial — until the cubes are somewhere new, the light changes, the table
> looks different, or someone moves the robot. Scripted pick-and-place breaks there. We built VISOR, a robot that
> *predicts the consequences of its own actions* and plans with those predictions.
>
> **[0:20]** Every 0.4 seconds VISOR looks through an overhead depth camera, proposes about eighty candidate 16-step
> arm motions, and runs each through a learned world model — an ensemble of five object-centric transformers that
> predicts where every cube will be, whether it gets grasped, placed, dropped, or collides. It executes the first half
> of the best-scoring motion and looks again. *(show dashboard video: coloured imagined trajectories)*
>
> **[0:45]** Nothing about the order or the bins is scripted: the sorting order emerges from which imagined future scores
> best. If the robot is moved, it wiggles its wrist, watches its own marker and recalibrates to under 1.5 mm. If the
> world surprises it — *(show surprise video: cube pushed away mid-grasp)* — the gap between prediction and reality
> crosses a calibrated threshold, it slows down, looks again and replans.
>
> **[1:10]** Results, on a frozen checkpoint and 25 never-seen test scenes: **20 of 25 fully sorted** — 5/5 standard,
> 74 % on changed layouts, lighting, surfaces, relocated bases and combinations. In a paired ablation the same system
> with predictions switched off sorted **0 of 30** cubes; with the world model, **28 of 30** (p = 0.002). Without the
> self-calibration, relocated bases fail 5/5; with it, 5/5 succeed.
>
> **[1:35]** And we're honest about the limits: a hand-written controller with the same perception does just as well
> on these scenes — the world model matches it without being hand-coded — and most remaining errors come from
> perception, not prediction. Next step: the same pipeline on a real SO-ARM100 with a leader arm for demonstrations.

## Numbers to have ready (all from `results/`)

| what | value |
|---|---|
| test generalization (frozen, 25 scenes) | 20/25 full success; standard 5/5, layout 4/5, lighting 4/5, surface 3/5, base relocation 3/3, combined 1/2 |
| paired ablation (10 scenes) | world model 9/10 full, 28/30 cubes; random-candidate baseline 0/10, 0/30; sign test p = 0.002 |
| scripted controller (same scenes) | 9/10 full, 29/30 cubes — on par with the world model |
| flat MLP world model in the planner | 6/10 full, 20/30 cubes (object-centric: 9/10) |
| self-calibration | relocated base without calibration 0/5, with 5/5; calibration error 0.1–1.3 mm |
| world model test error (moving cubes) | +8 steps 5.6 mm, +16 steps 7.8 mm, +32 (chained) 11.1 mm; "cube follows gripper" physics baseline 26.4 mm at +16 |
| event prediction AUROC | grasp 0.995, place 1.000, collision 0.968, drop 0.976 |
| counterfactual accuracy | actions never taken, executed from a snapshot: 7.9 mm (chosen actions 8.0 mm) from the true state |
| uncertainty usefulness | Spearman ρ = 0.84 between ensemble disagreement and actual error |
| validation progress | 6/14 → 13/14 (on-policy data round + three planner/perception fixes) |
| planning latency | 167 ms mean / 346 ms p95 per decision, single CPU process |
| surprise threshold | 12.3 mm (95th percentile of validation +8-step error) |

## 15 judge questions

1. **Is this really a world model, or a simulator in disguise?** The planner never queries the simulator. It sees a
   noisy camera image, and the only thing that tells it what an action will do is the learned network (0.29 M parameters
   per member) trained on recorded episodes. The simulator only plays the role of "the real world".
2. **How do predictions influence action choice?** Every candidate is scored *only* on the predicted outcome
   (progress, grasp/place/collision/drop probabilities, ensemble disagreement). Switch predictions off (random
   candidate from the same generator, same budget) and success drops from 9/10 to 0/10.
3. **Isn't the random baseline a straw man?** Yes, partly — so we also ran a hand-written scripted controller with
   the same perception: it scores 9/10 like VISOR. We report that openly. VISOR reaches that level without
   hand-coding retries, recovery or ordering.
4. **How was the data collected?** 300 scripted-expert episodes in randomized scenes with 18 % deliberately injected
   failures (offset grasps, early closes, drops) and 15 % random exploration, plus 120 episodes of the planner's own
   behaviour (DAgger-style) so the model sees its own mistakes. On hardware, the expert is replaced by leader-arm teleoperation.
5. **How do you avoid test-set leakage?** Episodes are split as whole episodes / scene configurations; architecture
   choice and every planner fix used validation seeds (850000+) only; the checkpoint hash was frozen before the test
   seeds (900000+) were ever run.
6. **Why object-centric?** Cube tokens are colour-agnostic and share weights, so the model learns "a cube" once. It beat
   the flat MLP in prediction (7.8 vs 10.4 mm at +16) and, more importantly, in closed loop (9/10 vs 6/10).
7. **What does the ensemble buy you?** Disagreement correlates with real error (ρ = 0.84) and is penalised in the
   score, steering the planner away from futures the model is unsure about.
8. **What is the surprise monitor?** After each executed half-chunk, VISOR compares the observed cube positions with what
   it predicted 8 steps earlier. Above the validation 95th percentile (12.3 mm) it re-observes, halves speed and replans —
   shown in the cube-push video.
9. **How does base relocation work without re-measuring?** The arm moves its wrist marker through 6 poses; matching
   commanded positions (robot frame) to observed ones (camera frame) with a 2-D Kabsch fit gives the base pose. Without
   it, all 5 relocated test scenes fail; with it, all 5 succeed.
10. **Where does it fail?** 5/25 test failures, mostly hover/re-grasp loops near bin walls or crowded cubes, and
    perception errors: cubes hidden under the arm remembered at stale positions, a jaw blocked by a bin wall read as
    holding a cube. From the true state the model is accurate (~8 mm); from the perceived state the error doubles.
11. **Does it predict failures, not just successes?** Yes: event heads are trained on injected failures. On the
    counterfactual test the model caught most real place events but missed most rare accidental grasps/drops of
    non-chosen actions — shown in the "incorrect prediction" figure.
12. **How fast is it?** 167 ms mean per decision on one CPU process (80 imagined futures × 5 ensemble members); the arm
    executes 0.4 s per decision, so planning keeps up in real time.
13. **Is it safe?** Every command passes a safety filter: joint and speed limits (2 rad/s), fingertip ≥ 5 mm above the
    table outside bins, workspace box, and an e-stop that holds the pose.
14. **What would change on real hardware?** Camera intrinsics/extrinsics, a fine-tune on ~1 h of real teleoperated data
    in the same state/action format, and the LeRobot leader arm for demonstrations. The perception, calibration,
    planner and safety layers carry over.
15. **What did you not do?** No real robot, no images as model input (we use an object-state world model fed by
    perception), uniformly coloured cubes only, top-down grasps within the arm's 14–26 cm feasible ring.
