# Stage 12 — freeze and one-time test

- **Freeze:** 2026-12-22 20:49, commit c9bd132, tag `v5-frozen`, `results/v5/freeze.json`, models in `checkpoints/frozen/v5/<mode>/`.
- **Test:** 739 trials, once, 15 minutes. No technical error, nothing repeated. Raw data `results/v5/eval_raw.jsonl`, tables `results/v5/summary.json`.
- **Regression guards for v3 and v4:** passed directly before the freeze.

## Result (scenes with all three cubes sorted)

| | v5, two cameras | v5, one | v4, two | v4, one | Scripted, two | Scripted, one |
|---|---|---|---|---|---|---|
| Standard | 25/25 | 25/25 | 25/25 | 25/25 | 25/25 | 25/25 |
| Changed | 25/25 | 25/25 | 25/25 | 25/25 | 25/25 | 25/25 |
| Disturbed | 23/24 | 23/24 | 23/24 | 24/24 | 24/24 | 24/24 |
| Harder close-look | 29/30 | 30/30 | 28/30 | 30/30 | 30/30 | 29/30 |
| Prediction on / off | 10 / 0 | 10 / 0 | | | | |
| Mock / no recalibration / wrist unplugged | 10/10, 5/5, 5/5 | 10/10, 5/5 | | | | |

All paired comparisons: p = 1.0.

## Targets of the brief
| Target | Result |
|---|---|
| Disturbances at least as good as the scripted controller | **missed by one scene** in each mode (23 against 24) |
| Wrist mode visibly better on a harder suite | **not shown** (29 against 30 of 30) |
| Pause p95 at most 50 ms | **missed:** 79 / 67 ms with the picture taken in the loop, 56 / 47 ms without (4 episodes per mode, nothing else running, `perf/final_sim_*.json`) |
| Fallback within 0.5 s | 4 of 5 at 500 ms; one at 800 ms, where the camera repeated an old picture and the slower "frozen" check caught it |
| Half as many collisions | **missed.** Finale scenes: 4 (v4: 9) and 59 (86) steps. Disturbed: 130 (83) and 277 (144). Harder: 718 (484) and 301 (672). No clear direction |

## The three scenes v5 did not finish
| Trial | What happened |
|---|---|
| ED52, two cameras, cube starts in a wrong bin | 0 of 3. The arm hardly acted for about 40 s: 14 stalls, and it overrode the scripted suggestion in 95 of 119 decisions. The first release then left the cube on the rim while the robot believed it was sorted (position 17 mm off). The scripted controller sorted this scene. A real weakness of planning with the model. v4 fails the same scene type once as well. |
| EH42, two cameras, moved arm | 2 of 3. A cube lay on a bin edge; the robot saw it 13 mm too far inside, counted it as sorted and stopped. |
| ED31, one camera, cube on a rim | 2 of 3. Four attempts, 205 collision steps of the fingers against the bin wall (up to 33 N in simulation), then out of steps. |

Nothing was changed after seeing these. On the real arm: a judge's look at cubes near a rim matters, because the robot's own score can be wrong there.
