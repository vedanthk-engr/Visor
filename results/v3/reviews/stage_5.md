# Stage 5 review: improvement rounds

| Round | Change | Scenes (98) | Cubes (294) | Collision steps | Kept |
|---|---|---|---|---|---|
| 1 | early look, expert prior | 94 | 288 | 1796 | yes |
| 2 | true morphological opening, un-jam reflex, corner grasps | 95 | 291 | 694 | yes |
| 3 | object-centric model | 97 | 291 | 275 | yes |
| 4 | stalled cube put aside, contact cost relaxed | 97 | 293 | 348 | yes |
| 5 | 700 on-policy episodes, surprise replay | 95 | 286 | 310 | no |

The stop rule was met after round 4: at least 95 % on the 60-scene set, and level with the scripted controller on
disturbances (23/24 each).

**What a senior engineer would criticise**
1. The largest gains came from finding mechanical faults (phantom cubes, jammed fingers), not from the model. The scripted
   controller got the same repairs and improved as well.
2. Rounds 3 to 5 differ by two scenes, which is within noise.
3. All rounds used the same 98 scenes, so the validation score is optimistic. Expect the test to come out lower.
4. The Mock-hardware set was left out of the rounds and only run at the end.

**Found by running it at the end.** Camera calibration failed in 6 of 20 Mock episodes, mostly the planner's. The harness
was at fault: the first episode in each worker process calibrated while the arm was still stretched out in front of the
board. The arm is now parked first, as an operator would do. Before the repair the planner sorted 8/10 and the scripted
controller 10/10; after it, 9/10 each (29/30 cubes). The same fault was present when v2's published Mock result (6/10)
was measured, so that number may be too low. It is left as published.
