# Stage 12 review: freeze and final test

Frozen at commit `5c0731f2` with a clean tree. The test ran once on seeds 980000+ without episode errors.

| Test | v3 | Scripted controller | Other |
|---|---|---|---|
| 25 unseen scenes | 25 scenes, 75/75 cubes, 20.8 s | 24, 74/75, 23.2 s | v2: 20, 70/75, 41.7 s. v3 with the simple model: 25, 75/75 |
| 24 disturbed scenes | 22, 70/72, 28.4 s | 23, 70/72, 24.7 s | no prediction: 0, 0/72 |
| 10 scenes, prediction on and off | 10, 30/30 | | random choice: 0, 1/30 (p = 0.002) |
| Mock, 10 scenes | 10, 30/30 | 9, 29/30 | |
| Base moved, 5 scenes | 5 | 5 | |

**Conclusion.** v3 is level with the scripted controller (p = 1.0 in both large tests). It is better than v2 by five scenes of
25 (p = 0.06). Without the prediction the planner sorts nothing.

**Read with care**
- v3 had no contact steps on the 25 unseen scenes and the scripted controller 554. Under disturbance it was 427 against 452,
  and on Mock 31 against 3. v3 does not avoid contact in general.
- The safety filter held v3 20 times on the 25 scenes (a target outside the safe workspace was refused) and the scripted
  controller once. The tables call this `estops`; nobody pressed a button and no scene ended because of it.
- Random choice is a weak opponent. The stronger check is on validation: without any scripted proposal v3 still sorts 83/84.
- Both v3 failures are a cube left on a bin rim (seeds 986000, 986100).

**Prediction evidence** (14 validation scenes, 439 decisions, 1677 executed moves): a moving cube is 8.1 mm off for chosen moves
and 7.3 mm for rejected ones. Places found 95 of 95, grasps 86 of 105, drops 13 of 27, collisions 0 of 19 at the 50 % mark.
The held-out AUROC for collisions is 0.98, so risky moves do rank higher, but the probability is far too low to serve as a warning.
Not changed, because the system is frozen; recalibrating the collision output is the first thing to try next.
