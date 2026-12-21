# Stage 11 review: freeze and one-time test

Frozen at code commit `cdee16f` (`results/v4/freeze.json`, both packs in `checkpoints/frozen/v4/<mode>/`), after a rehearsal
on seeds 130000 below the test range (`results/v4/rehearsal/`, no errors). The test ran once:
`results/v4/eval_raw.json`, `summary.json`, `trials.csv`. Seeds from 995200, 996200-996790, 997000+ and 999000+.

| Test | Overhead + Wrist | Overhead only | Scripted, one camera | Scripted, two cameras | v3 (depth) |
|---|---|---|---|---|---|
| Unseen scenes | 25/25 | 25/25 | 25/25 | 25/25 | 25/25 |
| Disturbed on purpose | 22/24 | 23/24 | 24/24 | 24/24 | |
| Need a close look | 18/18 | 18/18 | 17/18 | 16/18 | |
| Mock hardware | 10/10 | 9/10 | 9/10 | 10/10 | |
| Base moved, not recalibrated | 5/5 | 5/5 | | | |
| Wrist camera cut after 8 s | 5/5 (fallback) | | | | |
| Prediction off (random choice) | 0/10 against 10/10 | 0/10 against 10/10 | | | |

Contact steps (one step = 0.05 s of unwanted contact): unseen 22 / 14, disturbed 191 / 463, close look 769 / 297
(Overhead + Wrist / Overhead only); the scripted rules 911 and 1199 in the close-look scenes.

**What it shows**
* Both modes sort every unseen and every close-look scene. Paired over 92 scenes, each mode sorted one scene the other did not:
  the test cannot tell the two modes apart.
* Neither mode beats the scripted rules on disturbed scenes (two and one scenes fewer, p = 0.5 and 1.0). They do slightly better
  on close-look scenes (one and two more, p = 1.0 and 0.5). None of these differences is larger than chance.
* Prediction is what makes the planner work: random choice among the same proposals sorts nothing (p = 0.002 in both modes).
* The wrist camera failing mid-episode costs nothing: 5 of 5 finished in fallback.

**Weak points**
* Lost scenes: Overhead + Wrist one "cubes touching" and one "wrong bin", Overhead only one "wrong bin".
* The wrist mode needs more contact than Overhead only in the close-look scenes (769 against 297 steps), although it sorts the same.
* Unseen scenes are too easy to separate any two systems (all at 25/25).

**Improvement pass.** None: the test is used once. Findings go to the report and the limitations.
