# Stage 3 review: models

**Result.** Ten ensembles of five were trained. Four model shapes saw the same round 0 branching data, then three were
retrained on rounds 0+1, with and without surprise replay. Held-out error is in `world_model_eval.json`, the choice in
`model_selection.csv`.

| Model | Moving cube +16 (validation) | +32 (test episodes, two chained predictions) | Scenes sorted (98) | Cubes (294) |
|---|---|---|---|---|
| object-centric 96, round 0 (chosen) | 9.8 mm | 32.5 mm | 97 | 293 |
| flat 512, rounds 0+1 (compared in the test) | 10.6 mm | 37.4 mm | 96 | 291 |
| object-centric 128, rounds 0+1 | 9.3 mm | 33.4 mm | 96 | 289 |
| object-centric 96, rounds 0+1 | 9.3 mm | 34.5 mm | 95 | 290 |

**What a senior engineer would criticise**
1. The choice between these models is noise: they sort 95 to 97 of 98 scenes. The rule (most scenes, then most cubes) was
   applied as written, but one other set of seeds could pick another model.
2. More data lowered the one-step error and did not improve sorting. Prediction error is no longer what limits the planner.
3. +32 is an open-loop chain of two +16 predictions, with an error about three times larger. The planner never plans
   that far, and should not.

**Not built:** the distilled single student. The ensemble already decides within the latency budget, and its spread is the
uncertainty signal the planner uses.

**Changed because of this review:** the round 0 models were re-scored on the same held-out episodes as the others. Before
that, the two groups had been measured on different episodes.
