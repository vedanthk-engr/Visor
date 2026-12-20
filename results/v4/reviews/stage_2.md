# Stage 2 review: colour-only overhead perception

Same 60 validation scenes (990000-990059), world model of v3 in every row.

| Overhead input | Planner | Full sorts | Cubes | Mean time | Contact steps |
|---|---|---|---|---|---|
| v3 depth camera | full | 60/60 | 180 | 20.8 s | 51 |
| v3 depth camera | scripted | 60/60 | 180 | | |
| v3 perception, colour only | full | 56/60 | 176 | 28.1 s | 704 |
| v3 perception, colour only | scripted | 30/60 | 94 | | |
| v4 perception, webcam pictures, no depth | full | **60/60** | 180 | 20.6 s | 213 |
| v4 perception, webcam pictures, no depth | scripted | 60/60 | 180 | 19.2 s | 98 |

Perception alone (`results/v4/perception_overhead.json`): every cube and bin found in all nine conditions, cube error 0.36 mm mean,
0.60 mm p95, 2.7 mm max. 13 ms per look.

**Method.** The silhouette of the known cube or bin is projected through the lens and fitted to the colour outline, with the arm's
own pixels (from forward kinematics) and bin walls excluded. No learned segmenter is needed in any condition.

**Weak points**
* These are pictures of a simulated webcam (lens, exposure drift, noise, JPEG, blur, colour cast). The real error will be larger:
  printed colours, glare and a wobbling tripod are not modelled.
* Contact is four times the depth baseline although positions are as good. The v3 world model was trained on cleaner states and the
  contact comes with more retries next to bin walls; that is what Stage 5 (collision calibration) has to fix.
* The estimator's own sigma is about 30 % too small for partly hidden cubes. It is only used as a fusion weight, where the wrist
  branch adds a fixed floor.
