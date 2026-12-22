# Stage 10 review: prediction and training evidence, per mode

Source: `results/v4/prediction_evidence_<mode>.json`, figures `docs/images/v4/prediction_<mode>_{correct,incorrect}.png`
(`scripts/prediction_evidence_v4.py`). 14 scenes per mode (seeds 870000+, outside every test range), all six conditions.
At each decision the simulator was saved, the chosen move and up to three rejected ones were executed from that exact state,
and the prediction compared with what happened.

| 0.8 s ahead | Overhead + Wrist, chosen | rejected | Overhead only, chosen | rejected |
|---|---|---|---|---|
| Decisions / executed moves | 389 | 1097 | 385 | 1087 |
| Error of a moving cube, mean | 6.9 mm | 5.4 mm | 7.4 mm | 6.4 mm |
| Same, predicted from the true state | 7.4 mm | 5.9 mm | 7.1 mm | 5.9 mm |
| Grasp: found / happened, false alarms | 36/45, 21 | 51/61, 16 | 36/44, 14 | 48/59, 15 |
| Place | 46/48, 0 | 51/54, 0 | 43/43, 1 | 44/44, 2 |
| Drop | 2/10, 0 | 6/9, 0 | 1/7, 0 | 3/5, 0 |
| Collision | 0/2, 0 | 0/5, 1 | 0/1, 0 | 0/7, 0 |

"Found" means a probability above 50 %. Rejected moves are predicted as well as chosen ones, so the model is not only right
about what it chose.

**What the wrist camera adds to prediction (Overhead + Wrist, 389 decisions):** cube positions before the model 0.93 → 0.69 mm
error after the wrist correction; the model's 0.8 s error 7.07 → 6.93 mm. Small, because the overhead estimate is already good.

**Training evidence:** `results/v4/wm_eval/` (held-out episodes of every trained candidate) and `results/v4/finetune_<mode>.csv`
(closed-loop rounds): better prediction did not mean more sorted scenes (Stage 5).

**Weak points**
* Collisions are rare in these scenes (2-7 per column) and none got a raw probability above 50 %; drops are found less than half the time.
* Grasp has 14-21 false alarms: the model often expects a grasp one step early.

**Improvement pass:** the evidence script ran out of memory after about 260 decisions (it copied the whole estimator at every
decision) and drew the markers in the wrong picture size; both fixed, then both modes rerun in full.
