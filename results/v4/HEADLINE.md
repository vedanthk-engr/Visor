# Headline (read by scripts/make_report_v4.py)

- Both camera modes sorted all 25 unseen scenes (75/75 cubes) and all 18 scenes that need a close look, on scenes used once after the freeze.
- On 24 disturbed scenes Overhead + Wrist sorted 22 and Overhead only 23; the scripted rules sorted 24. None of the differences between systems is larger than chance.
- The two modes tie: paired over 92 test scenes, each sorted one scene the other did not.
- When the wrist camera was cut mid-episode, V.I.S.O.R. switched to the overhead camera and its own models and finished 5 of 5 scenes.
- Prediction is what makes the planner work: with random choice among the same proposals it sorted 0 of 10 scenes, with prediction 10 of 10 (p = 0.002), in both modes.
- A decision takes about 42 ms. Nothing has run on a physical arm yet.
