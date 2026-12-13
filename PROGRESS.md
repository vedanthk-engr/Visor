# Progress

| Stage | Status |
|---|---|
| 0 Environment | done |
| 1 Scene + randomization + grasp | done (10/10 friction grasps) |
| 2 IK / primitives / safety | done (corner test: 2.5–4.7 mm, 0 e-stops) |
| 3 Expert + dataset | done (300 episodes, 95.3 % expert success, 18 % injected failures; split by episode) |
| 4 Perception | done (30/30 detection, cube error ~1 mm under sensor noise) |
| 5 World model | done (object-centric vs flat MLP ensembles; test metrics in results/world_model_eval.json) |
| 6 MPC planner | in progress (DAgger-style on-policy round to improve closed-loop success) |
| 7 Wiggle calibration | done (median 0.8 mm / 0.06° on relocated bases) |
| 8 Logging | done (JSONL per decision + episode summary) |
| 9 Visualization | done (dashboard video, imagination overlay, viewer); prediction-evidence figure in progress |
| 10 Evaluation | todo (frozen checkpoint, 25 trials + 10-pair ablation) |
| 11 Reports/docs | todo |
| 12 Final launch | todo |
