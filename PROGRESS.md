# Progress

| Stage | Status |
|---|---|
| 0 Environment | done |
| 1 Scene + randomization + grasp | done (10/10 friction grasps) |
| 2 IK / primitives / safety | done (corner test: 2.5–4.7 mm, 0 e-stops) |
| 3 Expert + dataset | done (300 episodes, 95.3 % expert success, 18 % injected failures; split by episode) |
| 4 Perception | done (30/30 detection, cube error ~1 mm under sensor noise) |
| 5 World model | done (object-centric vs flat MLP ensembles; test metrics in results/world_model_eval.json) |
| 6 MPC planner | done (val 13/14 after on-policy round + fixes; 167 ms/decision) |
| 7 Wiggle calibration | done (median 0.8 mm / 0.06° on relocated bases) |
| 8 Logging | done (JSONL per decision + episode summary) |
| 9 Visualization | done (dashboard video, imagination overlay, viewer); prediction-evidence figures with snapshot counterfactuals |
| 10 Evaluation | done (20/25 generalization; ablation 9/10 vs 0/10) |
| 11 Reports/docs | done (report.html, README, PITCH_NOTES, FINAL_SUMMARY, videos) |
| 12 Final launch | done (viewer + report opened) |
