# Progress — V.I.S.O.R. v2 (branch `v2`)

v1 (simulation, SO-ARM100) is complete. Its results are frozen in `results/v1/` and `checkpoints/frozen/v1/`.

| Stage | Status | Notes |
|---|---|---|
| 0 Environment, branch, v1 baseline check | done | v1 tests pass; v1 validation episodes reproduce |
| 1 SO-101 digital twin | done | twin from TheRobotStudio URDF; expert 284/300 full sorts; r0 world model H16 9.0 mm |
| 2 Hardware interfaces + Mock backends | done | SO101Robot (LeRobot), USB camera, MockRobot/MockCamera on a hidden MockWorld with randomized gaps |
| 3 Real safety layer | done | limits, velocity/accel caps, geofence, load/temperature holds, watchdog, e-stop, slow mode; tests |
| 4 Calibration tools + printables | done | intrinsics, ArUco table, base, joints check, colours; Mock table points 0.9–1.2 mm |
| 5 System identification | done (partial) | Mock tracking −54 %; the retraining with sysID randomization was not done |
| 6 Real perception | done | RGB-only RealEstimator 1.5–1.6 mm, 100 % detection |
| 7 Upgrades A–K | done | A, C, E on; B, J measured and off; I logging; K compared on Mock data; F experimental; D, G, H not built (`results/v2/upgrades.csv`) |
| 8 Disturbance suite | done | 8 types; validation planner 10/16 vs scripted 15/16; test 16/24 vs 21/24 |
| 9 Telemetry backbone | done | msgspec schema, bus, recorder, identical replay |
| 10 VISOR Mission Control | done | FastAPI + WS + pywebview, React/r3f; screenshots `docs/images/app_*.png` |
| 11 Real-arm scripts (Mock-verified) | done | shadow, slow 5/7, unlock logic, collect 20, fine-tune; HARDWARE_TODO, REAL_EVAL_PROTOCOL |
| 12 Improvement rounds | done | r0 9/14 → r1 3/14 (rejected) → r2 (r0 + A/C/E) 12/14; `results/rounds/progress.png` |
| 13 Prediction evidence v2 | done | 257 decisions, 982 candidates; +16 error 14.6 / 15.6 mm; touch 99.1 %; value corr 0.88 |
| 14 Freeze + evaluate | done | freeze `dffaa10c422b627a`; test 17/25 (64/75 cubes); disturbances 59/72; Mock 26/30 |
| 15 Reports, docs, launch | done | report_v2.html, videos, README, PITCH_NOTES, FINAL_SUMMARY, launch_all_v2 |

Live job status: `python scripts/status.py --watch`.
