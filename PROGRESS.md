# Progress — V.I.S.O.R. v2 (branch `v2`)

v1 (simulation, SO-ARM100) is complete; its results are frozen in `results/v1/` and `checkpoints/frozen/v1/`.

| Stage | Status | Notes |
|---|---|---|
| 0 Environment, branch, v1 baseline check | done | v1 tests pass; v1 validation episodes reproduce |
| 1 SO-101 digital twin | done | twin from TheRobotStudio URDF; expert 284/300 full sorts; r0 world model H16 9.0 mm; validation r0 9/14 (target 11/14 not reached: planner loops, see rounds) |
| 2 Hardware interfaces + Mock backends | done | SO101Robot (LeRobot), USB camera, MockRobot/MockCamera on a hidden MockWorld with randomized gaps |
| 3 Real safety layer | done | limits, velocity/accel caps, geofence, load/temperature holds, watchdog, e-stop, slow mode; tests |
| 4 Calibration tools + printables | done | intrinsics, ArUco table, base by reprojection, joints check, colours; Mock table points 0.9–1.2 mm |
| 5 System identification + sim-to-real randomization | in progress | `scripts/sysid.py` (Nelder-Mead per joint, Mock recovery check) |
| 6 Real perception | done | RGB-only RealEstimator 1.5–1.6 mm, 100 % detection; Mock calibrated by default |
| 7 Upgrades A–K | in progress | A touch, B value head, C stall, E conformal, I explain, K residual implemented + tested; F self-reset experimental (off); D, G, H, J pending; on/off validation running |
| 8 Disturbance suite | implemented | `visor/sim/disturb.py` (8 types, all trigger), `scripts/disturbance_suite.py`; full run pending |
| 9 Telemetry backbone | done | msgspec schema, bus, recorder, replay identical |
| 10 VISOR Mission Control | done | FastAPI + WS + pywebview, React/r3f twin, 11 panels; headless UI check 20 Hz telemetry |
| 11 Real-arm scripts (Mock-verified) | in progress | run_real (shadow verified on Mock; slow/unlock running), collect_real, train_v2 --real, eval_real, HARDWARE_TODO, REAL_EVAL_PROTOCOL |
| 12 Improvement rounds | in progress | round 0 baseline 9/14; round 1 (on-policy DAgger r1) rejected 3/14 → reverted to r0 |
| 13 Prediction evidence v2 | implemented | v2 script with touch + value checks; real-log version; run pending |
| 14 Freeze + evaluate v2 | todo | |
| 15 Reports, docs, launch | todo | |
