# Performance of both camera modes (Stage 8)

Machine: Windows 11, 12 logical cores, AMD Radeon 740M. Sources: `results/v4/perf/runtime/<mode>.json` (4 episodes per mode, no browser), `app_<mode>.json` (Mission Control in Chrome, 1920×1080, 25 s per workspace), `soak_<mode>.json` (30 minutes, one episode after another, one row per minute).

| Measure | Overhead + Wrist | Overhead only | Target |
|---|---|---|---|
| Decision time, mean (planner, app closed) | 42 ms | 43 ms | 60 ms |
| Decision time, 95th percentile (app closed) | 49 ms | 70 ms | 100 ms |
| Decision time, mean / 95th percentile, Mission Control open | 57 / 69 ms | 44 / 49 ms | 60 / 100 ms |
| Pause between moves, 95th percentile | 112 ms | 108 ms | 50 ms |
| Camera pictures, slowest camera: episodes / worst minute of the soak | 30.0 / 24.4 fps | 29.7 / 28.7 fps | 28 fps |
| Simulation speed: episodes / worst minute of the soak | 1.000 / 0.999 × | 1.000 / 0.976 × | 0.98 × |
| Control timing error, 95th percentile | 3.1 ms | 3.0 ms | 5 ms |
| App display rate, slowest 5 % (all workspaces) | 60 fps | 60 fps | 45 fps |
| Age of the robot state on screen, 95th percentile | 37 ms | 37 ms | 50 ms |
| 30-minute soak: episodes, console errors, restarts | 76, 0, 0 | 71, 0, 0 | 0 errors |
| 30-minute soak: highest decision mean of any minute | 83 ms | 58 ms | 60 ms |
| 30-minute soak: app memory, first → last minute | 2038 → 799 MB | 1903 → 907 MB | no growth |

**Fallback** (`runtime/fallback.json`): the wrist camera was cut after the 8th decision; the episode finished (3/3 sorted in 21 s) on the overhead camera, reason recorded: [{"reason": "no picture", "age_ms": 432.0}].

