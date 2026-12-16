# Speed and smoothness, before and after

Laptop: Windows 11, 12 logical cores, AMD Radeon 740M (integrated), 1920x1080. Single process for decision times. Sources:
`baseline/`, `latency/decision_v3_final.json`, `runtime/bench.json`, `app_v3.json`, `app_v3_cpu4x.json`, `soak_v3.json`.

| Measure | v2 | v3 | Budget | Met |
|---|---|---|---|---|
| Decision time, mean | 154 ms | 34 ms | 100 ms or less | yes |
| Decision time, p95 | 291 ms | 38 ms | 200 ms or less | yes |
| Pause between moves, p95 over all decisions | not measured | 72-81 ms | 50 ms or less | **no** |
| Pause between moves, mean over all decisions | not measured | 18-32 ms | | |
| Simulation speed with the app open | 0.876 x real time | 1.000 x | 0.98 x or more | yes |
| Overhead / wrist camera | 8.7 / 8.7 fps | 30 / 30 fps | 28 / 25 fps | yes |
| Camera image, capture to the gateway's input, p95 | not measured | 28-32 ms | 100 ms to the screen | yes, without the browser's own decode and display |
| App display rate, median / slowest 5 % | 60 / 60 fps | 60 / 60 fps | 58 / 45 fps | yes |
| Age of the robot state on screen, p95 | not comparable | 35 ms | 50 ms or less | yes |
| Control timing error, p95 | not measured | 3.0-3.1 ms | 5 ms or less | yes |
| App display rate with the CPU slowed 4 times, median / slowest 5 % | not measured | 60 / 30 fps | 30 fps | yes (Telemetry alone: 60 / 20 fps) |

v2's published 604 ms came from four episodes running in parallel. The 154 ms here is v2 measured alone, like v3.

## The missed budget
When the planned-ahead decision is used, the arm does not stop. After a grasp, a release or a surprise the arm stops, looks
and plans again, and that takes 72-81 ms. Skipping that look would remove the pause, but the arm would then move on a belief
that has just been shown to be unreliable. The pause stays.

## 30-minute soak
70 episodes back to back with Operate open: 60 fps in every minute (slowest 5 % at 59.5 fps or better), real-time factor
1.00, cameras at 29 fps or better, no console errors, no dropped connection, no restarted process. The browser's heap stayed
between 10 and 15 MB.

Memory of all app processes went from 1739 MB to 1627 MB over the first 20 minutes, so it did not grow. At minute 21 it fell
to 152 MB at once and decisions took 60-68 ms for three minutes, then returned to normal. That looks like Windows moving
idle memory out; the cause was not proven. Because of that drop, memory growth is only judged on the first 20 minutes.
