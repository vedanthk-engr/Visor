# Stage 8 review: performance of both modes

Full table: `results/v4/perf/MODES.md` (built by `scripts/perf_modes_v4.py` from the stored runs).

**Met in both modes:** decision time with the app closed (42 / 43 ms mean, 49 / 70 ms p95), control timing (3.1 / 3.0 ms p95),
display rate (60 fps in the slowest 5 % of frames), age of the state on screen (37 ms p95), cameras and simulation speed in every
benchmark episode (≥ 29.7 fps, 1.00 × real time). 30-minute soaks: 76 and 71 episodes, 0 console errors, 0 restarts, 0 closed
connections, app memory lower at the end than at the start.

**Missed**
* **Pause between moves:** 112 / 108 ms at the 95th percentile against 50 ms. As in v3, the arm stops to look again after a grasp,
  a release or a surprise. We keep that: moving on without the look means acting on a picture just shown to be unreliable.
* In single minutes of the soaks: with both cameras, one minute at a decision mean of 83 ms and one at 24.4 camera fps; with
  Overhead only, one minute at 0.976 × real time. Both soaks drove the app through every workspace on a 12-core laptop.
* With the app open and both cameras, the decision mean was 57 ms (target 60), close to the limit.

**Fallback:** wrist camera cut after the 8th decision; the runtime noticed 432 ms after the last picture (one benchmark
episode), finished the scene on the overhead camera. In the app (screenshot) and the rehearsal it took 678 and 800 ms, above the
500 ms target, because the age is checked once per decision.

**Not measured:** a wrist camera delivering only 15 fps. The fallback triggers on a missing, frozen or stale picture, not on a low rate.

**Improvement pass:** none to the runtime after the freeze; the planner code is frozen.
