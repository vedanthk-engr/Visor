# Stage 2 review: runtime

**Weak, found by running it**
1. The world process announced "ready" once, before the gateway's subscription was attached (ZeroMQ slow joiner). The app
   stayed on "Starting up" on its first launch. Readiness is now repeated and also derived from state.
2. The arm stopped between chunks, because the look and the check of the planned-ahead decision happened after it had
   stopped: 48-57 ms mean, 94-106 ms p95.

**Tried and dropped:** a "head start" that sent the first 100 ms of the planned-ahead chunk before it was checked. It
moved the arm on an unverified plan and was rarely eligible, so it bought little for a real safety cost.

**Changed instead:** an "early look". The camera look happens while the last 100 ms of the running chunk execute, and the
state is predicted forward over those 100 ms. Every chunk is still planned and filtered before its first target is sent.
Live and offline evaluation use this same timing.

**Measured live** (`scripts/bench_runtime.py`, `results/v3/perf/runtime/bench.json`): physics real-time factor 1.00, both
cameras 30 fps, jitter p95 about 3 ms, decisions 25-27 ms mean.

**Still short of the target:** the arm pauses in roughly 25-80 % of decisions, depending on the scene. When it does, the
pause is 37-44 ms on average and 66-77 ms at p95, above the 50 ms p95 budget.

**A senior engineer would say:** the early look assumes the last 100 ms go as commanded. Contact can break that, which is
why the look is repeated after a grasp, a release or a surprise. Those are the decisions that still pause.
