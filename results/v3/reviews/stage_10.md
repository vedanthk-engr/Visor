# Stage 10 review: performance

All budgets are met except one: the arm pauses 72-81 ms at p95 when it has to look again, against a budget of 50 ms. Full
table in `results/v3/perf/BEFORE_AFTER.md`.

**What a senior engineer would criticise**
1. The browser ran without a visible window (Chromium headless with the real GPU). A normal window adds the compositor.
2. The soak lasted 30 minutes on one laptop. It shows no leak in that time, and nothing about a full day.
3. With the CPU slowed 4 times, only the browser is slowed, not the Python processes.

**Found by this stage:** a measurement error. The browser clock drifts against the system clock by 1.6 ms per minute, which
made the "data age" of a long run meaningless. It is only reported from the short runs.
