# Stage 1 review: planner speed
**Result:** 153.8 → 33.9 ms mean, 290.7 → 39.3 ms p95 on a quiet machine, same checkpoint.
**Weak:** speed work is where behaviour silently changes. Comparing closed-loop validation before and after exposed
order-dependent IK (history leaked between episodes), phantom cubes and blocked grasps that v2 had too.
**Changed:** IK history resets per episode; three perception bugs fixed. Scripted validation went from 50/60 to 60/60,
so v2's "scripted beats planner" gap was measured with both controllers handicapped by the same bugs.
**Still open:** fewer than half of the planned-ahead decisions are reused; a more accurate model should raise that.
