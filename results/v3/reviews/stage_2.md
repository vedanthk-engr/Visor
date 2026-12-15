# Stage 2 review: runtime
**Weak, found by running it:**
1. The world process announced "ready" once, before the gateway's subscription was attached (ZeroMQ slow joiner). The app
   stayed on "Starting up" on its first launch. Readiness is now repeated and also derived from state.
2. The arm paused 48-57 ms (p95 94-106 ms) between chunks, because the look and the check of the planned-ahead decision
   happened after the arm had stopped.
**Changed:** head start. The first 100 ms of the planned-ahead chunk are sent at the boundary while the plan is checked on
the state recorded exactly at that boundary. Never for opening or closing the jaw, nor with a predicted collision, nor
after a surprise.
**A senior engineer would say:** the arm now moves up to 100 ms on an unverified plan. True, and deliberate: the plan comes
from the same model and safety filter, a mismatch stops it at 100 ms, and it is off in every offline evaluation.
