# Stage 1 — PS reporting gaps

## Built
- **Per-condition planning latency** (mean, p95, max; planner-only and end-to-end = camera look + plan) in every
  `visor.finale.simrun` table. Parallel pools inflate decision times 4-5x, so `scripts/latency_pass.py` re-runs the same
  scenes in one worker: outcomes were identical for 85/85 + 85/85 episodes (the planner is deterministic offline), so the
  timing belongs to exactly the reported decisions. v4's frozen test: per-condition latency derived from its logs
  (`results/v5/derived/v4_latency_per_condition.md`, labelled as pool times; `results/v4/` untouched).
- **Safety taxonomy** (`visor/finale/taxonomy.py`): operator_estop, auto_hard_stop, safety_hold, contact_light,
  collision; in every episode summary (`summary["safety"]`), every table, the guard and run_real records.
- **Training evidence** (`scripts/training_evidence.py` -> `results/v5/training_evidence.json`, curves PNG) and
  generated `docs/MODEL_CARD.md`, `docs/DATASET_CARD.md` (`scripts/make_cards.py`): objective with every loss term
  and weight, action representation, normalization, horizons, parameter counts, data and splits, held-out evaluation,
  event calibration, uncertainty-error correlation.
- **Compliance checker** `scripts/check_ps_compliance.py`: 29 items; opens the evidence and checks fields.

## Result
20/25 software items PASS at the end of Stage 1. The 5 FAILs are the items of later stages (scene generator, real-data
tooling, freeze guard, trial runner, architecture doc); they must all PASS at Stage 12/13. 4 physical items NEED ARM.

## Critique -> improvement pass
- Latency in the single-process pass rose from ~38 ms to ~65-73 ms in blocks that overlapped with my own test runs:
  single-process timing is sensitive to other load on the laptop. **Improvement:** the final latency pass (Stage 12)
  runs alone, and the report states the machine and that nothing else ran.
- The dataset card first called 262,010 samples "decisions"; they are (state, action, outcome) samples including
  branched counterfactual actions. **Fixed** in the generator.
- "Emergency stops" in v4 tables were SafetyFilter soft holds: v5 tables report them as safety_hold and keep
  operator_estop (0 in simulation: nobody presses anything) as the PS metric.
