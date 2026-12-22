# Stage 8 — Judge pack and live evidence

## Built
`scripts/make_report_v5.py` reads **any** results folder or file: validation runs (`results/v5/val/*.json`, with the
single-process `*_latency.json` beside them) and Judge Mode sessions (sim, Mock or real; `session.json` + unit records).
- `report_v5.html` (one file, images embedded, offline): results at a glance (PS score formula), PS compliance table,
  architecture + camera modes, per condition with planning latency (latency pass when present; in-run timings are
  labelled, and flagged as inflated when they came from parallel workers), ablation with every pair, training and
  prediction evidence (correct + incorrect), What-If examples (listed as missing until Stage 7 writes them), safety
  taxonomy + guard events + zone evaluation, every failed trial with a rule-based category, real vs sim per condition
  when a real session is present, dataset card. Missing inputs are listed, never filled in.
- `--pack judge_pack`: INDEX.html (cards), report, `scorecards.pdf` (one page per run), `videos.html` (every trial,
  record + video), runs/ (session, journal, scoreboard, freeze record, records, videos), docs as HTML + Markdown
  (runbook, judge guide, model/dataset cards, architecture, decisions), configs, evidence JSONs.

## Acceptance
- From v4 sim results (v4 frozen on the v5 validation protocol): 2 runs, 340 trials; ablation 10 vs 0 per mode.
- From Mock trial sessions: 2 sessions; failure categories match the known causes (TS02 base calibration
  14 mm off -> "base calibration off"; TC02 -> "operator corrected the auto score").
- Ready for real results: a scratch copy of a session relabelled `real` (code-path check only, deleted) produced the
  real-vs-sim table. `tests/test_report_v5.py` 3 passed.

## Critique -> improvement pass
1. First draft mixed planning latency from 10 parallel workers with the single-process pass; now the source is shown
   per table and the latency pass wins whenever it exists.
2. Failure categories are rules on the record, so a trial with two causes gets the first; the order (safety, calibration,
   perception, operator, collision, stall, grasp, fallback) puts the root cause before its symptoms.
3. Open: What-If examples (Stage 7) and ARCHITECTURE_V5.md (Stage 13) are still missing and show up as such.
