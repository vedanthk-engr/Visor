# Stage 7 review: stand-out features

**Verdict:** the features work in sim, and on Mock where relevant. Clips of Theatre, What-If, the intrusion hold and Judge Mode are in `outputs/`
(`demo_v5_*.mp4`). The offline bundle passed its clean-install test (`results/v5/bundle_test.json`).

| # | Feature | Where | Evidence |
|---|---|---|---|
| 1 | What-If Explorer | `scripts/whatif.py`, `/api/whatif`, workspace (`\`) | Picks a decision, then runs the chosen action and the best variant of every other action for 16 steps from one MuJoCo snapshot. Each option shows the world model's prediction (ring) against physics (dot), the score terms, and what really happened. The e2e test `test_whatif_forks_a_decision` runs it from the UI; test seeds are refused. |
| 2 | Imagination Theatre | workspace (`=`), `#/theatre?solo=1`, pop-out window | Big state pill, imagined futures grouped by action, narration line, surprise pulse, S–XL type and high contrast. e2e `test_theatre_shows_a_live_run`. |
| 3 | Twin Divergence Monitor | `visor/hw/twin.py`, `upgrades.twin_lockstep`, `twin_surprise_mm: 40`; Operate panel | An ideal twin replays every command sent to the Mock/real arm. At each decision it reports per-link and per-cube divergence, then re-seeds from what was measured. A cube more than 40 mm off counts as a surprise (look again, replan). Mock A/B on the same seeds, twin off → on: sorts 3/0/3/3 → 3/2/3/3. Divergence: links p50 ~1 mm, p95 1.4–6.4 mm; cubes p50 ~1 mm, p95 4–17 mm. `tests/test_twin.py` checks that an undisturbed world agrees within 3 mm, and that a blocked arm and a pushed cube are reported. |
| 4 | Per-trial scorecards | `scripts/make_scorecards.py`, inside `judge_pack/scorecards.pdf` | A cover page per session, then one page per trial: outcome, final overhead picture, decision timeline (setup span, surprise ticks), key decisions with prediction error, latency, safety, checkpoint and freeze hashes, and a QR code to the trial video. |
| 5 | Uncertainty heat-map | `scripts/uncertainty_map.py`, `/api/uncertainty`, World model workspace | Ensemble disagreement if a cube lay at each 2 cm cell of the table, using the planner's own reach/descend actions. The model is unsure near the reach limit and inside the bins, which is where the Stage 3 contacts happen. |
| 6 | Pre-flight in the app | workspace (`/`), `/api/preflight/run` | The same checks as `scripts/preflight.py`, plus fault rehearsal. With an injected hot servo it showed NOT READY with only the temperature check red. e2e `test_preflight_runs_and_catches_a_fault`. |
| 7 | Offline bundle | `scripts/bundle_offline.py build / test` | Contents: code at HEAD (git archive), model packs, wheels, and offline install scripts. The test unpacks into an empty folder, makes a clean venv, installs with `--no-index`, then runs the Mock pre-flight, a sim decision and the app (checking there is no CDN). The first test found three packages missing from `requirements.txt` (numba, scikit-learn, pillow), now fixed. |

## Thresholds chosen on data, not by feel

- **Twin Divergence panel, joint tracking:** amber at 10°, red at 16°. Free motion in sim has p99 = 8° and p99.9 = 15° (`results/v5/perf/tracking_probe_overhead_only.json`). The first guess of 6°/12° would have shown "Drifting" during normal motion.
- **Panel judges only live runs.** Between runs the command is not meaningful: the first version said "Diverged" while idle.

## Improvement pass

- **Real Data and Pre-flight pages clipped content.** Panels in scrolling pages now take their content height (`grid-auto-rows: max-content`, bodies do not flex).
- **Operate bottom row:** 4 panels were sized for 3.
- **Panel titles:** a title no longer gives way to its subtitle.
- **Scorecard timeline:** the episode summary line had been drawn as a full-width grey bar.
