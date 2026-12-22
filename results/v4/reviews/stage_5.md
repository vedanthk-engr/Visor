# Stage 5 review: fine-tuning both modes

All rounds on the same 182 validation scenes, accept rule in `DECISIONS.md`. Sources: `results/v4/finetune_<mode>.csv`,
`results/v4/wm_eval/`, `results/v4/self_reset_<mode>.json`.

| Round | Change | Overhead + Wrist | Overhead only | Kept |
|---|---|---|---|---|
| base | v3 world model, v4 planner and perception | **178** | **175** | yes |
| r0 | trained from scratch on v4 data (42 inputs; 57 inputs for the wrist mode as r0w) | 166 / 167 | 168 | no |
| r1f | v3 model fine-tuned on v4 data, learning rate 3e-4 | 170 | 170 | no |
| c1 | v3 model, events calibrated on v4 data, collision veto | 173 | 164 | no |

**Prediction against planning.** The new models predict better on held-out episodes (0.8 s error 17.3 → 14.0 mm with both
cameras, 11.8 → 10.1 mm overhead only) and lose scenes in closed loop, mostly cubes in bin corners and in the wrong bin.
Better average prediction did not mean better choices where it counts. After three rounds without improvement the
fine-tuning stopped (the rule is two).

**Collision calibration.** Isotonic calibration on validation episodes, veto threshold for 5 % false vetoes on validation.
On held-out episodes of the v3 model: AUROC 0.972 / 0.956, true collisions above the threshold 90 % / 79 %, false vetoes
6.9 % / 7.9 % (Overhead + Wrist / Overhead only). The 5 % target holds on validation, not quite on held-out episodes; we report
it as measured. Used as a veto in the planner it cost scenes (above), so it is not used. The safety filter is unchanged.

**Self-reset.** 30 of 30 scenes per mode: bins emptied, cubes then sorted again (v3: 7 of 10).

**Not done.** No DAgger collection rounds beyond r0 (stopped by the rule), no distilled student, no separate pause round:
the pause is measured in Stage 8 and reported as it is.

**Improvement pass.** None of the candidates was kept; the decisions are recorded in `DECISIONS.md`.
