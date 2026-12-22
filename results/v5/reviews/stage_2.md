# Stage 2 - Pause and smoother motion

## Built
- `upgrades.early_look_hw`: `StreamHardwareBackend` keeps the last 100 ms of a chunk running while the agent looks and plans (Mock lock-step; real arm: a drain thread, every command through RealSafety).
- `upgrades.pipeline_fresh`: plan ahead during grasp and release chunks too, checked against the fresh look.
- `upgrades.surprise_fresh_once`: no second look when the surprising look was already fresh.
- All three are keys that `config_v4.yaml` does not have, so v4 replays unchanged.

## Results
- Breakdown and table: `results/v5/perf/pause_breakdown.md`.
- **The <= 50 ms p95 target is missed:** 51 ms (`overhead_only`) and 63-65 ms (`overhead_wrist`) without rendering, in sim and Mock. The median on Mock fell from 54 / 40 ms to 0.
- In sim the keys change nothing measurable; the gain is on the hardware path only.
- Validation, keys on and off: 169/170 sorted each, so the keys stay on.
- Live runtime, two episodes per mode (`runtime_<mode>.json`): 30 pictures/s per camera, control jitter p95 3.1 ms, decision p95 49-54 ms.

## Critique
1. The p95 comes from chunk changes after a grasp or a release, where the arm has to wait for a fresh look. That is about one in five.
2. The sample is small (94-174 pauses per cell), so differences of a few ms in the p95 are noise.
3. Nothing here is measured on the real arm.
