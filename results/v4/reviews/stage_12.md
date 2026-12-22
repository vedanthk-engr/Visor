# Stage 12 review: reports and docs

* `outputs/report_v4.html` (one file, 2.3 MB, built by `scripts/make_report_v4.py` from stored runs only; it lists missing inputs and
  had none): the mode comparison first, then the wrist camera, colour-only perception before and after, collision calibration,
  fine-tuning per mode, prediction evidence, speed, v1 to v4, gallery, limitations, the way to the real arm.
* `README.md` leads with v4: both modes, `--camera-mode`, test table, speed, the note that `main` and `v2` lack `visor/data/`.
* `PITCH_NOTES.md`: v4 pitch and ten questions, including "Why two camera modes?", "What does the wrist camera change?" and
  "What if the judges allow one camera?".
* `HARDWARE_TODO.md`, `docs/REAL_EVAL_PROTOCOL.md`, `docs/ARCHITECTURE_V4.md`, `DECISIONS.md` cover both modes.

**Checked by reading the report as text:** three errors found and fixed (v3's disturbance result was typed in wrongly as 21/24
instead of 22/24; the fallback was said to be "within 0.5 s"; the collision table was labelled validation instead of held-out).
