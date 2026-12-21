# Limitations (read by scripts/make_report_v4.py)

- Nothing has run on a physical SO-101. Everything is simulation or Mock hardware; the webcam and wrist pictures are simulated with lens, noise, exposure drift, blur and JPEG, but not glare, printed colours or a wobbling mount.
- The test cannot tell the two camera modes apart, and neither mode beats the scripted rules. The unseen scenes are too easy to separate any two systems (all at 25/25).
- With the wrist camera the arm had more unwanted contact in the close-look scenes (769 against 297 steps of 0.05 s), although it sorted the same scenes.
- Models trained or fine-tuned on v4 data predicted better (0.8 s error 17 → 14 mm) but sorted fewer validation scenes. Both modes use v3's world model with the v4 planner and perception.
- The calibrated collision veto (90 % / 79 % of collisions above the threshold at 7-8 % false vetoes on held-out episodes) cost validation scenes and is not used.
- The pause between moves is 112 / 108 ms at the 95th percentile, against a 50 ms target.
- The fallback switches 0.4 to 0.8 s after the last wrist picture, because the picture's age is checked once per decision; the target was 0.5 s.
- A seed mistake before the test rendered scenes 995000-995110 and 996000-996110 in a perception check; the test therefore starts at 995200 (DECISIONS.md).
