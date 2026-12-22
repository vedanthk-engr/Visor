# Stage 4 review: wrist-informed planning

182 validation scenes (val60, std14, dist, dist2, wrist, wrist2), v3 world model with the v4 planner, Overhead + Wrist
unless said otherwise. Source: `results/v4/wrist_features.csv`.

| Setting | Scenes sorted | Unseen | Disturbed | Close look | Contact steps | Mean time | Kept |
|---|---|---|---|---|---|---|---|
| All wrist uses on | 178/182 | 74 | 45 | 59 | 1487 | 23.2 s | |
| Fusion off | 176/182 | 73 | 47 | 56 | 2873 | 26.3 s | yes |
| Refine off | 175/182 | 74 | 44 | 57 | 1522 | 24.4 s | yes |
| Release gate off | 177/182 | 74 | 45 | 58 | 1627 | 23.2 s | yes |
| Grasp check off | 178/182 | 74 | 46 | 58 | 1470 | 22.3 s | **no** (switched off) |
| Overhead only (own run) | 175/182 | 74 | 44 | 57 | 2296 | 25.9 s | |

**What it shows.** Wrist fusion is the use that matters most: without it, contact nearly doubles and three
"close look" scenes are lost. The release gate and refine each save one to three scenes. The grasp check adds nothing the
touch classifier does not already give, so it is switched off.

**Modality comparison (42 or 57 model inputs).** Same v4 data, same training: H16 error 14.0 mm (42 inputs) against 13.9 mm
(57), collision AUROC 0.975 against 0.978 on held-out episodes. In closed loop both lost to the v3 model (166 and 167 of 182
against 178). The wrist camera therefore acts through the planner, and both modes use 42 inputs.

**Weak points**
* Differences of one to three scenes out of 182 are within chance one at a time. The pattern (every use but one loses scenes) is
  more convincing than any single row.
* The scenes are simulated; the wrist picture has the simulated lens and noise of the U20CAM, not its real glare.

**Improvement pass.** The grasp check was switched off in `config.yaml` (accept rule: same scenes, less contact and time).
