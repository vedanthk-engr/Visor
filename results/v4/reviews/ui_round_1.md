# UI review, round 1 (v4)

Screenshots: `docs/images/v4/ui_rounds/round_1/<workspace>_<size>.png`, 13 workspaces at 1920×1080 and 1366×768,
taken with `scripts/ui_shots.py` during a live Overhead + Wrist episode (seed 990005, validation).
Automated checks during the shots: 0 console errors, 0 elements wider than their panel.

## Findings, by looking at every picture

| # | Workspace | Size | Finding | Fix |
|---|---|---|---|---|
| 1 | Perception | 1920 | The belief table's last column ("True error") is cut off when the wrist column is shown. | Shorter headers with tooltips ("Unseen", "Wrist shift", "Error"), "looks" unit dropped from cells, camera/table split 62/38 → 56/44. |
| 2 | Planner | 1366 | The decision filter's fourth button ("Wrist") is clipped in the narrow left panel. | Tighter button padding when the panel is narrower than 280 px. |
| 3 | Status bar | 1366 | The process dots and "Connected" run off the right edge. | Process dots hidden below 1500 px wide (they are in Settings too); "Connected" stays right-aligned. |
| 4 | Hardware | 1920 | Calibration step 6 is below the fold while the Servos panel underneath is half empty. | Left split 56/44 → 66/34. |
| 5 | Operate, Planner | all | A carry towards another cube's bin ("Carry red to the green bin") is shown without explanation; the planner re-decides after the first part of a move, so such a carry is a direction, not a destination, but a viewer cannot know that. | The "why" sentence says so whenever the chosen carry points at another bin. The behaviour itself is left as it is (the bin is chosen by scoring, by design since v2). |
| 6 | Twin | 1920 | Fine: overlays panel, camera insets and labels readable. | – |
| 7 | Present | 1920 | Fine; the hero frame is a recorded episode and says so. | – |
| 8 | Telemetry, Safety, Replay, Model, Results, Settings | 1366 | Fine; long tables scroll inside their panel, nothing overlaps. | – |

Round 2 repeats the shots at 1920×1080, 2560×1440 and 1366×768 after these fixes.
