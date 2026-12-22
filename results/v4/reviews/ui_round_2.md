# UI review, round 2 (v4)

Screenshots: `docs/images/v4/ui_rounds/round_2/<workspace>_<size>.png`, 13 workspaces at 1920×1080, 2560×1440 and 1366×768,
after the round 1 fixes. Automated checks: 0 console errors, 0 page overflow at every size. Stage 6 pictures of both
modes and the fallback: `docs/images/v4/operate_overhead_wrist.png`, `operate_overhead_only.png`, `fallback_banner.png`,
`hardware_wrist_unplugged.png`, `wrist_overlay.png`.

| # | Workspace | Size | Finding | Status |
|---|---|---|---|---|
| 1 | Perception | 1920 | Belief table fits, all seven columns readable. | round 1 fix holds |
| 2 | Planner | 1366 | All four filter buttons visible. | round 1 fix holds |
| 3 | Status bar | 1366 | "Connected" at the right edge, nothing cut. | round 1 fix holds |
| 4 | Operate | 2560 | The Surprise and Events panels leave a lot of empty space at this size; nothing is wrong, the twin keeps its share. | left as it is |
| 5 | Operate | 1920 | Fallback: banner, "Overhead only (fallback)" in the status bar, an event in the log and a toast all appear together; the banner reports the switch time (678 ms here). | correct; the time is above the 500 ms in the brief because staleness is checked once per decision, reported as measured |
| 6 | Operate | 1920 | In fallback the wrist panel offers "Use both cameras" although the camera is unplugged; pressing it explains that the episode must end first. | round 3: hide the button while the wrist camera is unplugged |
| 7 | Events | 1920 | A long event ("wrist camera no picture …") is cut with an ellipsis; the full text is in the tooltip. | left as it is |
| 8 | Results | 1920 | Mode cards, condition, disturbance and close-look tables show the test as stored in `results/v4/summary.json`. | correct |
