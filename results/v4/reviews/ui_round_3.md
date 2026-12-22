# UI review, round 3 (v4, final)

Screenshots: `docs/images/v4/ui_rounds/round_3/<workspace>_<size>.png`, 13 workspaces at 1920×1080, 2560×1440 and 1366×768,
plus `operate_only_1920x1080.png` (Overhead only). Automated checks: 0 console errors, 0 page overflow at every size.
16 browser tests pass (`tests/e2e/test_app.py`, both modes). The 30-minute soaks of Stage 8 ran Mission Control through every
workspace in each mode with 0 console errors (`results/v4/perf/soak_<mode>.json`).

| # | Workspace | Finding | Fix |
|---|---|---|---|
| 1 | Hardware | "Clean slow episodes so far" showed 0 / 3 after the Mock rehearsal had unlocked normal speed: the page looked for `unlock.json`, the Mock rig writes `mock/unlock.json`. | Reads the real file first, else the Mock one, and says "(Mock rig)". Shows 13 / 3 now. |
| 2 | Operate (Overhead only) | Wrist panel explains the mode and offers "Use both cameras"; decision panel, events and twin unchanged. | – |
| 3 | Operate 1366 | Two cameras, decision and release gate ("lands inside, 19 mm free") readable at the smallest size. | – |
| 4 | Hardware 1366 | The speed-gate panel scrolls; its counter is below the fold at this size. | left as it is (scrolls inside the panel) |

Round 2's open item (the "Use both cameras" button while the wrist camera is unplugged) was fixed before this round.
