# Stage 10 — Mission Control v5 polish

## Built
- New pages: Judge, Imagination Theatre, What-If, Real Data, Pre-flight; all in the rail, the command palette, the shortcuts and the help.
- Safety: red hold banner on every page except the story (reason, button, key C), detected region drawn on the overhead picture, stop devices,
  speed profile, three separate counters, list of guard events. A confirmation is only a request; the control loop acts on it.
- Run state always visible (SIM / MOCK / SHADOW / SLOW / REAL), padlock for the freeze, camera mode, trial id.
- Projector: Judge text at 100 / 125 / 150 %, high contrast, Theatre with its own sizes.
- Results page opens with v5 (read from `results/v5/summary.json`); the story has two new chapters (What-If and Theatre; hand detection and twin).

## Review round 1 (1920x1080, 1366x768, 1280x720; 16 pages, live run)
| Found | Fixed |
|---|---|
| 1366: "Running" hidden behind E-STOP | shorter seed field; below 1330 px the speed selector goes away |
| Safety page said "No safety events" during a hold | guard events are listed |
| Theatre: message covered the headline | messages at the top in full-screen views |
| Judge: last scoreboard column cut off, freeze name broke into two lines | wider panel, name shortened, hash always visible |
| Real Data: card values ran over the edge | wider cards, long names shortened |
| Settings, Perception at 1280: last column cut off | tighter tables on narrow screens |
| Results: camera switch stretched over the whole width | natural width |

No page error and no console error at any size.

## Tests
`tests/e2e/test_app.py`: 23 tests, every v5 page included. All pass.
