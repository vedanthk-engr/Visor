# UI round 2

Screens: `docs/images/v3/ui_rounds/round_2/`: every workspace at 1920x1080, 2560x1440 and 1366x768
(`scripts/ui_shots.py`), plus an opened recording in Replay, each step of Present and the whole Results page
(`scripts/ui_deep.py`). The second group was taken after the first fixes.

| # | Found | Fixed |
|---|---|---|
| 1 | Present: the 3-D twin could stay frozen on the opening pose through the whole story. If the recording was swapped while the model was still loading, the twin kept the old one. | The twin takes the newest recording when it starts. |
| 2 | After an episode the app still showed the belief of the last decision: a sorted cube labelled "held", a "true error" of 56 mm, and imagined arms over an idle robot. | The robot's last look is published, and overlays are cleared when nothing is being planned. |
| 3 | 1366x768: panel title cut to "T..", disturbance buttons and event texts cut off, probability columns of the planner hidden. | Inspector closed by default below 1440 px, hints give way to titles, buttons wrap, the table drops its least useful column. |
| 4 | 1920x1080: the planner's last column was cut. | Narrower columns. |
| 5 | Twin labels covered each other when cubes were close. | Labels stack. |
| 6 | World model: "5 x 58 k parameters". The figure was divided by five twice; the models have 288 k each. | Corrected. |
| 7 | Results: 28 internal run names on one unreadable axis, raw CSV tables with names such as `no_conformal`, columns cut off. | A table of improvement rounds and two tables with plain names. The full list is folded away. |
| 8 | Raw parameter names (dx, dy, dz), log labels such as "carry cube0 bin1". | Written out: "Offset x", "carry red to red bin". |
| 9 | Opening the app during an episode counted decisions from that moment. | Uses the decision number. |
