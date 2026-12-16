# UI round 3

Screens: `docs/images/v3/ui_rounds/round_3/`, same set as round 2 at all three sizes, after the fixes.

- No console errors and no page overflow in any workspace at any size.
- Every step of Present moves the twin: candidates, imagined arms, the surprise and the sorted end state are visible.
- After an episode all three cubes read "sorted", with a true error below 1 mm in the pictured run.
- The browser tests pass (8 of 8). A Mock episode started from the app finished normally (3 of 3 cubes).

**Found in this round and fixed:** the last look was published only outside the live runtime, so fix 2 of round 2 did not
work in the app at first.

**Left as it is**
- Safety and Hardware have large empty areas at 2560x1440. Their content is short, and stretching it would not help.
- The labels on the small overhead image can still overlap when two cubes lie within 2 cm of each other.
- The "combined" scene shown here runs at 70 % light. The dark look is the scene, not the theme.
