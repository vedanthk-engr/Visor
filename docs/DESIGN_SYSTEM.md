# Mission Control design system

Live reference: open Mission Control at `#/styleguide`. Tokens are in `visor/app/frontend/src/design/tokens.css`,
components in `src/design/ui.tsx`.

## Rules
1. **Red, green and blue belong to cubes and bins.** No chart series, button or badge uses them, so a red square always
   means "the red cube". The one exception is the E-STOP, which is a solid red button with a label.
2. **Cyan means "you can use this", "this is selected" or "this is a prediction".** Measured values are white or grey.
   A chart with both reads without its legend: white happened, cyan was expected.
3. **Every number that changes is JetBrains Mono with tabular figures**, so columns do not jitter. Text is Inter.
4. **Units are always shown**, smaller and dimmer than the value.
5. **State is never colour alone.** Badges carry a word, surprises are also counted, limits are drawn as lines.
6. **Motion explains cause or it is removed.** 120 ms for controls, 200 ms for panels, 600 ms for camera flights.
   `prefers-reduced-motion` turns all of it off.
7. **Empty panels say what will appear and what to do to get it.**

## Tokens
| Token | Value | Use |
|---|---|---|
| `--bg` / `--panel` / `--raised` | #0A0C10 / #11151B / #171C24 | page, panels, controls |
| `--line` / `--line-strong` | #232A35 / #323C4A | hairlines, control borders |
| `--text` / `--text-2` / `--text-3` | #E6EAF0 / #9AA4B2 / #7A8595 | values, sentences, labels (4.9:1 on panels) |
| `--accent` | #3BC8FF | interaction, focus, predictions |
| `--ok` / `--warn` / `--danger` | #3DDC97 / #F5B942 / #FF4D5E | status |
| `--red` / `--green` / `--blue` | #E61414 / #14CC1F / #142EEB | cubes and bins only, same values as the MuJoCo materials |
| `--r` | 6 px | every corner |

Type sizes: 24 page title, 15 section title, 13 text, 12 numbers and labels, 11 only on the 3-D view and the rail.

## Components
`Panel` (title, one-line explanation, actions) · `Seg` (2 to 7 exclusive choices) · `Switch` (with its key) · `Badge` ·
`Cube`, `Bin` · `Live`, `LiveBar` (15 Hz, written to the DOM without React renders) · `Chart` (uPlot, shared cursor) ·
`Spark` · `Bars` · `Table` · `Empty` · `Tip` (hover and focus).

## Performance rules
- 60 Hz data never enters React state. It lives in the feed's ring buffers; `useLive` and the 3-D engine read it.
- React renders only when a decision, an event or the session state changes (about 3 Hz).
- Decoding happens in a Web Worker; camera frames arrive as `ImageBitmap`.
- The 3-D view lowers its pixel ratio before it drops below 50 fps and stops rendering when hidden.

## Keyboard
`Ctrl+K` palette, `?` all shortcuts, `Shift+Space` E-STOP, `Space` pause, `1`–`9` workspaces; the letters next to the
switches toggle twin layers.
