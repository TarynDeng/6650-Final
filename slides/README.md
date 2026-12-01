# Slides

| File | What it is |
|---|---|
| `6650_final_presentation.pptx` | **The deck we present on December 2.** Restyled by hand from the generated draft (15 slides, speaker notes on slides 7-15). |
| `6650_draft_generated.pptx` | The draft generated from the committed results (15 slides). Same content as the final deck, with speaker notes on every slide. |

The slide-by-slide plan, with an Owner column for splitting the talk, is in [`docs/presentation.md`](../docs/presentation.md).

**Edit only `6650_final_presentation.pptx` by hand.** If a number changes, update that deck by hand as well; the scripts below only rebuild the draft.

## How the draft is built

Every number and chart in the draft comes from the committed results; nothing is typed in by hand:

```bash
python slides/export_deck_data.py            # results/ -> slides/deck_data.json
cd slides && npm install && npm run build    # deck_data.json -> 6650_draft_generated.pptx
```

`build_deck.js` holds the introduction and method slides, `deck_results.js` the results and closing slides, and `deck_layout.js` the theme, layouts and shared helpers. Rebuilding overwrites `6650_draft_generated.pptx` only, never the final deck.
