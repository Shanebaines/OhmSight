# Web app color contrast

Made by `npm run contrast` in `web/` (`web/scripts/contrast.ts`) from
`web/src/styles/tokens.css`. WCAG 2.2 contrast ratios, rounded down.
Text needs 4.5:1; control outlines, focus rings, icons and meters need
3:1; decoration needs none and is listed to keep its contrast on record.
A translucent color is laid over the one beneath it, as the browser
paints it. `npm run test` fails if a pair is below its minimum or this
report is out of date.

| Foreground | Background | Use | Light | Dark | Needs | Passes |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `--ink` | `--ground` | Body text on the page | 14.51:1 | 14.54:1 | 4.5:1 | yes |
| `--ink` | `--surface` | Body text on a card | 15.86:1 | 12.83:1 | 4.5:1 | yes |
| `--ink` | `--grid-strong` over `--ground` | Body text over a strong grid line | 12.44:1 | 11.80:1 | 4.5:1 | yes |
| `--ink-muted` | `--ground` | Secondary text on the page | 6.03:1 | 6.78:1 | 4.5:1 | yes |
| `--ink-muted` | `--surface` | Secondary text on a card | 6.59:1 | 5.98:1 | 4.5:1 | yes |
| `--ink-muted` | `--grid-strong` over `--ground` | Secondary text over a strong grid line | 5.17:1 | 5.50:1 | 4.5:1 | yes |
| `--main` | `--ground` | Links and the current page in the nav | 10.98:1 | 5.81:1 | 4.5:1 | yes |
| `--main` | `--surface` | Links on a card | 12.00:1 | 5.13:1 | 4.5:1 | yes |
| `--accent-ink` | `--ground` | Copper labels on the page | 5.94:1 | 8.21:1 | 4.5:1 | yes |
| `--accent-ink` | `--surface` | Copper labels on a card | 6.49:1 | 7.25:1 | 4.5:1 | yes |
| `--on-main` | `--main` | Primary button; selected segment | 10.98:1 | 5.81:1 | 4.5:1 | yes |
| `--on-main` | `--main-hover` | Primary button, hovered | 11.51:1 | 6.77:1 | 4.5:1 | yes |
| `--on-accent` | `--accent` | Accent button | 5.32:1 | 8.21:1 | 4.5:1 | yes |
| `--on-accent` | `--accent-hover` | Accent button, hovered | 6.31:1 | 6.12:1 | 4.5:1 | yes |
| `--ink` | `--main-tint` | Info banner; hovered ghost button | 12.51:1 | 10.83:1 | 4.5:1 | yes |
| `--ink` | `--accent-tint` | Warning banner | 13.61:1 | 9.57:1 | 4.5:1 | yes |
| `--ink` | `--danger-tint` | Error banner | 13.24:1 | 10.77:1 | 4.5:1 | yes |
| `--ink-muted` | `--main-tint` | Secondary text in an info banner | 5.20:1 | 5.05:1 | 4.5:1 | yes |
| `--danger` | `--surface` | Error text on a card | 6.33:1 | 5.34:1 | 4.5:1 | yes |
| `--focus` | `--ground` | Focus ring on the page | 10.98:1 | 8.21:1 | 3:1 | yes |
| `--focus` | `--surface` | Focus ring on a card | 12.00:1 | 7.25:1 | 3:1 | yes |
| `--line-strong` | `--surface` | Outline of a control on a card | 4.05:1 | 3.84:1 | 3:1 | yes |
| `--line-strong` | `--ground` | Outline of a control on the page | 3.71:1 | 4.34:1 | 3:1 | yes |
| `--main` | `--surface` | Selected segment; confidence meter fill | 12.00:1 | 5.13:1 | 3:1 | yes |
| `--main` | `--main-tint` | Info banner icon | 9.46:1 | 4.33:1 | 3:1 | yes |
| `--accent-ink` | `--accent-tint` | Warning banner icon | 5.57:1 | 5.40:1 | 3:1 | yes |
| `--danger` | `--danger-tint` | Error banner icon | 5.29:1 | 4.48:1 | 3:1 | yes |
| `--accent` | `--ground` | Viewfinder corners (decoration) | 2.72:1 | 8.21:1 | none | yes |
| `--accent` | `--surface` | Viewfinder corners on a card (decoration) | 2.97:1 | 7.25:1 | none | yes |

All 29 pairs pass in both themes.
