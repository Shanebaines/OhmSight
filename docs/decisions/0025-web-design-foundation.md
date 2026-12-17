# 0025: The web app's colors are theme variables, checked for contrast by its tests

- Date: 2026-12-17
- Status: accepted

## What

`web/` is a React, TypeScript, Vite and Tailwind CSS app. This step builds
its design foundation only.

- **Tokens.** `web/src/styles/tokens.css` holds the intro video's four
  colors per theme as CSS variables, plus tokens mixed from them with
  `color-mix(in oklab, ...)`: tints, hover colors, lines, the grid. Tailwind's
  default palette is switched off, so `bg-main` and `text-ink` are the only
  colors there are, and each follows the theme.
- **Extra tokens.** A few roles have no color in the video:
  - `--danger`, for errors.
  - `--surface`, for cards.
  - `--accent-ink`, copper dark enough for text.
  - `--on-main` and `--on-accent`, text on a filled button.
  - `--focus`, the focus ring.
- **Theme.** `data-theme="light"` or `"dark"` on `<html>`. The choice
  (light, dark or system) is kept in `localStorage`. An inline script in
  `web/index.html` applies it before the first paint. Then `ThemeProvider`
  keeps it in step with the toggle, the system setting and other tabs.
- **Contrast check.** `web/src/design/contrast.ts` reads `tokens.css`,
  works out each color as the browser does (`var()`, `color-mix` in oklab,
  transparency laid over the background) and computes the WCAG ratio of
  each pair in `contrastPairs.ts`. The thresholds:
  - 4.5:1 for text.
  - 3:1 for outlines, focus rings, icons and meters.
  - None for decoration, which is still reported.

  The tests run it for both themes. `npm run contrast` writes
  [reports/web_contrast.md](../../reports/web_contrast.md).
- **Fonts.** Inter and DM Mono come from Fontsource packages and are
  bundled with the app. DM Mono has no Ω, so the mono stack falls back to
  Inter for it.
- **API types.** `scripts/export_openapi.py` saves the service's OpenAPI
  document, with the stream's message schemas added, as
  `web/src/api/openapi.json`. openapi-typescript turns it into
  `web/src/api/schema.ts`. `make api-types` runs both, and tests on each
  side fail when a file is out of date.
- **Motion.**
  - Entrances ease out over 200, 300 or 400 ms (`--duration-*`).
  - Items in a list start 60 ms apart (`--stagger-step`).
  - The viewfinder corners breathe once every 2.4 s.
  - With `prefers-reduced-motion`, animations end at once and loops stop.

  I read the brief's "200-400 ms staggers" as entrances of 200 to 400 ms,
  staggered. With a step of 200 ms or more, the fourth decode card would
  wait about a second.
- **Pinned tools.**
  - ESLint 9.39, because eslint-plugin-jsx-a11y 6.10.2, its latest
    release, supports ESLint 9 at most. npm marks ESLint 9 as maintenance
    only.
  - TypeScript 5.9, because typescript-eslint and openapi-typescript do
    not support TypeScript 6 or 7 yet.
- **Screenshots.** `npm run screenshots` serves the build with
  `vite preview` and drives the installed Edge (or Chrome) through
  playwright-core.
- **Vitest launcher.** `npm run test` starts Vitest through
  `web/scripts/vitest.ts`. On Windows, a terminal in `d:\` instead of
  `D:\`, as VS Code's often is, made Node load Vitest twice
  (`file:///d:/...` and `file:///D:/...`). Every test file then failed with
  "failed to find the current suite". The launcher loads Vitest from its
  real path.

## Why

- The brief's colors are fixed, but the roles a UI needs are not all among
  them. Copper on the light ground is 2.72:1, which is fine for the
  viewfinder corners but fails as text. `--accent-ink` (copper mixed with
  ink) is 5.94:1 there. In the dark theme copper itself is 8.21:1, so
  `--accent-ink` is copper. Numbers from
  [reports/web_contrast.md](../../reports/web_contrast.md); all 29 pairs
  pass in both themes.
- Mixing tokens instead of picking more hex values keeps the palette to the
  video's colors. A change to one of the four colors flows into every tint,
  and the contrast test then shows which pairs it breaks.
- A theme applied by React alone is applied after the first paint, so a
  dark-theme reader would see a white flash on every load.
- Types generated from the service's own schema cannot drift from it
  unnoticed, and the saved snapshot lets the web app build without a
  running service.

## Alternatives rejected

- **Tailwind's `dark:` on `prefers-color-scheme` only**: it cannot follow
  the toggle's choice. The class strategy would work too; a data attribute
  carries "light" as well as "dark".
- **axe-core or a browser check for contrast**: jsdom paints nothing, so
  axe-core cannot measure contrast there, and a browser check needs a
  browser in every test run. Checking the token pairs is exact and runs in
  milliseconds. It does not catch a component that uses a pair not listed;
  the list in `contrastPairs.ts` has to grow with the components.
- **Hand-written API types**: they drift from the service with no warning.
- **Google Fonts**: an outside request on every visit, and the brief asks
  for no CDN.
- **ESLint 10 with the eslint-plugin-jsx-a11y-x fork**: the fork is young.
  Revisit when jsx-a11y supports ESLint 10.
- **Playwright with its own browser**: it downloads a browser onto a disk
  that is nearly full. The installed Edge does the job.
- **Storybook for the component demos**: a large extra toolchain. The
  `/design` page shows every component inside the real app shell and
  themes.

## Consequences

- A new token used for text or a control needs a pair in
  `contrastPairs.ts`. Then run `npm run contrast` and commit the report;
  the tests fail until both are done.
- After a change to the API's models, run `make api-types`.
- CI runs only the Python checks so far. Adding the web checks (`npm ci`,
  lint, test, build) is a follow-up.
- `npm run screenshots` needs Edge or Chrome on the computer.
- Ultralytics' AGPL-3.0 reaches the web app only through the service it
  calls (README, License).
