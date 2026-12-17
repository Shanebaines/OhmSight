/**
 * npm run contrast: the contrast of every token pair, in both themes.
 *
 * Reads src/styles/tokens.css, checks the pairs of
 * src/design/contrastPairs.ts, prints them and writes
 * reports/web_contrast.json and reports/web_contrast.md at the repository
 * root. Exits with 1 if a pair is below its minimum. The tests check the
 * same pairs, and that the committed report is up to date
 * (scripts/contrast.test.ts).
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import {
  checkContrast,
  formatRatio,
  type ContrastResult,
} from '../src/design/contrast.ts';
import { CONTRAST_PAIRS } from '../src/design/contrastPairs.ts';

export const TOKENS_FILE = fileURLToPath(
  new URL('../src/styles/tokens.css', import.meta.url),
);
export const REPORT_JSON = fileURLToPath(
  new URL('../../reports/web_contrast.json', import.meta.url),
);
export const REPORT_MD = fileURLToPath(
  new URL('../../reports/web_contrast.md', import.meta.url),
);

export interface Report {
  results: ContrastResult[];
  json: string;
  markdown: string;
}

/** A ratio rounded down to 2 decimals, as the report shows it. */
function down(ratio: number): number {
  return Math.floor(ratio * 100) / 100;
}

function background(bg: string | readonly string[]): string {
  if (typeof bg === 'string') return `\`${bg}\``;
  return [...bg]
    .reverse()
    .map((name) => `\`${name}\``)
    .join(' over ');
}

/** Check the pairs on the tokens' CSS and build both report files. */
export function buildReport(css: string): Report {
  const results = checkContrast(css, CONTRAST_PAIRS);
  const ratio = (pairIndex: number, theme: 'light' | 'dark') =>
    results.find(
      (r) =>
        r.theme === theme &&
        r.fg === CONTRAST_PAIRS[pairIndex]!.fg &&
        r.bg === CONTRAST_PAIRS[pairIndex]!.bg,
    )!.ratio;
  const rows = CONTRAST_PAIRS.map((pair, i) => ({
    fg: pair.fg,
    bg: pair.bg,
    use: pair.use,
    min: pair.min,
    light: down(ratio(i, 'light')),
    dark: down(ratio(i, 'dark')),
    pass:
      pair.min === null ||
      (ratio(i, 'light') >= pair.min && ratio(i, 'dark') >= pair.min),
  }));
  const failing = rows.filter((row) => !row.pass).length;
  const json =
    JSON.stringify(
      {
        format: 'ohmsight-web-contrast-1',
        made_by: 'npm run contrast in web/ (web/scripts/contrast.ts)',
        tokens: 'web/src/styles/tokens.css',
        pairs: rows,
      },
      null,
      2,
    ) + '\n';
  const table = rows.map(
    (row) =>
      `| \`${row.fg}\` | ${background(row.bg)} | ${row.use} |` +
      ` ${formatRatio(row.light)} | ${formatRatio(row.dark)} |` +
      ` ${row.min === null ? 'none' : `${row.min}:1`} |` +
      ` ${row.pass ? 'yes' : '**no**'} |`,
  );
  const markdown = [
    '# Web app color contrast',
    '',
    'Made by `npm run contrast` in `web/` (`web/scripts/contrast.ts`) from',
    '`web/src/styles/tokens.css`. WCAG 2.2 contrast ratios, rounded down.',
    'Text needs 4.5:1; control outlines, focus rings, icons and meters need',
    '3:1; decoration needs none and is listed to keep its contrast on record.',
    'A translucent color is laid over the one beneath it, as the browser',
    'paints it. `npm run test` fails if a pair is below its minimum or this',
    'report is out of date.',
    '',
    '| Foreground | Background | Use | Light | Dark | Needs | Passes |',
    '| --- | --- | --- | ---: | ---: | ---: | --- |',
    ...table,
    '',
    failing === 0
      ? `All ${rows.length} pairs pass in both themes.`
      : `${failing} of ${rows.length} pairs fail.`,
    '',
  ].join('\n');
  return { results, json, markdown };
}

if (import.meta.main) {
  const report = buildReport(readFileSync(TOKENS_FILE, 'utf8'));
  for (const result of report.results) {
    console.log(
      `${result.pass ? 'ok  ' : 'FAIL'} ${result.theme.padEnd(5)}` +
        ` ${formatRatio(result.ratio).padStart(8)}` +
        ` (needs ${result.min === null ? 'none' : `${result.min}:1`})` +
        `  ${result.fg} on ${typeof result.bg === 'string' ? result.bg : result.bg.join(' + ')}`,
    );
  }
  writeFileSync(REPORT_JSON, report.json);
  writeFileSync(REPORT_MD, report.markdown);
  console.log(`wrote ${REPORT_JSON} and ${REPORT_MD}`);
  process.exitCode = report.results.every((r) => r.pass) ? 0 : 1;
}
