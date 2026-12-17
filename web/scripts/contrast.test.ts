// @vitest-environment node
import { readFileSync } from 'node:fs';

import { expect, it } from 'vitest';

import {
  REPORT_JSON,
  REPORT_MD,
  TOKENS_FILE,
  buildReport,
} from './contrast.ts';

it('the committed contrast report is up to date with the tokens', () => {
  const report = buildReport(readFileSync(TOKENS_FILE, 'utf8'));

  expect(
    readFileSync(REPORT_JSON, 'utf8').replace(/\r\n/g, '\n'),
    'reports/web_contrast.json is out of date: run npm run contrast in web/',
  ).toBe(report.json);
  expect(
    readFileSync(REPORT_MD, 'utf8').replace(/\r\n/g, '\n'),
    'reports/web_contrast.md is out of date: run npm run contrast in web/',
  ).toBe(report.markdown);
  expect(report.markdown).toContain('pairs pass in both themes.');
});
