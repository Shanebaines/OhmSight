// @vitest-environment node
import { readFileSync } from 'node:fs';

import { expect, it } from 'vitest';

import { OPENAPI_FILE, SCHEMA_FILE, generate } from './api-types.ts';

it('src/api/schema.ts is up to date with src/api/openapi.json', async () => {
  const expected = await generate(readFileSync(OPENAPI_FILE, 'utf8'));

  expect(
    readFileSync(SCHEMA_FILE, 'utf8').replace(/\r\n/g, '\n'),
    'src/api/schema.ts is out of date: run make api-types (or npm run api:types)',
  ).toBe(expected);
});
