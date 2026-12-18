import { describe, expect, it } from 'vitest';

import { liveReducer, NO_READING, readoutOf } from './reading.ts';
import { NO_RESISTOR, READ, streamResult, UNSURE } from './streamFixtures.ts';

const VALUE = '5.23 kΩ ±0.5%';
const GUESS = '13 Ω ±1%';

describe('the live reading', () => {
  it('shows nothing before a value is voted', () => {
    const reading = liveReducer(NO_READING, {
      type: 'result',
      result: streamResult(NO_RESISTOR, 1),
    });
    expect(readoutOf(reading)).toBeNull();
  });

  it('follows the voted value, with the details of the last frame that read it', () => {
    let reading = liveReducer(NO_READING, {
      type: 'result',
      result: streamResult(READ, 1, { streak: 3 }),
    });
    // This frame read another value; the vote still favors the first one.
    reading = liveReducer(reading, {
      type: 'result',
      result: streamResult(UNSURE, 2, { value: VALUE, streak: 1 }),
    });

    expect(readoutOf(reading)).toEqual({
      text: VALUE,
      confidence: READ.confidence!.overall,
      unsure: false,
      colors: READ.value!.colors,
      locked: false,
      streak: 1,
      lockAfter: 8,
    });
  });

  it('freezes on the answer the service locked, and ignores later ones', () => {
    let reading = liveReducer(NO_READING, {
      type: 'result',
      result: streamResult(READ, 7, { streak: 7 }),
    });
    const lockedOn = streamResult(READ, 8, { streak: 8, locked: true });
    reading = liveReducer(reading, { type: 'result', result: lockedOn });
    expect(reading.locked).toBe(lockedOn);

    const later = liveReducer(reading, {
      type: 'result',
      result: streamResult(UNSURE, 9, { value: GUESS }),
    });

    expect(later).toBe(reading);
    expect(readoutOf(later)).toMatchObject({
      text: VALUE,
      locked: true,
      streak: 8,
    });
  });

  it('does not lock on no value', () => {
    const reading = liveReducer(NO_READING, {
      type: 'result',
      result: streamResult(NO_RESISTOR, 1, { locked: true }),
    });
    expect(reading.locked).toBeNull();
  });

  it('reads afresh after "Scan again"', () => {
    const locked = liveReducer(NO_READING, {
      type: 'result',
      result: streamResult(READ, 8, { streak: 8, locked: true }),
    });
    const again = liveReducer(locked, { type: 'scan-again' });
    expect(again).toEqual(NO_READING);

    const next = liveReducer(again, {
      type: 'result',
      result: streamResult(UNSURE, 1),
    });
    expect(readoutOf(next)).toMatchObject({
      text: GUESS,
      unsure: true,
      locked: false,
    });
  });
});
