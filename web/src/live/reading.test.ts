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
    });
  });

  it("does not stop at the service's lock: the picture decides, not the vote", () => {
    let reading = liveReducer(NO_READING, {
      type: 'result',
      result: streamResult(READ, 8, { streak: 8, locked: true }),
    });
    reading = liveReducer(reading, {
      type: 'result',
      result: streamResult(UNSURE, 9),
    });
    expect(readoutOf(reading)).toMatchObject({ text: GUESS, unsure: true });
  });

  it('reads afresh after a clear', () => {
    const before = liveReducer(NO_READING, {
      type: 'result',
      result: streamResult(READ, 4),
    });
    const cleared = liveReducer(before, { type: 'clear' });
    expect(cleared).toEqual(NO_READING);
    expect(readoutOf(cleared)).toBeNull();
  });
});
