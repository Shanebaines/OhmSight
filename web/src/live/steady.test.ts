import { describe, expect, it } from 'vitest';

import type { Box } from '../api/types.ts';
import {
  isSteady,
  NOT_FOUND,
  SAME_PLACE_IOU,
  STEADY_FRAMES,
  steadyAfter,
  type Steady,
} from './steady.ts';

const BOX: Box = { left: 100, top: 100, right: 300, bottom: 160 };

function shifted(box: Box, dx: number, dy = 0): Box {
  return {
    left: box.left + dx,
    top: box.top + dy,
    right: box.right + dx,
    bottom: box.bottom + dy,
  };
}

function run(boxes: (Box | null)[]): Steady {
  return boxes.reduce<Steady>(steadyAfter, NOT_FOUND);
}

describe('taking the picture once the resistor is steadily found', () => {
  it(`is steady after ${STEADY_FRAMES} answers in a row with the resistor in place`, () => {
    const almost = run(Array.from({ length: STEADY_FRAMES - 1 }, () => BOX));
    expect(almost.count).toBe(STEADY_FRAMES - 1);
    expect(isSteady(almost)).toBe(false);

    const steady = steadyAfter(almost, BOX);
    expect(steady).toEqual({ box: BOX, count: STEADY_FRAMES });
    expect(isSteady(steady)).toBe(true);
  });

  it('allows the small shifts of a hand-held resistor', () => {
    const boxes = Array.from({ length: STEADY_FRAMES }, (_, i) =>
      shifted(BOX, i * 6, i % 2 === 0 ? 4 : -4),
    );
    expect(isSteady(run(boxes))).toBe(true);
  });

  it('starts again when the resistor moves away', () => {
    const before = run([BOX, BOX, BOX, BOX]);
    const moved = steadyAfter(before, shifted(BOX, 150));
    expect(moved.count).toBe(1);
  });

  it(`counts the same place from an overlap of ${SAME_PLACE_IOU}`, () => {
    // 200 wide, moved 66 to the right: overlap 134 / 266, just over a half.
    expect(steadyAfter(run([BOX]), shifted(BOX, 66)).count).toBe(2);
    // Moved 70: 130 / 270, under a half.
    expect(steadyAfter(run([BOX]), shifted(BOX, 70)).count).toBe(1);
  });

  it('starts again after an answer without a resistor', () => {
    const before = run([BOX, BOX, BOX, BOX, BOX]);
    expect(steadyAfter(before, null)).toEqual(NOT_FOUND);
    expect(run([BOX, BOX, BOX, null, BOX]).count).toBe(1);
  });
});
