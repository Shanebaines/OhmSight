import { describe, expect, it } from 'vitest';

import type { Box } from '../api/types.ts';
import {
  followBox,
  iou,
  MISSES_TO_HIDE,
  NO_TRACK,
  trackBox,
} from './boxFilter.ts';
import { flatSwatch, layoutOverlay, type OverlayInput } from './overlay.ts';
import { overlayBands } from './scene.ts';
import { READ, streamResult } from './streamFixtures.ts';
import {
  isDark,
  isUnsteady,
  meanLuma,
  nextTip,
  NO_TIPS,
  logTip,
} from './tips.ts';

/** Every character 7 px wide. */
const measure = (text: string) => text.length * 7;

const BOX: Box = { left: 100, top: 100, right: 300, bottom: 160 };

function input(overrides: Partial<OverlayInput> = {}): OverlayInput {
  return {
    frame: { width: 640, height: 360 },
    view: { width: 640, height: 360 },
    mirror: false,
    box: BOX,
    detected: BOX,
    bands: [
      { x: 150, y: 130, color: 'yellow', position: 1 },
      { x: 250, y: 130, color: 'gold', position: 4 },
      { x: 200, y: 130, color: 'violet', position: 2 },
    ],
    readout: '4.7 kΩ ±5%',
    status: '3 of 8 in a row',
    locked: false,
    ...overrides,
  };
}

describe('layoutOverlay', () => {
  it('puts a chip per band below the box, left to right, so no leader lines cross', () => {
    const { chips, corners } = layoutOverlay(input(), measure);
    expect(chips.map((chip) => chip.text)).toEqual([
      '1 Yellow',
      '2 Violet',
      '4 Gold',
    ]);
    expect(chips.every((chip) => chip.y > 160)).toBe(true);
    const xs = chips.map((chip) => chip.x);
    expect([...xs].sort((a, b) => a - b)).toEqual(xs);
    // Each line starts on its band.
    expect(chips[0]!.line[0]).toEqual({ x: 150, y: 130 });
    // The corners stand off the box until the reading locks.
    expect(corners).toEqual({ x: 92, y: 92, width: 216, height: 76 });
    expect(layoutOverlay(input({ locked: true }), measure).corners).toEqual({
      x: 100,
      y: 100,
      width: 200,
      height: 60,
    });
  });

  it('mirrors the drawing with the view, but not the text', () => {
    const { chips, corners } = layoutOverlay(input({ mirror: true }), measure);
    expect(corners?.x).toBe(640 - 300 - 8);
    // The gold band (x 250) is now the leftmost.
    expect(chips.map((chip) => chip.text)).toEqual([
      '4 Gold',
      '2 Violet',
      '1 Yellow',
    ]);
    expect(chips[0]!.line[0]).toEqual({ x: 390, y: 130 });
  });

  it('scales from the frame to the view', () => {
    const { corners } = layoutOverlay(
      input({ view: { width: 1280, height: 720 }, locked: true }),
      measure,
    );
    expect(corners).toEqual({ x: 200, y: 200, width: 400, height: 120 });
  });

  it('puts the chips above a box near the bottom', () => {
    const low = { left: 100, top: 300, right: 300, bottom: 350 };
    const { chips } = layoutOverlay(
      input({ box: low, detected: low }),
      measure,
    );
    expect(chips.every((chip) => chip.y + chip.height < 300)).toBe(true);
  });

  it('moves the bands with the steadied box', () => {
    const detected = { left: 104, top: 100, right: 304, bottom: 160 };
    const { chips } = layoutOverlay(input({ detected }), measure);
    expect(chips[0]!.line[0]).toEqual({ x: 146, y: 130 });
  });

  it('keeps the readout off the resistor', () => {
    const top = { left: 0, top: 0, right: 200, bottom: 60 };
    const { readout } = layoutOverlay(
      input({ box: top, detected: top }),
      measure,
    );
    expect(readout!.y).toBeGreaterThan(180);
    expect(readout!.status).toBe('3 OF 8 IN A ROW');
  });

  it('draws no corners or chips without a box', () => {
    const layout = layoutOverlay(input({ box: null }), measure);
    expect(layout.corners).toBeNull();
    expect(layout.chips).toEqual([]);
  });
});

describe('overlayBands', () => {
  it('numbers the bands in reading order, also when read from the other end', () => {
    // The sample is read reversed: the last band in the photo comes first.
    const bands = overlayBands(streamResult(READ, 1));
    expect(READ.value!.orientation).toBe('reversed');
    expect(bands.map((band) => band.position)).toEqual([5, 4, 3, 2, 1]);
    expect(bands.map((band) => band.color)).toEqual([
      'green',
      'brown',
      'orange',
      'red',
      'green',
    ]);
  });
});

describe('flatSwatch', () => {
  it('takes the middle stop of a gradient', () => {
    expect(flatSwatch('#c62f2f')).toBe('#c62f2f');
    expect(
      flatSwatch('linear-gradient(135deg, #f0d88a, #c39a36 55%, #8f6c1f)'),
    ).toBe('#c39a36');
  });
});

describe('box smoothing', () => {
  it('blends a box that moved a little, and jumps to one somewhere else', () => {
    const moved = { left: 110, top: 100, right: 310, bottom: 160 };
    expect(followBox(BOX, moved)).toEqual({
      left: 105,
      top: 100,
      right: 305,
      bottom: 160,
    });
    const elsewhere = { left: 400, top: 200, right: 600, bottom: 260 };
    expect(iou(BOX, elsewhere)).toBe(0);
    expect(followBox(BOX, elsewhere)).toBe(elsewhere);
  });

  it(`keeps the box through a missed frame, and drops it after ${MISSES_TO_HIDE}`, () => {
    let track = trackBox(NO_TRACK, BOX);
    track = trackBox(track, null);
    expect(track.box).toEqual(BOX);
    track = trackBox(track, null);
    expect(track.box).toBeNull();
  });
});

describe('tips', () => {
  const dark = Array.from({ length: 16 }, () => 30);
  const bright = Array.from({ length: 16 }, () => 140);
  const flipping = ['a', 'b', 'a', 'b', 'a', 'b', 'a', 'b', 'a', 'b'];
  const steady = Array.from({ length: 10 }, () => 'a');

  it('measures brightness as the eye sees it', () => {
    expect(meanLuma([255, 255, 255, 255, 0, 0, 0, 255])).toBeCloseTo(127.5);
    expect(meanLuma([0, 255, 0, 255])).toBeCloseTo(0.7152 * 255);
  });

  it('finds a dark picture and a value that keeps changing', () => {
    expect(isDark(dark)).toBe(true);
    expect(isDark(bright)).toBe(false);
    expect(isDark(dark.slice(0, 4))).toBe(false); // too few frames to say
    expect(isUnsteady(flipping)).toBe(true);
    expect(isUnsteady(steady)).toBe(false);
    // No resistor in view is empty, not unsteady.
    expect(isUnsteady([null, null, 'a', null, null, null, 'b', null])).toBe(
      false,
    );
  });

  it('asks for light first, and spaces the tips out', () => {
    expect(nextTip(dark, flipping, NO_TIPS, 0)).toBe('more-light');
    const log = logTip(NO_TIPS, 'more-light', 0);
    expect(nextTip(dark, flipping, log, 5_000)).toBeNull();
    expect(nextTip(dark, flipping, log, 9_000)).toBe('hold-steady');
    expect(nextTip(bright, steady, NO_TIPS, 0)).toBeNull();
  });
});
