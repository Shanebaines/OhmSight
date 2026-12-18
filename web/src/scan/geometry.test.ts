import { describe, expect, it } from 'vitest';

import type { PredictResponse } from '../api/types.ts';
import readAnswer from './fixtures/answer-read.json';
import noResistorAnswer from './fixtures/answer-no-resistor.json';
import unsureAnswer from './fixtures/answer-unsure.json';
import { boxPercent, levelView, tiltText } from './geometry.ts';

const read = readAnswer as PredictResponse;
const unsure = unsureAnswer as PredictResponse;
const none = noResistorAnswer as PredictResponse;

describe('boxPercent', () => {
  it('places a box as shares of the photo', () => {
    expect(
      boxPercent(
        { left: 64, top: 48, right: 320, bottom: 240 },
        { width: 640, height: 480 },
      ),
    ).toEqual({ left: 10, top: 10, width: 40, height: 40 });
  });
});

describe('levelView', () => {
  it('turns a reversed reading half a turn more, so the bands read left to right', () => {
    const view = levelView(read)!;

    // The decoder read bands 4, 3, 2, 1, 0 (value.orientation reversed).
    expect(view.bands.map((band) => band.index)).toEqual(
      read.value!.steps.map((step) => step.band),
    );
    expect(view.turn).toBeCloseTo(-read.resistor!.rotation_degrees! + 180);
  });

  it('keeps a forward reading in the bands’ own order', () => {
    const view = levelView(unsure)!;

    expect(unsure.value!.orientation).toBe('forward');
    expect(view.bands.map((band) => band.index)).toEqual([0, 1, 2, 3]);
    expect(view.turn).toBeCloseTo(-unsure.resistor!.rotation_degrees!);
  });

  it('crops around every band, with room to spare', () => {
    for (const answer of [read, unsure]) {
      const view = levelView(answer)!;
      for (const band of view.bands) {
        expect(band.x).toBeGreaterThan(0);
        expect(band.x).toBeLessThan(view.width);
        expect(band.y).toBeGreaterThan(view.height * 0.2);
        expect(band.y).toBeLessThan(view.height * 0.8);
      }
      expect(view.width).toBeGreaterThan(view.height);
    }
  });

  it('maps each band center to its place in the crop and back', () => {
    const view = levelView(read)!;
    const turn = (view.turn * Math.PI) / 180;
    for (const band of view.bands) {
      // Undo the turn: crop point -> photo point, as the canvas draws it.
      const dx = band.x - view.width / 2;
      const dy = band.y - view.height / 2;
      const x = view.center.x + dx * Math.cos(-turn) - dy * Math.sin(-turn);
      const y = view.center.y + dx * Math.sin(-turn) + dy * Math.cos(-turn);
      const center = read.bands[band.index]!.center;
      expect(x).toBeCloseTo(center.x, 6);
      expect(y).toBeCloseTo(center.y, 6);
    }
  });

  it('crops the box alone when there are no bands', () => {
    const view = levelView({
      ...read,
      bands: [],
      resistor: {
        box: { left: 0, top: 0, right: 100, bottom: 20 },
        score: 0.9,
        rotation_degrees: 0,
      },
    })!;

    expect([view.width, view.height, view.bands]).toEqual([100, 20, []]);
    expect(view.center).toEqual({ x: 50, y: 10 });
  });

  it('has no view without a resistor or its direction', () => {
    expect(levelView(none)).toBeNull();
    expect(
      levelView({
        ...read,
        resistor: { ...read.resistor!, rotation_degrees: null },
      }),
    ).toBeNull();
  });
});

describe('tiltText', () => {
  it('says how the resistor lies, in words', () => {
    expect(tiltText(-35.09)).toBe('Turned 35° counterclockwise from level');
    expect(tiltText(21.4)).toBe('Turned 21° clockwise from level');
    expect(tiltText(1.2)).toBe('Level');
    expect(tiltText(-89)).toBe('Upright');
  });
});
