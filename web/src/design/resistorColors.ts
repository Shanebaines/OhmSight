/**
 * The twelve band colors: their names, swatches and meanings (IEC 60062, as
 * in CLAUDE.md). The swatches are data colors for band chips and decode
 * cards, not design tokens; a swatch always comes with the color's name,
 * never alone.
 */
import type { Color, Role } from '../api/types.ts';

export interface BandColor {
  name: string;
  /** A CSS background: a flat color, or a sheen for gold and silver. */
  swatch: string;
  digit: number | null;
  multiplier: string;
  tolerance: string | null;
  tempco: string | null;
}

export const BAND_COLORS: Record<Color, BandColor> = {
  black: {
    name: 'Black',
    swatch: '#1c1c1e',
    digit: 0,
    multiplier: '×1',
    tolerance: null,
    tempco: null,
  },
  brown: {
    name: 'Brown',
    swatch: '#7a4a2a',
    digit: 1,
    multiplier: '×10',
    tolerance: '±1%',
    tempco: '100 ppm/K',
  },
  red: {
    name: 'Red',
    swatch: '#c62f2f',
    digit: 2,
    multiplier: '×100',
    tolerance: '±2%',
    tempco: '50 ppm/K',
  },
  orange: {
    name: 'Orange',
    swatch: '#ee7d22',
    digit: 3,
    multiplier: '×1k',
    tolerance: null,
    tempco: '15 ppm/K',
  },
  yellow: {
    name: 'Yellow',
    swatch: '#f2c12e',
    digit: 4,
    multiplier: '×10k',
    tolerance: null,
    tempco: '25 ppm/K',
  },
  green: {
    name: 'Green',
    swatch: '#2f8f4e',
    digit: 5,
    multiplier: '×100k',
    tolerance: '±0.5%',
    tempco: null,
  },
  blue: {
    name: 'Blue',
    swatch: '#2f62c9',
    digit: 6,
    multiplier: '×1M',
    tolerance: '±0.25%',
    tempco: '10 ppm/K',
  },
  violet: {
    name: 'Violet',
    swatch: '#7b4bb7',
    digit: 7,
    multiplier: '×10M',
    tolerance: '±0.1%',
    tempco: '5 ppm/K',
  },
  grey: {
    name: 'Grey',
    swatch: '#8b9098',
    digit: 8,
    multiplier: '×100M',
    tolerance: '±0.05%',
    tempco: null,
  },
  white: {
    name: 'White',
    swatch: '#f4f4f1',
    digit: 9,
    multiplier: '×1G',
    tolerance: null,
    tempco: null,
  },
  gold: {
    name: 'Gold',
    swatch: 'linear-gradient(135deg, #f0d88a, #c39a36 55%, #8f6c1f)',
    digit: null,
    multiplier: '×0.1',
    tolerance: '±5%',
    tempco: null,
  },
  silver: {
    name: 'Silver',
    swatch: 'linear-gradient(135deg, #f4f6f8, #bcc1c8 55%, #8e949c)',
    digit: null,
    multiplier: '×0.01',
    tolerance: '±10%',
    tempco: null,
  },
};

/** The colors in code order: the ten digits, then gold and silver. */
export const COLOR_ORDER: readonly Color[] = [
  'black',
  'brown',
  'red',
  'orange',
  'yellow',
  'green',
  'blue',
  'violet',
  'grey',
  'white',
  'gold',
  'silver',
];

/** What a band of this color means in this role, such as "4", "×100" or "±5%"; null if it has no meaning there. */
export function bandMeaning(color: Color, role: Role): string | null {
  const band = BAND_COLORS[color];
  switch (role) {
    case 'digit':
      return band.digit === null ? null : String(band.digit);
    case 'multiplier':
      return band.multiplier;
    case 'tolerance':
      return band.tolerance;
    case 'tempco':
      return band.tempco;
  }
}

const ORDINALS = ['1st', '2nd', '3rd'];

/** A role as people say it: "1st digit", "Multiplier", "Tolerance", "Temp. coefficient". */
export function roleLabel(role: Role, digitIndex = 1): string {
  switch (role) {
    case 'digit':
      return `${ORDINALS[digitIndex - 1] ?? `${digitIndex}th`} digit`;
    case 'multiplier':
      return 'Multiplier';
    case 'tolerance':
      return 'Tolerance';
    case 'tempco':
      return 'Temp. coefficient';
  }
}
