/** Words and numbers for the result view, from the service's answer. */
import type { Color, Value } from '../api/types.ts';
import { BAND_COLORS } from '../design/resistorColors.ts';
import type { Photo } from './useScan.ts';

/**
 * Split the decoder's text, such as "4.7 kΩ ±5%" or "47 kΩ ±1%, 50 ppm/K",
 * into the value and the rest (tolerance, and temperature coefficient).
 */
export function splitValue(text: string): {
  value: string;
  tolerance?: string;
} {
  const at = text.indexOf(' ±');
  if (at < 0) return { value: text };
  return { value: text.slice(0, at), tolerance: text.slice(at + 1) };
}

/** A share of the decoder's score as a percentage: "50%", "0.5%", "< 0.1%". */
export function shareText(score: number): string {
  const percent = score * 100;
  if (percent > 0 && percent < 0.1) return '< 0.1%';
  return `${Number(percent.toFixed(1))}%`;
}

/**
 * The equation line: the digits times the multiplier, then the tolerance,
 * such as "47 × 100 = 4,700 Ω, tolerance ±5%". The decoder writes the first
 * part (the multiplier step's equation).
 */
export function equationLine(value: Value): string {
  const multiplier = value.steps.find((step) => step.role === 'multiplier');
  const parts = [multiplier?.equation ?? value.text];
  const hasToleranceBand = value.steps.some(
    (step) => step.role === 'tolerance',
  );
  parts.push(
    `tolerance ±${value.tolerance_percent}%${hasToleranceBand ? '' : ' (no tolerance band)'}`,
  );
  if (value.tempco_ppm_per_k !== null) {
    parts.push(`${value.tempco_ppm_per_k} ppm/K`);
  }
  return parts.join(', ');
}

/** The colors in words: "Yellow, violet, red, gold". */
export function colorList(colors: readonly Color[]): string {
  const names = colors.map((color) => BAND_COLORS[color].name.toLowerCase());
  const text = names.join(', ');
  return text.charAt(0).toUpperCase() + text.slice(1);
}

/** What a photo shows, for screen readers. */
export function photoAlt(photo: Photo): string {
  return photo.sample?.alt ?? `Your photo, ${photo.name}`;
}

/** The digit number of each step (1, 2, 3 for digit bands; undefined for the rest). */
export function digitIndexes(value: Value): (number | undefined)[] {
  let digits = 0;
  return value.steps.map((step) =>
    step.role === 'digit' ? (digits += 1) : undefined,
  );
}
