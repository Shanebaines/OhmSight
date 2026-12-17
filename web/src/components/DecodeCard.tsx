import type { CSSProperties } from 'react';

import type { Color, Role } from '../api/types.ts';
import {
  BAND_COLORS,
  bandMeaning,
  roleLabel,
} from '../design/resistorColors.ts';
import { cx } from '../lib/cx.ts';
import { Swatch } from './Swatch.tsx';

export interface DecodeCardProps {
  /** The band's place in reading order, from 1. */
  band: number;
  color: Color;
  role: Role;
  /** Which digit, for a digit band: 1, 2 or 3. */
  digitIndex?: number;
  /** What the band means here; by default from the color code ("4", "×100", "±5%"). */
  meaning?: string;
  /** The color classifier's probability for this color, 0 to 1. */
  probability?: number;
  className?: string;
  style?: CSSProperties;
}

/**
 * One band of a reading: its swatch, color name, what it means (the digit,
 * multiplier or tolerance) and its role.
 */
export function DecodeCard({
  band,
  color,
  role,
  digitIndex,
  meaning,
  probability,
  className,
  style,
}: DecodeCardProps) {
  const name = BAND_COLORS[color].name;
  const value = meaning ?? bandMeaning(color, role) ?? '–';
  return (
    <div
      className={cx(
        'flex min-w-0 flex-col rounded-xl border border-line bg-surface p-3 shadow-card',
        className,
      )}
      style={style}
    >
      <Swatch color={color} className="h-10 w-full rounded-md" />
      <p className="mt-3 label-mono text-ink-muted">Band {band}</p>
      <p className="mt-1 text-sm font-bold">{name}</p>
      <p className="mt-2 font-mono text-3xl leading-none font-medium tracking-tight">
        {value}
      </p>
      <p className="mt-2 text-sm text-ink-muted">
        {roleLabel(role, digitIndex)}
      </p>
      {probability !== undefined && (
        <p className="mt-1 font-mono text-xs text-ink-muted">
          p = {probability.toFixed(2)}
        </p>
      )}
    </div>
  );
}
