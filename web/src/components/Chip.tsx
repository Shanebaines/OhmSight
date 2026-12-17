import type { Color } from '../api/types.ts';
import { BAND_COLORS } from '../design/resistorColors.ts';
import { cx } from '../lib/cx.ts';
import { Swatch } from './Swatch.tsx';

export interface ChipProps {
  /** The band color: shown as a swatch and named in text. */
  color: Color;
  /** Text instead of the color's name. */
  label?: string;
  /** A value after the name, such as a digit or a probability. */
  detail?: string;
  className?: string;
}

/** A band chip: a color swatch with the color's name, in DM Mono. */
export function Chip({ color, label, detail, className }: ChipProps) {
  return (
    <span
      className={cx(
        'inline-flex items-center gap-2 rounded-full border border-line bg-surface py-1 pr-3 pl-1.5',
        'font-mono text-xs font-medium text-ink',
        className,
      )}
    >
      <Swatch color={color} className="size-4 rounded-full" />
      <span>{label ?? BAND_COLORS[color].name}</span>
      {detail !== undefined && <span className="text-ink-muted">{detail}</span>}
    </span>
  );
}
