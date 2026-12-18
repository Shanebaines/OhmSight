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
  /** row: a pill; stack: the swatch above the text, for a narrow column. */
  layout?: 'row' | 'stack';
  className?: string;
}

/** A band chip: a color swatch with the color's name, in DM Mono. */
export function Chip({
  color,
  label,
  detail,
  layout = 'row',
  className,
}: ChipProps) {
  return (
    <span
      className={cx(
        'inline-flex items-center border border-line bg-surface font-mono text-xs font-medium text-ink',
        layout === 'row'
          ? 'gap-2 rounded-full py-1 pr-3 pl-1.5'
          : 'flex-col gap-1 rounded-xl px-2 py-1.5 text-center',
        className,
      )}
    >
      <Swatch color={color} className="size-4 rounded-full" />
      <span>{label ?? BAND_COLORS[color].name}</span>
      {detail !== undefined && <span className="text-ink-muted">{detail}</span>}
    </span>
  );
}
