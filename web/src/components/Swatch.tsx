import type { CSSProperties } from 'react';

import type { Color } from '../api/types.ts';
import { BAND_COLORS } from '../design/resistorColors.ts';
import { cx } from '../lib/cx.ts';

export interface SwatchProps {
  color: Color;
  className?: string;
  style?: CSSProperties;
}

/**
 * A band color's swatch. Decorative: whatever shows it also shows the
 * color's name. The outline keeps white visible on light cards and black on
 * dark ones.
 */
export function Swatch({ color, className, style }: SwatchProps) {
  return (
    <span
      aria-hidden="true"
      data-swatch={color}
      className={cx(
        'inline-block shrink-0 border border-line-strong',
        className,
      )}
      style={{ background: BAND_COLORS[color].swatch, ...style }}
    />
  );
}
