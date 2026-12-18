import type { CSSProperties, ReactNode } from 'react';

import { cx } from '../lib/cx.ts';

export type ViewfinderState = 'idle' | 'searching' | 'locked';

export interface ViewfinderCornersProps {
  /**
   * idle: the corners slide in and rest. searching: they also breathe
   * outward and back, once every 2.4 s. locked: they close in on the
   * subject. The state is decoration: show it in words too.
   */
  state?: ViewfinderState;
  /** Length of each bracket's arms: px, or a CSS length such as "clamp(8px, 25%, 24px)". */
  size?: number | string;
  /** Thickness of the brackets, in px. */
  thickness?: number;
  children?: ReactNode;
  className?: string;
}

const CORNERS = [
  'top-left',
  'top-right',
  'bottom-right',
  'bottom-left',
] as const;

/** The copper viewfinder brackets around whatever it holds (styles: src/index.css, .vf-*). */
export function ViewfinderCorners({
  state = 'idle',
  size = 28,
  thickness = 3,
  children,
  className,
}: ViewfinderCornersProps) {
  return (
    <div className={cx('relative', className)}>
      {children}
      <div
        aria-hidden="true"
        className="vf-frame"
        data-state={state}
        style={
          {
            '--vf-size': typeof size === 'number' ? `${size}px` : size,
            '--vf-thickness': `${thickness}px`,
          } as CSSProperties
        }
      >
        {CORNERS.map((corner, index) => (
          <span
            key={corner}
            className="vf-corner"
            data-corner={corner}
            style={{ '--i': index } as CSSProperties}
          />
        ))}
      </div>
    </div>
  );
}
