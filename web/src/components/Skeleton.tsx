import { cx } from '../lib/cx.ts';

export interface SkeletonProps {
  /** line: a bar of text; block: an image or card; circle: an avatar or swatch. */
  shape?: 'line' | 'block' | 'circle';
  /** Size it with classes, such as "h-4 w-32". */
  className?: string;
}

/**
 * A placeholder while something loads, with a slow sheen that stands still
 * under reduced motion. Hidden from screen readers: put it inside a
 * container with role="status" and a visually hidden "Loading" text.
 */
export function Skeleton({ shape = 'line', className }: SkeletonProps) {
  return (
    <span
      aria-hidden="true"
      className={cx(
        'block skeleton',
        shape === 'circle'
          ? 'rounded-full'
          : shape === 'block'
            ? 'rounded-xl'
            : 'h-3.5 rounded-md',
        className,
      )}
    />
  );
}
