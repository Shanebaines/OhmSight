import { useId, type HTMLAttributes, type ReactNode } from 'react';

import { cx } from '../lib/cx.ts';

export interface CardProps extends Omit<HTMLAttributes<HTMLElement>, 'title'> {
  /** The card's heading; it also names the card for screen readers. */
  title?: ReactNode;
  /** A short copper label above the title, in DM Mono. */
  eyebrow?: ReactNode;
  description?: ReactNode;
  /** Controls at the right of the heading. */
  actions?: ReactNode;
  headingLevel?: 2 | 3 | 4;
}

/** A raised surface on the bench mat. With a title it is a named section. */
export function Card({
  title,
  eyebrow,
  description,
  actions,
  headingLevel = 3,
  className,
  children,
  ...rest
}: CardProps) {
  const headingId = useId();
  const Heading = `h${headingLevel}` as const;
  const Element = title ? 'section' : 'div';
  const hasHeader =
    title !== undefined || eyebrow !== undefined || actions !== undefined;
  return (
    <Element
      aria-labelledby={title ? headingId : undefined}
      className={cx(
        'rounded-2xl border border-line bg-surface p-5 shadow-card sm:p-6',
        className,
      )}
      {...rest}
    >
      {hasHeader && (
        <div className="mb-5 flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0">
            {eyebrow !== undefined && (
              <p className="label-mono text-accent-ink">{eyebrow}</p>
            )}
            {title !== undefined && (
              <Heading
                id={headingId}
                className="mt-1 text-lg leading-tight font-extrabold tracking-tight"
              >
                {title}
              </Heading>
            )}
            {description !== undefined && (
              <p className="mt-1.5 max-w-prose text-sm text-ink-muted">
                {description}
              </p>
            )}
          </div>
          {actions}
        </div>
      )}
      {children}
    </Element>
  );
}
