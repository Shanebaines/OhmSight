import { useId, type ReactNode } from 'react';

import { cx } from '../lib/cx.ts';

export interface SegmentOption<T extends string> {
  value: T;
  label: string;
  icon?: ReactNode;
}

export interface SegmentedControlProps<T extends string> {
  /** What the choice is about; shown above, or only to screen readers with hideLegend. */
  legend: string;
  hideLegend?: boolean;
  options: readonly SegmentOption<T>[];
  value: T;
  onChange: (value: T) => void;
  /** Classes for each option's text, such as "max-sm:sr-only" to show only icons on phones. */
  labelClassName?: string;
  className?: string;
}

/**
 * One choice among a few, side by side. Built on native radio buttons, so
 * Tab enters the group, the arrow keys move the choice, and screen readers
 * announce it as a radio group. The chosen segment is filled with the main
 * color (3:1 against the card in both themes).
 */
export function SegmentedControl<T extends string>({
  legend,
  hideLegend = false,
  options,
  value,
  onChange,
  labelClassName,
  className,
}: SegmentedControlProps<T>) {
  const name = useId();
  const legendId = useId();
  return (
    <div className={className}>
      {!hideLegend && (
        <span id={legendId} className="mb-2 block label-mono text-ink-muted">
          {legend}
        </span>
      )}
      <div
        role="radiogroup"
        aria-labelledby={hideLegend ? undefined : legendId}
        aria-label={hideLegend ? legend : undefined}
        className="inline-flex gap-1 rounded-xl border border-line-strong bg-surface p-1"
      >
        {options.map((option) => (
          <label
            key={option.value}
            className={cx(
              'flex cursor-pointer items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-semibold text-ink-muted',
              'transition-colors duration-200 ease-out-soft hover:text-ink',
              'has-checked:bg-main has-checked:text-on-main',
              'has-focus-visible:outline-2 has-focus-visible:outline-offset-2 has-focus-visible:outline-focus',
            )}
          >
            <input
              type="radio"
              className="sr-only"
              name={name}
              value={option.value}
              checked={option.value === value}
              onChange={() => onChange(option.value)}
            />
            {option.icon}
            <span className={labelClassName}>{option.label}</span>
          </label>
        ))}
      </div>
    </div>
  );
}
