import { useId, type CSSProperties, type ReactNode } from 'react';

import { confidenceLevel, confidencePercent } from '../design/confidence.ts';
import { cx } from '../lib/cx.ts';
import { WarningIcon } from './icons.tsx';

export interface ReadoutProps {
  /** The value, such as "4.7 kΩ". */
  value: string;
  /** The tolerance, such as "±5%". */
  tolerance?: string;
  /** The overall confidence, 0 to 1. */
  confidence: number;
  /** The decoder is unsure of this reading (value.unsure). */
  unsure?: boolean;
  label?: string;
  /** A line under the value, such as the colors read. */
  caption?: ReactNode;
  /** Announce a change of the readout to screen readers (aria-live="polite"). */
  live?: boolean;
  /** Controls at the right of the label, such as a copy button. */
  actions?: ReactNode;
  className?: string;
  style?: CSSProperties;
}

/**
 * The large readout: the value and tolerance, with a confidence meter whose
 * level is also written out, so it never rests on the bar's length or color.
 */
export function Readout({
  value,
  tolerance,
  confidence,
  unsure = false,
  label = 'Resistance',
  caption,
  live = false,
  actions,
  className,
  style,
}: ReadoutProps) {
  const labelId = useId();
  const meterId = useId();
  const percent = confidencePercent(confidence);
  const level = confidenceLevel(confidence);
  return (
    <section
      aria-labelledby={labelId}
      aria-live={live ? 'polite' : undefined}
      aria-atomic={live ? true : undefined}
      className={cx(
        'rounded-2xl border border-line bg-surface p-6 shadow-card sm:p-8',
        className,
      )}
      style={style}
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <p id={labelId} className="label-mono text-accent-ink">
          {label}
        </p>
        {actions}
      </div>
      <p className="mt-3 flex flex-wrap items-baseline gap-x-4 gap-y-1 font-mono">
        <span className="text-5xl leading-none font-medium tracking-tight sm:text-7xl">
          {value}
        </span>
        {tolerance !== undefined && (
          <span className="text-2xl text-ink-muted sm:text-3xl">
            {tolerance}
          </span>
        )}
      </p>
      {caption !== undefined && (
        <p className="mt-3 text-sm text-ink-muted">{caption}</p>
      )}
      <div className="mt-6">
        <div className="flex items-baseline justify-between gap-4 text-sm">
          <span id={meterId} className="font-semibold">
            Confidence
          </span>
          <span className="font-mono">
            {percent}% · {level}
          </span>
        </div>
        <div
          role="meter"
          aria-labelledby={meterId}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={percent}
          aria-valuetext={`${percent}%, ${level.toLowerCase()}`}
          className="mt-2 h-2 overflow-hidden rounded-full bg-line"
        >
          <div
            className="h-full rounded-full bg-main transition-[width] duration-400 ease-out-soft"
            style={{ width: `${percent}%` }}
          />
        </div>
      </div>
      {unsure && (
        <p className="mt-5 flex items-start gap-2 text-sm font-semibold">
          <WarningIcon className="mt-px size-5 shrink-0 text-accent-ink" />
          <span>Unsure: check the bands before you use this value.</span>
        </p>
      )}
    </section>
  );
}
