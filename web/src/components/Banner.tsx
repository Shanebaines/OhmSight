import type { CSSProperties, ReactNode } from 'react';

import { cx } from '../lib/cx.ts';
import { CloseIcon } from './icons.tsx';
import { TONES, type Tone } from './tones.ts';

export interface BannerProps {
  tone?: Tone;
  title?: ReactNode;
  children?: ReactNode;
  /** Announce it when it appears (errors interrupt; the rest wait). Off for banners present when the page loads. */
  live?: boolean;
  onDismiss?: () => void;
  className?: string;
  style?: CSSProperties;
}

/** A message in the flow of the page: an icon, the tone in words, a title and text. */
export function Banner({
  tone = 'info',
  title,
  children,
  live = false,
  onDismiss,
  className,
  style: inlineStyle,
}: BannerProps) {
  const style = TONES[tone];
  return (
    <div
      role={live ? (tone === 'error' ? 'alert' : 'status') : undefined}
      className={cx(
        'flex gap-3 rounded-xl border border-l-4 border-line p-4 text-ink',
        style.box,
        className,
      )}
      style={inlineStyle}
    >
      <style.Icon className={cx('mt-0.5 size-5 shrink-0', style.icon)} />
      <div className="min-w-0 flex-1 text-sm">
        <p className="label-mono">{style.word}</p>
        {title !== undefined && <p className="mt-1 font-bold">{title}</p>}
        {children !== undefined && (
          <div className="mt-1 text-ink">{children}</div>
        )}
      </div>
      {onDismiss && (
        <button
          type="button"
          onClick={onDismiss}
          className="-m-1 grid size-8 shrink-0 place-items-center rounded-md text-ink hover:bg-surface"
        >
          <CloseIcon className="size-4" />
          <span className="sr-only">Dismiss</span>
        </button>
      )}
    </div>
  );
}
