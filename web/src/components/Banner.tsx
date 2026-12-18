import type {
  ComponentType,
  CSSProperties,
  ReactNode,
  Ref,
  SVGProps,
} from 'react';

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
  /** An icon in place of the tone's, such as a crossed-out signal for "offline". */
  icon?: ComponentType<SVGProps<SVGSVGElement>>;
  /** Make the title a heading of this level, for a banner that is a view's message. */
  titleLevel?: 2 | 3;
  /** The title heading's element, to move focus to it (it gets tabIndex -1). */
  titleRef?: Ref<HTMLHeadingElement>;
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
  icon,
  titleLevel,
  titleRef,
  className,
  style: inlineStyle,
}: BannerProps) {
  const style = TONES[tone];
  const Icon = icon ?? style.Icon;
  const Title = titleLevel === undefined ? 'p' : (`h${titleLevel}` as const);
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
      <Icon className={cx('mt-0.5 size-5 shrink-0', style.icon)} />
      <div className="min-w-0 flex-1 text-sm">
        <p className="label-mono">{style.word}</p>
        {title !== undefined && (
          <Title
            ref={Title === 'p' ? undefined : titleRef}
            tabIndex={titleRef ? -1 : undefined}
            className={cx(
              'mt-1 font-bold',
              // Clear of the sticky header when focus scrolls to it.
              Title !== 'p' && 'scroll-mt-24 text-base leading-snug',
            )}
          >
            {title}
          </Title>
        )}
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
