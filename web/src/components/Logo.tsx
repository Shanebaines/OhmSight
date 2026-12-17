import { cx } from '../lib/cx.ts';

/** The mark: a resistor in copper viewfinder corners. Decorative; the wordmark names it. */
export function LogoMark({ className }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 32 32"
      width="28"
      height="28"
      aria-hidden="true"
      focusable="false"
      className={className}
    >
      <g
        fill="none"
        stroke="var(--accent)"
        strokeWidth="2.5"
        strokeLinecap="round"
      >
        <path d="M3 10V6a3 3 0 0 1 3-3h4M22 3h4a3 3 0 0 1 3 3v4M29 22v4a3 3 0 0 1-3 3h-4M10 29H6a3 3 0 0 1-3-3v-4" />
      </g>
      <path
        d="M5 16h4M23 16h4"
        stroke="var(--ink)"
        strokeWidth="2"
        strokeLinecap="round"
      />
      <rect
        x="8.5"
        y="11.5"
        width="15"
        height="9"
        rx="4.5"
        fill="var(--main)"
      />
      <path
        d="M12.5 11.5v9M15.5 11.5v9M20 11.5v9"
        stroke="var(--ground)"
        strokeWidth="1.5"
      />
    </svg>
  );
}

/** The wordmark: the mark and "OhmSight" in heavy Inter. */
export function Logo({ className }: { className?: string }) {
  return (
    <span className={cx('flex items-center gap-2', className)}>
      <LogoMark />
      <span className="text-xl font-black tracking-tighter text-ink">
        Ohm<span className="text-main">Sight</span>
      </span>
    </span>
  );
}
