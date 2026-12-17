import type { ReactNode } from 'react';

import { Banner } from '../components/Banner.tsx';

export interface PlaceholderPageProps {
  eyebrow: string;
  title: string;
  children: ReactNode;
}

/** A page whose features come in a later step: says what it will hold. */
export function PlaceholderPage({
  eyebrow,
  title,
  children,
}: PlaceholderPageProps) {
  return (
    <>
      <title>{`${eyebrow} · OhmSight`}</title>
      <div className="max-w-3xl enter">
        <p className="label-mono text-accent-ink">{eyebrow}</p>
        <h1 className="mt-3 text-4xl font-black tracking-tighter sm:text-5xl">
          {title}
        </h1>
        <div className="mt-4 space-y-4 text-lg text-ink-muted">{children}</div>
        <Banner className="mt-8" title="Not built yet.">
          This page is a placeholder: its features come in a later step.
        </Banner>
      </div>
    </>
  );
}
