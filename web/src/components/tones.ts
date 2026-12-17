import type { ComponentType, SVGProps } from 'react';

import { ErrorIcon, InfoIcon, WarningIcon } from './icons.tsx';

export type Tone = 'info' | 'warning' | 'error';

export interface ToneStyle {
  /** The tone in words: always shown, so the tone never rests on color. */
  word: string;
  /** A different shape per tone. */
  Icon: ComponentType<SVGProps<SVGSVGElement>>;
  /** Background and the colored left edge. */
  box: string;
  icon: string;
}

/** Banners and toasts. Every pair here is in src/design/contrastPairs.ts. */
export const TONES: Record<Tone, ToneStyle> = {
  info: {
    word: 'Note',
    Icon: InfoIcon,
    box: 'bg-main-tint border-l-main',
    icon: 'text-main',
  },
  warning: {
    word: 'Warning',
    Icon: WarningIcon,
    box: 'bg-accent-tint border-l-accent-ink',
    icon: 'text-accent-ink',
  },
  error: {
    word: 'Error',
    Icon: ErrorIcon,
    box: 'bg-danger-tint border-l-danger',
    icon: 'text-danger',
  },
};
