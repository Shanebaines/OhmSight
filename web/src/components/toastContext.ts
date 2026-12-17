import { createContext } from 'react';

import type { Tone } from './tones.ts';

export interface ToastInput {
  tone?: Tone;
  title: string;
  message?: string;
  /** Milliseconds before it goes; it waits while hovered or focused. */
  duration?: number;
}

export interface ToastApi {
  /** Show a toast; returns its id. */
  notify: (toast: ToastInput) => number;
  dismiss: (id: number) => void;
}

export const ToastContext = createContext<ToastApi | null>(null);
