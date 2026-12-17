import type { CSSProperties } from 'react';

/**
 * The style for an `enter` item that starts `index` steps after the first
 * (one step is --stagger-step, 60 ms). Reduced motion ends every entrance
 * at once (src/index.css).
 */
export function stagger(index: number): CSSProperties {
  return { '--stagger': index } as CSSProperties;
}
