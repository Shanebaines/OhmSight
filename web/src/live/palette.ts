/**
 * The overlay's colors, as plain hex for a canvas. They are the design
 * tokens (src/styles/tokens.css), worked out with the same resolver the
 * contrast tests use, so the canvas matches the page in both themes; a
 * canvas cannot read var() or every browser's color-mix().
 */
import { parseTokens, resolveToken, toHex } from '../design/contrast.ts';
import tokensCss from '../styles/tokens.css?raw';
import type { Theme } from '../theme/theme.ts';

export interface OverlayPalette {
  /** Viewfinder corners. */
  accent: string;
  /** Leader lines, and the locked label's edge. */
  accentInk: string;
  /** Chip and label backgrounds. */
  surface: string;
  ink: string;
  inkMuted: string;
  /** Chip edges. */
  lineStrong: string;
}

const TOKENS = parseTokens(tokensCss);

function color(theme: Theme, name: string): string {
  return toHex(resolveToken(name, TOKENS[theme]));
}

const PALETTES: Record<Theme, OverlayPalette> = {
  light: palette('light'),
  dark: palette('dark'),
};

function palette(theme: Theme): OverlayPalette {
  return {
    accent: color(theme, '--accent'),
    accentInk: color(theme, '--accent-ink'),
    surface: color(theme, '--surface'),
    ink: color(theme, '--ink'),
    inkMuted: color(theme, '--ink-muted'),
    lineStrong: color(theme, '--line-strong'),
  };
}

export function overlayPalette(theme: Theme): OverlayPalette {
  return PALETTES[theme];
}
