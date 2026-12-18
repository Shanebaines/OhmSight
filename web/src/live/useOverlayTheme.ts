import { useContext } from 'react';

import { ThemeContext } from '../theme/context.ts';
import type { Theme } from '../theme/theme.ts';

/**
 * The theme shown, for drawing on a canvas: from the ThemeProvider, or from
 * the page's data-theme attribute where there is no provider (in tests).
 */
export function useOverlayTheme(): Theme {
  const context = useContext(ThemeContext);
  if (context !== null) return context.theme;
  return document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light';
}
