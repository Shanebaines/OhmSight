import { useContext } from 'react';

import { ThemeContext, type ThemeState } from './context.ts';

/** The theme and a way to change it; needs a ThemeProvider above. */
export function useTheme(): ThemeState {
  const state = useContext(ThemeContext);
  if (state === null)
    throw new Error('useTheme needs a ThemeProvider above it');
  return state;
}
