import { createContext } from 'react';

import type { Theme, ThemeChoice } from './theme.ts';

export interface ThemeState {
  /** What the user chose. */
  choice: ThemeChoice;
  /** What is shown: the choice, with system resolved. */
  theme: Theme;
  setChoice: (choice: ThemeChoice) => void;
}

export const ThemeContext = createContext<ThemeState | null>(null);
