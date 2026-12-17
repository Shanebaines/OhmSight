import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useState,
  useSyncExternalStore,
  type ReactNode,
} from 'react';

import { ThemeContext } from './context.ts';
import {
  DARK_QUERY,
  STORAGE_KEY,
  applyTheme,
  parseChoice,
  readChoice,
  resolveTheme,
  safeStorage,
  saveChoice,
  systemPrefersDark,
  type ThemeChoice,
} from './theme.ts';

function subscribeToSystem(onChange: () => void): () => void {
  if (typeof window.matchMedia !== 'function') return () => {};
  const query = window.matchMedia(DARK_QUERY);
  query.addEventListener('change', onChange);
  return () => query.removeEventListener('change', onChange);
}

const systemDark = () => systemPrefersDark(window);

/**
 * Holds the theme choice, shows it on <html>, stores it, follows the
 * system's setting while the choice is system, and follows other tabs.
 */
export function ThemeProvider({ children }: { children: ReactNode }) {
  const [choice, setChoiceState] = useState<ThemeChoice>(() =>
    readChoice(safeStorage(window)),
  );
  const prefersDark = useSyncExternalStore(
    subscribeToSystem,
    systemDark,
    () => false,
  );
  const theme = resolveTheme(choice, prefersDark);

  useLayoutEffect(() => {
    applyTheme(document.documentElement, theme);
  }, [theme]);

  const setChoice = useCallback((next: ThemeChoice) => {
    setChoiceState(next);
    saveChoice(safeStorage(window), next);
  }, []);

  useEffect(() => {
    const onStorage = (event: StorageEvent) => {
      if (event.key === STORAGE_KEY)
        setChoiceState(parseChoice(event.newValue));
    };
    window.addEventListener('storage', onStorage);
    return () => window.removeEventListener('storage', onStorage);
  }, []);

  const value = useMemo(
    () => ({ choice, theme, setChoice }),
    [choice, theme, setChoice],
  );
  return <ThemeContext value={value}>{children}</ThemeContext>;
}
