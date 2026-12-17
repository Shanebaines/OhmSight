/**
 * The theme: light, dark, or the system's (the OS setting, followed live).
 *
 * The choice is kept in localStorage. index.html applies it before the first
 * paint with a copy of resolveTheme and applyTheme in a few lines of plain
 * JavaScript, so the page never flashes the wrong theme; theme.test.ts runs
 * that script and checks it agrees with this module.
 */

export type Theme = 'light' | 'dark';
export type ThemeChoice = Theme | 'system';

export const THEME_CHOICES: readonly ThemeChoice[] = [
  'light',
  'dark',
  'system',
];
export const STORAGE_KEY = 'ohmsight-theme';
export const DARK_QUERY = '(prefers-color-scheme: dark)';

/** Read a stored choice; anything else (missing, old, edited) means system. */
export function parseChoice(value: unknown): ThemeChoice {
  return value === 'light' || value === 'dark' || value === 'system'
    ? value
    : 'system';
}

/** The theme to show for a choice. */
export function resolveTheme(choice: ThemeChoice, systemDark: boolean): Theme {
  if (choice === 'system') return systemDark ? 'dark' : 'light';
  return choice;
}

/**
 * The page's localStorage, or undefined where it cannot be used: reading
 * window.localStorage throws when the browser blocks storage.
 */
export function safeStorage(win: Window | undefined): Storage | undefined {
  try {
    return win?.localStorage ?? undefined;
  } catch {
    return undefined;
  }
}

/** The stored choice; system if there is none or storage fails. */
export function readChoice(
  storage: Pick<Storage, 'getItem'> | undefined,
): ThemeChoice {
  try {
    return parseChoice(storage?.getItem(STORAGE_KEY));
  } catch {
    return 'system';
  }
}

/** Store the choice. Returns false if storage failed: the choice then lasts this visit only. */
export function saveChoice(
  storage: Pick<Storage, 'setItem'> | undefined,
  choice: ThemeChoice,
): boolean {
  try {
    if (!storage) return false;
    storage.setItem(STORAGE_KEY, choice);
    return true;
  } catch {
    return false;
  }
}

/** Whether the system asks for dark; false where it cannot be asked. */
export function systemPrefersDark(
  win: Pick<Window, 'matchMedia'> | undefined,
): boolean {
  return (
    typeof win?.matchMedia === 'function' && win.matchMedia(DARK_QUERY).matches
  );
}

/** Show a theme: the tokens follow data-theme; color-scheme styles form controls and scrollbars. */
export function applyTheme(root: HTMLElement, theme: Theme): void {
  root.dataset.theme = theme;
  root.style.colorScheme = theme;
}
