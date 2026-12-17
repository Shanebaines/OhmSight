import { describe, expect, it, vi } from 'vitest';

import indexHtml from '../../index.html?raw';
import {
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

/** A matchMedia that answers the dark query with `dark`. */
function mediaQuery(dark: boolean) {
  return vi.fn((query: string) => ({
    matches: query === '(prefers-color-scheme: dark)' && dark,
    media: query,
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  }));
}

describe('choices', () => {
  it('reads a stored choice, and anything else as system', () => {
    expect(parseChoice('light')).toBe('light');
    expect(parseChoice('dark')).toBe('dark');
    expect(parseChoice('system')).toBe('system');
    for (const other of [null, undefined, '', 'Dark', 'blue', 1]) {
      expect(parseChoice(other)).toBe('system');
    }
  });

  it('resolves system to the system setting, and keeps the others', () => {
    expect(resolveTheme('system', true)).toBe('dark');
    expect(resolveTheme('system', false)).toBe('light');
    for (const systemDark of [true, false]) {
      expect(resolveTheme('light', systemDark)).toBe('light');
      expect(resolveTheme('dark', systemDark)).toBe('dark');
    }
  });
});

describe('storage', () => {
  it('stores the choice and reads it back', () => {
    expect(readChoice(window.localStorage)).toBe('system');
    expect(saveChoice(window.localStorage, 'dark')).toBe(true);
    expect(window.localStorage.getItem(STORAGE_KEY)).toBe('dark');
    expect(readChoice(window.localStorage)).toBe('dark');
  });

  it('falls back to system when storage is missing or fails', () => {
    const failing = {
      getItem: () => {
        throw new Error('blocked');
      },
      setItem: () => {
        throw new Error('full');
      },
    };
    expect(readChoice(undefined)).toBe('system');
    expect(readChoice(failing)).toBe('system');
    expect(saveChoice(undefined, 'dark')).toBe(false);
    expect(saveChoice(failing, 'dark')).toBe(false);
  });

  it('finds no storage where reading localStorage throws', () => {
    const blocked = {} as Window;
    Object.defineProperty(blocked, 'localStorage', {
      get() {
        throw new DOMException('denied', 'SecurityError');
      },
    });
    expect(safeStorage(blocked)).toBeUndefined();
    expect(safeStorage(undefined)).toBeUndefined();
    expect(safeStorage(window)).toBe(window.localStorage);
  });
});

describe('the system setting', () => {
  it('asks matchMedia, and says light where it cannot ask', () => {
    expect(systemPrefersDark({ matchMedia: mediaQuery(true) } as never)).toBe(
      true,
    );
    expect(systemPrefersDark({ matchMedia: mediaQuery(false) } as never)).toBe(
      false,
    );
    expect(systemPrefersDark({} as never)).toBe(false);
    expect(systemPrefersDark(undefined)).toBe(false);
  });
});

it('shows a theme on the root element', () => {
  const root = document.documentElement;
  applyTheme(root, 'dark');
  expect(root.dataset.theme).toBe('dark');
  expect(root.style.colorScheme).toBe('dark');
  applyTheme(root, 'light');
  expect(root.dataset.theme).toBe('light');
  expect(root.style.colorScheme).toBe('light');
});

describe("index.html's script, before the first paint", () => {
  const script = /<script>([\s\S]*?)<\/script>/.exec(indexHtml)?.[1];

  function runBootScript() {
    if (script === undefined)
      throw new Error('index.html has no inline script');
    // eslint-disable-next-line @typescript-eslint/no-implied-eval -- the page's own script, under test
    const boot = new Function(script) as () => void;
    boot();
    return document.documentElement;
  }

  const stored = [null, 'light', 'dark', 'system', 'bogus'];
  for (const value of stored) {
    for (const systemDark of [false, true]) {
      it(`agrees with theme.ts for ${String(value)}, system ${systemDark ? 'dark' : 'light'}`, () => {
        if (value !== null) window.localStorage.setItem(STORAGE_KEY, value);
        vi.stubGlobal('matchMedia', mediaQuery(systemDark));

        const root = runBootScript();
        const expected = resolveTheme(parseChoice(value), systemDark);

        expect(root.dataset.theme).toBe(expected);
        expect(root.style.colorScheme).toBe(expected);
      });
    }
  }

  it('uses the system theme when storage is blocked', () => {
    vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
      throw new DOMException('denied', 'SecurityError');
    });
    vi.stubGlobal('matchMedia', mediaQuery(true));

    expect(runBootScript().dataset.theme).toBe('dark');
  });

  it('shows light without matchMedia', () => {
    vi.stubGlobal('matchMedia', undefined);

    expect(runBootScript().dataset.theme).toBe('light');
  });

  it('uses the same storage key as theme.ts', () => {
    const choices: ThemeChoice[] = ['light', 'dark', 'system'];
    expect(script).toContain(`'${STORAGE_KEY}'`);
    for (const choice of choices) expect(script).toContain(`'${choice}'`);
  });
});
