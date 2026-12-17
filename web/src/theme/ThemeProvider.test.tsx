import { act, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { expect, it, vi } from 'vitest';

import { STORAGE_KEY } from './theme.ts';
import { ThemeProvider } from './ThemeProvider.tsx';
import { ThemeToggle } from './ThemeToggle.tsx';

/** A system dark-mode setting the test can change, as the OS would. */
function systemSetting(dark: boolean) {
  const listeners = new Set<() => void>();
  const query = {
    get matches() {
      return dark;
    },
    addEventListener: (_: string, listener: () => void) =>
      listeners.add(listener),
    removeEventListener: (_: string, listener: () => void) =>
      listeners.delete(listener),
  };
  vi.stubGlobal(
    'matchMedia',
    vi.fn(() => query),
  );
  return {
    set(next: boolean) {
      dark = next;
      act(() => listeners.forEach((listener) => listener()));
    },
  };
}

function renderToggle() {
  return render(
    <ThemeProvider>
      <ThemeToggle />
    </ThemeProvider>,
  );
}

const root = () => document.documentElement;

it('follows the system until a theme is chosen, and remembers the choice', async () => {
  const system = systemSetting(false);
  renderToggle();

  expect(screen.getByRole('radio', { name: 'System' })).toBeChecked();
  expect(root().dataset.theme).toBe('light');
  system.set(true);
  expect(root().dataset.theme).toBe('dark');

  await userEvent.click(screen.getByRole('radio', { name: 'Light' }));

  expect(screen.getByRole('radio', { name: 'Light' })).toBeChecked();
  expect(root().dataset.theme).toBe('light');
  expect(root().style.colorScheme).toBe('light');
  expect(window.localStorage.getItem(STORAGE_KEY)).toBe('light');
  system.set(false);
  system.set(true);
  expect(root().dataset.theme).toBe('light'); // the choice wins
});

it('starts from the stored choice', () => {
  systemSetting(false);
  window.localStorage.setItem(STORAGE_KEY, 'dark');
  renderToggle();

  expect(screen.getByRole('radio', { name: 'Dark' })).toBeChecked();
  expect(root().dataset.theme).toBe('dark');
});

it('is a radio group the arrow keys move through', async () => {
  systemSetting(false);
  renderToggle();
  const group = screen.getByRole('radiogroup', { name: 'Theme' });
  expect(group).toBeInTheDocument();

  await userEvent.click(screen.getByRole('radio', { name: 'Light' }));
  await userEvent.keyboard('{ArrowRight}');

  expect(screen.getByRole('radio', { name: 'Dark' })).toBeChecked();
  expect(root().dataset.theme).toBe('dark');
});

it('follows a choice made in another tab', () => {
  systemSetting(false);
  renderToggle();

  act(() => {
    window.localStorage.setItem(STORAGE_KEY, 'dark');
    window.dispatchEvent(
      new StorageEvent('storage', { key: STORAGE_KEY, newValue: 'dark' }),
    );
  });

  expect(screen.getByRole('radio', { name: 'Dark' })).toBeChecked();
  expect(root().dataset.theme).toBe('dark');
});
