// jest-dom's matchers (toBeInTheDocument, toHaveAttribute, ...) for Vitest,
// and a clean DOM after each test.
import '@testing-library/jest-dom/vitest';

import { cleanup } from '@testing-library/react';
import { afterEach } from 'vitest';

afterEach(() => {
  // The tests of scripts/ run in Node, with no page to clean.
  if (typeof document === 'undefined') return;
  cleanup();
  document.documentElement.removeAttribute('data-theme');
  document.documentElement.removeAttribute('style');
  window.localStorage.clear();
});
