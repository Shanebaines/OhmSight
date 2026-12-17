/**
 * Screenshot the /design page in both themes (npm run screenshots, after
 * npm run build): docs/screenshots/design-light.png and design-dark.png.
 *
 * It serves the built app with `vite preview` and drives the Edge already
 * installed on the computer through playwright-core, so no browser is
 * downloaded. Set OHMSIGHT_BROWSER=chrome to use Chrome instead. Motion is
 * reduced, so each picture shows the page at rest.
 */
import { existsSync, mkdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import { chromium } from 'playwright-core';
import { preview } from 'vite';

const WEB_DIR = fileURLToPath(new URL('..', import.meta.url));
const OUT_DIR = fileURLToPath(
  new URL('../../docs/screenshots/', import.meta.url),
);
const VIEWPORT = { width: 1280, height: 900 };
const THEMES = ['light', 'dark'] as const;

async function main(): Promise<void> {
  if (!existsSync(new URL('../dist/index.html', import.meta.url))) {
    throw new Error('no build to serve: run npm run build first');
  }
  mkdirSync(OUT_DIR, { recursive: true });

  const server = await preview({
    root: WEB_DIR,
    logLevel: 'warn',
    preview: { port: 4173, strictPort: false, open: false },
  });
  const base = server.resolvedUrls?.local[0];
  const browser = await chromium.launch({
    channel: process.env.OHMSIGHT_BROWSER ?? 'msedge',
  });
  try {
    if (base === undefined) throw new Error('vite preview gave no address');
    for (const theme of THEMES) {
      const context = await browser.newContext({
        viewport: VIEWPORT,
        deviceScaleFactor: 1,
        colorScheme: theme,
        reducedMotion: 'reduce',
      });
      // The theme toggle's choice, as the page's own boot script reads it.
      await context.addInitScript((choice) => {
        window.localStorage.setItem('ohmsight-theme', choice);
      }, theme);
      const page = await context.newPage();
      await page.goto(new URL('design', base).href, {
        waitUntil: 'networkidle',
      });
      await page.evaluate(() => document.fonts.ready);
      const shown = await page.evaluate(
        () => document.documentElement.dataset.theme,
      );
      if (shown !== theme) {
        throw new Error(`the page shows the ${shown} theme, not ${theme}`);
      }
      const file = `${OUT_DIR}design-${theme}.png`;
      await page.screenshot({ path: file, fullPage: true });
      console.log(`wrote ${file}`);
      await context.close();
    }
  } finally {
    await browser.close();
    await server.close();
  }
}

if (import.meta.main) {
  await main();
}
