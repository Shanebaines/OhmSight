/**
 * Screenshots for the docs (npm run screenshots, after npm run build), in
 * docs/screenshots/:
 *
 * - design-light.png and design-dark.png: the /design page in both themes.
 * - scan-loading.png, scan-success.png and scan-unsure.png: the Scan page
 *   reading two of the built-in samples with the real service, so start it
 *   first with `make serve`. The loading picture is taken while the answer is
 *   held back, then the answer is let through.
 *
 * It serves the built app with `vite preview` (which forwards /api to the
 * service) and drives the Edge already installed on the computer through
 * playwright-core, so no browser is downloaded. Set OHMSIGHT_BROWSER=chrome
 * to use Chrome instead. Motion is reduced, so each picture shows the page
 * at rest.
 */
import { existsSync, mkdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import { chromium, type Browser, type Page } from 'playwright-core';
import { preview } from 'vite';

const WEB_DIR = fileURLToPath(new URL('..', import.meta.url));
const OUT_DIR = fileURLToPath(
  new URL('../../docs/screenshots/', import.meta.url),
);
const VIEWPORT = { width: 1280, height: 900 };
const THEMES = ['light', 'dark'] as const;
type Theme = (typeof THEMES)[number];

/** The samples to read, by the start of their title in samples.json. */
const READ_SAMPLE = 'Five bands, at an angle';
const UNSURE_SAMPLE = 'Small, near the edge';
const WAIT_MS = 30_000;

async function openPage(
  browser: Browser,
  theme: Theme,
  url: string,
): Promise<Page> {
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
  await page.goto(url, { waitUntil: 'networkidle' });
  await page.evaluate(() => document.fonts.ready);
  const shown = await page.evaluate(
    () => document.documentElement.dataset.theme,
  );
  if (shown !== theme) {
    throw new Error(`the page shows the ${shown} theme, not ${theme}`);
  }
  return page;
}

async function capture(page: Page, name: string): Promise<void> {
  // Start at the top: the sticky header would otherwise sit mid-picture.
  await page.evaluate(() => window.scrollTo(0, 0));
  const file = `${OUT_DIR}${name}.png`;
  await page.screenshot({ path: file, fullPage: true });
  console.log(`wrote ${file}`);
}

async function shootDesign(browser: Browser, base: string): Promise<void> {
  for (const theme of THEMES) {
    const page = await openPage(browser, theme, new URL('design', base).href);
    await capture(page, `design-${theme}`);
    await page.context().close();
  }
}

/** Wait until every picture on the page, the drawn close-up too, is loaded. */
async function picturesLoaded(page: Page): Promise<void> {
  await page.waitForLoadState('networkidle');
  await page.waitForFunction(
    () =>
      Array.from(document.images).every((image) => image.complete) &&
      document.querySelector('svg image') !== null,
    undefined,
    { timeout: WAIT_MS },
  );
}

async function shootScan(browser: Browser, base: string): Promise<void> {
  const health = await fetch(new URL('api/health', base)).catch(() => null);
  if (health === null || !health.ok) {
    throw new Error(
      'the OhmSight service is not answering at /api/health: start it with make serve',
    );
  }

  const page = await openPage(browser, 'light', base);

  // Hold the first answer back, so the page stays in its loading state.
  let release = (): void => {};
  const held = new Promise<void>((resolve) => {
    release = resolve;
  });
  let holding = true;
  await page.route('**/api/predict', async (route) => {
    if (holding) await held;
    await route.continue();
  });

  await page
    .getByRole('button', { name: `Read the sample: ${READ_SAMPLE}` })
    .click();
  await page
    .getByRole('heading', { name: 'Reading the photo…' })
    .waitFor({ timeout: WAIT_MS });
  await page.waitForFunction(() =>
    Array.from(document.images).every((image) => image.complete),
  );
  await capture(page, 'scan-loading');

  holding = false;
  release();
  await page
    .getByRole('heading', { name: 'Result' })
    .waitFor({ timeout: WAIT_MS });
  await picturesLoaded(page);
  await capture(page, 'scan-success');

  await page
    .getByRole('button', { name: `Read the sample: ${UNSURE_SAMPLE}` })
    .click();
  await page.getByText(/^Unsure reading/).waitFor({ timeout: WAIT_MS });
  await picturesLoaded(page);
  await capture(page, 'scan-unsure');

  await page.context().close();
}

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
    await shootDesign(browser, base);
    await shootScan(browser, base);
  } finally {
    await browser.close();
    await server.close();
  }
}

if (import.meta.main) {
  await main();
}
