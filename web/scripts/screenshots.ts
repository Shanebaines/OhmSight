/**
 * Screenshots for the docs (npm run screenshots, after npm run build), in
 * docs/screenshots/:
 *
 * - design-light.png and design-dark.png: the /design page in both themes.
 * - scan-loading.png, scan-success.png and scan-unsure.png: the Scan page
 *   reading two of the built-in samples with the real service, so start it
 *   first with `make serve`. The loading picture is taken while the answer is
 *   held back, then the answer is let through.
 * - live-reading.png, live-picture.png and live-blocked.png: Live camera
 *   mode, also with the real service. The camera is Chromium's fake one,
 *   playing a built-in sample photo, so the pictures show no one's room or
 *   face. live-reading.png is taken while the service's answers are held back
 *   part way to the picture; live-picture.png shows the picture's reading;
 *   live-blocked.png is a browser that refuses the camera.
 *
 * It serves the built app with `vite preview` (which forwards /api to the
 * service) and drives the Edge already installed on the computer through
 * playwright-core, so no browser is downloaded. Set OHMSIGHT_BROWSER=chrome
 * to use Chrome instead. Motion is reduced, so each picture shows the page
 * at rest.
 */
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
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
const CHANNEL = process.env.OHMSIGHT_BROWSER ?? 'msedge';
/** The photo the fake camera shows: the five-band sample (true value 5.23 kΩ). */
const CAMERA_PHOTO = '../src/scan/samples/seed2029-345.jpg';
/**
 * Answers in a row with the resistor found at which live-reading.png is
 * taken (at 8, the page takes its picture: src/live/steady.ts).
 */
const SHOT_AT_FOUND = 6;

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

/**
 * A fake camera for Chromium: an MJPEG file (JPEG frames end to end), which
 * it plays in a loop as the camera's picture.
 */
function cameraClip(dir: string): string {
  const frame = readFileSync(new URL(CAMERA_PHOTO, import.meta.url));
  const file = join(dir, 'camera.mjpeg');
  writeFileSync(file, Buffer.concat(Array.from({ length: 30 }, () => frame)));
  return file;
}

async function shootLive(base: string): Promise<void> {
  const dir = mkdtempSync(join(tmpdir(), 'ohmsight-camera-'));
  const browser = await chromium.launch({
    channel: CHANNEL,
    args: [
      '--use-fake-device-for-media-stream',
      '--use-fake-ui-for-media-stream',
      `--use-file-for-fake-video-capture=${cameraClip(dir)}`,
    ],
  });
  try {
    const page = await openPage(browser, 'light', base);
    await page
      .context()
      .grantPermissions(['camera'], { origin: new URL(base).origin });

    // Pass the service's answers on until the resistor has been found in
    // SHOT_AT_FOUND in a row, then hold them back until the screenshot is
    // taken. The fake camera's picture stands still, so the box stays put.
    let holding = false;
    let found = 0;
    const held: (string | Buffer)[] = [];
    let release = (): void => {};
    await page.routeWebSocket('**/api/stream', (ws) => {
      const server = ws.connectToServer();
      server.onMessage((message) => {
        if (holding) {
          held.push(message);
          return;
        }
        ws.send(message);
        if (typeof message !== 'string') return;
        const answer = JSON.parse(message) as {
          type: string;
          resistor?: unknown;
        };
        if (answer.type !== 'result') return;
        found = answer.resistor ? found + 1 : 0;
        if (found >= SHOT_AT_FOUND) holding = true;
      });
      release = () => {
        holding = false;
        for (const message of held.splice(0)) ws.send(message);
      };
    });

    await page.locator('label', { hasText: 'Live camera' }).click();
    await page.getByLabel('Show performance').check();
    await page.getByRole('button', { name: 'Start camera' }).click();
    await page.waitForFunction(
      (count) =>
        Number(
          document
            .querySelector('[role="meter"][aria-valuemax="8"]')
            ?.getAttribute('aria-valuenow') ?? 0,
        ) >= count,
      SHOT_AT_FOUND,
      { timeout: WAIT_MS },
    );
    // Let the performance figures catch up with the answers so far.
    await page.waitForTimeout(1200);
    await capture(page, 'live-reading');

    // Let the rest through: the page takes its picture and reads it.
    release();
    await page
      .getByText('Picture taken', { exact: true })
      .waitFor({ timeout: WAIT_MS });
    await page.waitForFunction(
      () => {
        const titles = Array.from(
          document.querySelectorAll('h2'),
          (h2) => h2.textContent ?? '',
        );
        if (
          titles.some((t) => /^(Taking the picture|Reading the photo)/.test(t))
        )
          return false;
        const read = titles.includes('Result');
        return (
          Array.from(document.images).every((image) => image.complete) &&
          (!read || document.querySelector('svg image') !== null)
        );
      },
      undefined,
      { timeout: WAIT_MS },
    );
    await capture(page, 'live-picture');
    await page.context().close();
  } finally {
    await browser.close();
    rmSync(dir, { recursive: true, force: true });
  }

  // A browser that refuses the camera: its prompt is answered "no".
  const refusing = await chromium.launch({
    channel: CHANNEL,
    args: ['--use-fake-device-for-media-stream'],
  });
  try {
    const page = await openPage(refusing, 'light', base);
    await page.locator('label', { hasText: 'Live camera' }).click();
    await page.getByRole('button', { name: 'Start camera' }).click();
    await page
      .getByRole('heading', { name: 'The camera is blocked' })
      .waitFor({ timeout: WAIT_MS });
    await capture(page, 'live-blocked');
  } finally {
    await refusing.close();
  }
}

async function main(): Promise<void> {
  if (!existsSync(new URL('../dist/index.html', import.meta.url))) {
    throw new Error('no build to serve: run npm run build first');
  }
  mkdirSync(OUT_DIR, { recursive: true });

  const server = await preview({
    root: WEB_DIR,
    logLevel: 'warn',
    // The service lets this origin open a live stream (OHMSIGHT_API_CORS_ORIGINS).
    preview: { port: 4173, strictPort: true, open: false },
  });
  const base = server.resolvedUrls?.local[0];
  const browser = await chromium.launch({ channel: CHANNEL });
  try {
    if (base === undefined) throw new Error('vite preview gave no address');
    await shootDesign(browser, base);
    await shootScan(browser, base);
    await shootLive(base);
  } finally {
    await browser.close();
    await server.close();
  }
}

if (import.meta.main) {
  await main();
}
