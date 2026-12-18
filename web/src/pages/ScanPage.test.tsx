/**
 * The Scan page's upload flow, with the API mocked by the service's real
 * answers to the sample photos (src/scan/fixtures/, recorded from make serve).
 */
import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { ToastProvider } from '../components/ToastProvider.tsx';
import noResistorAnswer from '../scan/fixtures/answer-no-resistor.json';
import readAnswer from '../scan/fixtures/answer-read.json';
import unsureAnswer from '../scan/fixtures/answer-unsure.json';
import { SAMPLES } from '../scan/samples.ts';
import { ScanPage } from './ScanPage.tsx';

const MB = 1024 * 1024;
const [FIVE_BANDS, SMALL, CLOSE_UP] = SAMPLES as [
  (typeof SAMPLES)[0],
  (typeof SAMPLES)[0],
  (typeof SAMPLES)[0],
];

type Reply = () => Response | Promise<Response>;

function json(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

const answer =
  (body: unknown): Reply =>
  () =>
    json(200, body);

function urlOf(input: RequestInfo | URL): string {
  if (typeof input === 'string') return input;
  return input instanceof URL ? input.href : input.url;
}

/**
 * Mock fetch: POST /api/predict gives the next reply; anything else is a
 * sample photo.
 */
function stubApi(...replies: Reply[]) {
  const queue = [...replies];
  const fetch = vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
    void init;
    if (urlOf(input) !== '/api/predict') {
      const photo = new Blob(['jpeg bytes'], { type: 'image/jpeg' });
      return Promise.resolve({
        ok: true,
        status: 200,
        blob: () => Promise.resolve(photo),
      } as unknown as Response);
    }
    const reply = queue.shift();
    if (reply === undefined) throw new Error('no reply left for /api/predict');
    return Promise.resolve().then(reply);
  });
  vi.stubGlobal('fetch', fetch);
  return fetch;
}

function predictCalls(fetch: ReturnType<typeof stubApi>) {
  return fetch.mock.calls.filter(([url]) => urlOf(url) === '/api/predict');
}

function sentPhoto(fetch: ReturnType<typeof stubApi>, call = 0): File {
  const init = predictCalls(fetch)[call]![1]!;
  return (init.body as FormData).get('image') as File;
}

function renderPage() {
  const user = userEvent.setup({ applyAccept: false });
  render(
    <ToastProvider>
      <ScanPage />
    </ToastProvider>,
  );
  return user;
}

function photo(name: string, type = 'image/jpeg'): File {
  return new File(['jpeg bytes'], name, { type });
}

async function expectFocusOn(name: string | RegExp) {
  const heading = await screen.findByRole('heading', { name });
  await waitFor(() => expect(heading).toHaveFocus());
  return heading;
}

const revokeObjectURL = vi.fn();

beforeEach(() => {
  // jsdom has no object URLs; the page shows photos from them.
  revokeObjectURL.mockClear();
  Object.defineProperty(URL, 'createObjectURL', {
    configurable: true,
    value: vi.fn(() => 'blob:photo'),
  });
  Object.defineProperty(URL, 'revokeObjectURL', {
    configurable: true,
    value: revokeObjectURL,
  });
});

afterEach(() => {
  // Back to jsdom's own navigator.onLine (true).
  Reflect.deleteProperty(navigator, 'onLine');
});

function goOffline() {
  Object.defineProperty(navigator, 'onLine', {
    configurable: true,
    get: () => false,
  });
}

describe('the empty page', () => {
  it('offers upload first, and the live camera beside it', () => {
    stubApi();
    renderPage();

    const modes = screen.getByRole('radiogroup', { name: 'How to scan' });
    expect(within(modes).getByRole('radio', { name: /Upload/ })).toBeChecked();
    const live = within(modes).getByRole('radio', { name: /Live camera/ });
    expect(live).toBeEnabled();
    expect(live).not.toBeChecked();
    expect(
      screen.getByRole('heading', { name: 'Drop a photo of a resistor here' }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole('button', { name: 'Choose a photo' }),
    ).toBeInTheDocument();
    expect(screen.getByText(/read in memory and is not stored/)).toBeVisible();
  });

  it('offers the three samples with their true values and where they come from', () => {
    stubApi();
    renderPage();

    for (const sample of SAMPLES) {
      const button = screen.getByRole('button', {
        name: `Read the sample: ${sample.title} True value ${sample.value}`,
      });
      expect(button).toBeInTheDocument();
      expect(screen.getByText(sample.madeBy)).toBeInTheDocument();
    }
    expect(screen.getByText(/no\s+third-party images/)).toBeInTheDocument();
  });
});

describe('switching modes', () => {
  it('shows the live camera without starting it, and keeps the upload for later', async () => {
    stubApi(answer(readAnswer));
    const user = renderPage();
    await user.click(screen.getByRole('button', { name: /Five bands/ }));
    await expectFocusOn('Result');

    await user.click(screen.getByRole('radio', { name: /Live camera/ }));

    expect(
      screen.getByRole('button', { name: 'Start camera' }),
    ).toBeInTheDocument();
    expect(
      screen.getByText(/Frames are processed in memory and are not saved/),
    ).toBeVisible();
    expect(screen.queryByRole('heading', { name: 'Result' })).toBeNull();

    // A paste in live mode is not read as an upload.
    fireEvent.paste(window, { clipboardData: { files: [] } });
    expect(screen.queryByText('That file was not sent')).toBeNull();

    await user.click(screen.getByRole('radio', { name: /Upload/ }));
    expect(screen.getByRole('heading', { name: 'Result' })).toBeVisible();
    expect(screen.queryByRole('button', { name: 'Start camera' })).toBeNull();
  });
});

describe('checks before a photo is sent', () => {
  it('refuses a file that is not a photo, and says why', async () => {
    const fetch = stubApi();
    const user = renderPage();

    await user.upload(
      screen.getByTestId('photo-input'),
      photo('notes.pdf', 'application/pdf'),
    );

    const notice = screen.getByRole('status');
    expect(notice).toHaveTextContent('That file was not sent');
    expect(notice).toHaveTextContent('“notes.pdf” is not a photo.');
    expect(predictCalls(fetch)).toHaveLength(0);
  });

  it('refuses a photo over the size limit', async () => {
    const fetch = stubApi();
    const user = renderPage();
    const large = photo('big.jpg');
    Object.defineProperty(large, 'size', { value: 9 * MB });

    await user.upload(screen.getByTestId('photo-input'), large);

    expect(screen.getByRole('status')).toHaveTextContent(
      'This photo is 9.0 MB, and the limit is 8 MB.',
    );
    expect(predictCalls(fetch)).toHaveLength(0);
  });
});

describe('reading a photo', () => {
  it('shows the photo, a progress bar and the result’s outline, and can be cancelled', async () => {
    // The service never answers: the page stays in "reading".
    const fetch = stubApi(() => new Promise<Response>(() => undefined));
    const user = renderPage();

    await user.click(screen.getByRole('button', { name: /Five bands/ }));

    await expectFocusOn('Reading the photo…');
    const signal = predictCalls(fetch)[0]![1]!.signal;
    expect(
      screen.getByRole('progressbar', { name: 'Reading the photo…' }),
    ).toBeInTheDocument();
    expect(screen.getByRole('img', { name: FIVE_BANDS.alt })).toHaveAttribute(
      'src',
      'blob:photo',
    );

    await user.click(screen.getByRole('button', { name: 'Cancel' }));

    expect(signal?.aborted).toBe(true);
    await waitFor(() =>
      expect(
        screen.getByRole('button', { name: 'Choose a photo' }),
      ).toHaveFocus(),
    );
    expect(revokeObjectURL).toHaveBeenCalledWith('blob:photo');
  });

  it('shows a reading: the readout, the photo and close-up, the steps and the runner-ups', async () => {
    const fetch = stubApi(answer(readAnswer));
    const user = renderPage();

    await user.click(screen.getByRole('button', { name: /Five bands/ }));

    await expectFocusOn('Result');
    expect(sentPhoto(fetch).name).toBe('seed2029-345.jpg');

    const readout = screen.getByRole('region', { name: 'Resistance' });
    expect(readout).toHaveAttribute('aria-live', 'polite');
    expect(readout).toHaveAttribute('aria-atomic', 'true');
    expect(readout).toHaveTextContent('5.23 kΩ±0.5%');
    expect(readout).toHaveTextContent('Green, red, orange, brown, green');
    expect(within(readout).getByRole('meter')).toHaveAttribute(
      'aria-valuetext',
      '84%, high',
    );

    // The photo with the resistor marked, and the close-up's chips in reading order.
    expect(screen.getByRole('img', { name: FIVE_BANDS.alt })).toBeVisible();
    expect(screen.getByText(/detector score/)).toHaveTextContent('0.52');
    const chips = screen.getByRole('list', {
      name: 'Band colors, left to right',
    });
    expect(
      within(chips)
        .getAllByRole('listitem')
        .map((item) => item.textContent),
    ).toEqual(['Green1', 'Red2', 'Orange3', 'Brown4', 'Green5']);
    expect(
      screen.getByRole('img', {
        name: /turned level, with a line from each band/,
      }),
    ).toBeInTheDocument();

    // Step by step, and the equation.
    const steps = screen.getByRole('region', { name: 'Step by step' });
    expect(within(steps).getAllByText(/^Band \d$/)).toHaveLength(5);
    expect(within(steps).getByText('×10')).toBeInTheDocument();
    expect(
      within(steps).getByText('523 × 10 = 5,230 Ω, tolerance ±0.5%'),
    ).toBeInTheDocument();

    // The top three runner-ups, and how the resistor lies.
    const alternatives = screen.getByRole('region', {
      name: 'Runner-up values',
    });
    expect(
      within(alternatives)
        .getAllByRole('listitem')
        .map((item) => item.textContent),
    ).toEqual([
      '1. 51.3 kΩ ±0.5%0.5%',
      '2. 523 GΩ ±0.5%< 0.1%',
      '3. 59.3 kΩ ±0.5%< 0.1%',
    ]);
    const orientation = screen.getByRole('region', {
      name: 'How the resistor lies',
    });
    expect(orientation).toHaveTextContent(
      'Turned 35° counterclockwise from level',
    );
    expect(orientation).toHaveTextContent('Reversed');
    expect(screen.queryByText(/Unsure reading/)).not.toBeInTheDocument();
  });

  it('copies the value to the clipboard', async () => {
    stubApi(answer(readAnswer));
    const user = renderPage();
    await user.click(screen.getByRole('button', { name: /Five bands/ }));
    await expectFocusOn('Result');

    await user.click(screen.getByRole('button', { name: 'Copy value' }));

    await expect(navigator.clipboard.readText()).resolves.toBe('5.23 kΩ ±0.5%');
    expect(screen.getByRole('button', { name: 'Copied' })).toBeInTheDocument();
    const toasts = screen.getByRole('region', { name: 'Notifications' });
    expect(toasts).toHaveTextContent('Copied');
    expect(toasts).toHaveTextContent('5.23 kΩ ±0.5%');
  });

  it('shows an unsure reading as a best guess, with an Unsure banner and tips', async () => {
    stubApi(answer(unsureAnswer));
    const user = renderPage();

    await user.click(
      screen.getByRole('button', { name: /Small, near the edge/ }),
    );

    await expectFocusOn('Result');
    const readout = screen.getByRole('region', { name: 'Best guess' });
    expect(readout).toHaveAttribute('aria-live', 'polite');
    expect(readout).toHaveTextContent('13 Ω±1%');
    expect(readout).toHaveTextContent(
      'Unsure: check the bands before you use this value.',
    );
    const banner = screen
      .getByText('Unsure reading: check the bands before you use this value.')
      .closest('div.flex')!;
    expect(banner).toHaveTextContent('Warning');
    expect(banner).toHaveTextContent(
      'Low confidence: best guess 13 Ω ±1%; the decoder is unsure: 50% for this value, 50% for 10 kΩ ±1%.',
    );
    for (const tip of [
      'Use even light, without glare or shadow.',
      'Hold the resistor flat, side on to the camera.',
      'Fill more of the frame with the resistor.',
    ]) {
      expect(within(banner as HTMLElement).getByText(tip)).toBeInTheDocument();
    }
    expect(
      within(
        screen.getByRole('region', { name: 'Runner-up values' }),
      ).getByText(/10 kΩ ±1%/),
    ).toBeInTheDocument();
  });

  it('says when no resistor was found, with tips for the next photo', async () => {
    stubApi(answer(noResistorAnswer));
    const user = renderPage();

    await user.click(screen.getByRole('button', { name: /Close-up, side on/ }));

    const heading = await expectFocusOn('No resistor found');
    expect(heading.tagName).toBe('H2');
    const banner = heading.closest('div.flex')!;
    expect(banner).toHaveTextContent('Warning');
    expect(banner).toHaveTextContent('Fill more of the frame');
    expect(banner).toHaveTextContent(
      'The service said: No resistor found: no box scored 0.25 or more.',
    );
    expect(screen.getByRole('img', { name: CLOSE_UP.alt })).toBeVisible();
    expect(
      screen.queryByRole('region', { name: /Resistance|Best guess/ }),
    ).toBeNull();
  });

  it('says when a resistor was found but its bands gave no value', async () => {
    stubApi(
      answer({
        ...unsureAnswer,
        value: null,
        error: { code: 'too_few_bands', message: 'too few bands: 2 found' },
      }),
    );
    const user = renderPage();

    await user.click(
      screen.getByRole('button', { name: /Small, near the edge/ }),
    );

    const heading = await expectFocusOn('Too few bands were found');
    expect(heading.closest('div.flex')).toHaveTextContent(
      'Turn the resistor so every band faces the camera.',
    );
    expect(screen.getByRole('img', { name: SMALL.alt })).toBeVisible();
  });
});

describe('when the service gives no reading', () => {
  it('shows a refusal with its message and request ID', async () => {
    stubApi(() =>
      json(413, {
        request_id: 'req-413',
        ok: false,
        error: { code: 'too_large', message: 'the photo is larger than 8 MB' },
      }),
    );
    const user = renderPage();

    await user.upload(screen.getByTestId('photo-input'), photo('IMG_1.jpg'));

    const heading = await expectFocusOn('This photo is too large');
    const banner = heading.closest('div.flex')!;
    expect(banner).toHaveTextContent('Error');
    expect(banner).toHaveTextContent('The photo is larger than 8 MB.');
    expect(banner).toHaveTextContent('Request ID: req-413');
    expect(
      within(banner as HTMLElement).queryByRole('button', {
        name: 'Try again',
      }),
    ).toBeNull();
  });

  it('offers to try again after the service failed, and reads the photo then', async () => {
    const fetch = stubApi(
      () =>
        json(500, {
          request_id: 'req-500',
          ok: false,
          error: { code: 'internal_error', message: 'the service failed' },
        }),
      answer(readAnswer),
    );
    const user = renderPage();
    await user.upload(screen.getByTestId('photo-input'), photo('IMG_2.jpg'));
    await expectFocusOn('The service failed while reading this photo');

    await user.click(screen.getByRole('button', { name: 'Try again' }));

    await expectFocusOn('Result');
    expect(predictCalls(fetch)).toHaveLength(2);
    expect(sentPhoto(fetch, 1).name).toBe('IMG_2.jpg');
  });

  it('says when the browser is offline, sends nothing, and tries again once online', async () => {
    const fetch = stubApi(answer(readAnswer));
    const user = renderPage();
    goOffline();

    await user.upload(screen.getByTestId('photo-input'), photo('IMG_3.jpg'));

    const heading = await expectFocusOn('You are offline');
    expect(heading.closest('div.flex')).toHaveTextContent(
      'Reading a photo needs the OhmSight service.',
    );
    expect(predictCalls(fetch)).toHaveLength(0);

    Reflect.deleteProperty(navigator, 'onLine');
    await user.click(screen.getByRole('button', { name: 'Try again' }));

    await expectFocusOn('Result');
  });

  it('says when the service does not answer', async () => {
    stubApi(() => Promise.reject(new TypeError('Failed to fetch')));
    const user = renderPage();

    await user.upload(screen.getByTestId('photo-input'), photo('IMG_4.jpg'));

    const heading = await expectFocusOn(
      'The OhmSight service is not answering',
    );
    expect(heading.closest('div.flex')).toHaveTextContent('make serve');
    expect(
      screen.getByRole('img', { name: 'Your photo, IMG_4.jpg' }),
    ).toBeVisible();
  });
});

describe('ways to give a photo', () => {
  it('reads a photo dropped on the page', async () => {
    const fetch = stubApi(answer(readAnswer));
    renderPage();
    const area = screen.getByRole('region', { name: 'Upload a photo' });
    const dropped = photo('dropped.jpg');
    const dataTransfer = { types: ['Files'], files: [dropped], dropEffect: '' };

    fireEvent.dragEnter(area, { dataTransfer });
    expect(
      screen.getByText('Drop the photo to read it').parentElement,
    ).toHaveClass('opacity-100');
    fireEvent.dragOver(area, { dataTransfer });
    fireEvent.drop(area, { dataTransfer });

    await expectFocusOn('Result');
    expect(sentPhoto(fetch).name).toBe('dropped.jpg');
    expect(
      screen.getByText('Drop the photo to read it').parentElement,
    ).toHaveClass('opacity-0');
  });

  it('reads a photo pasted on the page, and says when the clipboard has none', async () => {
    const fetch = stubApi(answer(readAnswer));
    renderPage();
    const paste = (files: File[]) => {
      const event = new Event('paste', { bubbles: true, cancelable: true });
      Object.defineProperty(event, 'clipboardData', { value: { files } });
      document.body.dispatchEvent(event);
    };

    paste([]);
    expect(await screen.findByRole('status')).toHaveTextContent(
      'There is no image on the clipboard.',
    );

    paste([photo('image.png', 'image/png')]);

    await expectFocusOn('Result');
    expect(sentPhoto(fetch).name).toBe('image.png');
    expect(screen.queryByText(/no image on the clipboard/)).toBeNull();
  });

  it('reads a photo chosen with the file picker', async () => {
    const fetch = stubApi(answer(readAnswer));
    const user = renderPage();
    const input = screen.getByTestId('photo-input');
    const click = vi.spyOn(input, 'click');

    await user.click(screen.getByRole('button', { name: 'Choose a photo' }));
    expect(click).toHaveBeenCalled();
    await user.upload(input, photo('IMG_5.webp', 'image/webp'));

    await expectFocusOn('Result');
    expect(sentPhoto(fetch).name).toBe('IMG_5.webp');
  });

  it('works from the keyboard alone: Tab to a sample, Enter, then another from the bar', async () => {
    stubApi(answer(readAnswer), answer(unsureAnswer));
    const user = renderPage();
    const sample = screen.getByRole('button', { name: /Five bands/ });

    for (let i = 0; i < 10 && document.activeElement !== sample; i++) {
      await user.tab();
    }
    expect(sample).toHaveFocus();
    await user.keyboard('{Enter}');
    await expectFocusOn('Result');

    const another = screen.getByRole('button', {
      name: `Read the sample: ${SMALL.title}`,
    });
    another.focus();
    await user.keyboard(' ');
    await waitFor(() =>
      expect(
        screen.getByRole('region', { name: 'Best guess' }),
      ).toBeInTheDocument(),
    );
    await expectFocusOn('Result');
  });
});
