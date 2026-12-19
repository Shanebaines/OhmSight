/**
 * Live camera mode, with the camera mocked (getUserMedia), the stream mocked
 * (a fake WebSocket fed the service's real answers), the picture mocked
 * (jsdom cannot draw) and POST /api/predict mocked with real answers.
 */
import { act, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  vi,
  type Mock,
} from 'vitest';

import type { PredictResponse } from '../api/types.ts';
import { ToastProvider } from '../components/ToastProvider.tsx';
import { HIDDEN_STOP_MS, LiveView } from './LiveView.tsx';
import { pictureBlob } from './picture.ts';
import { STEADY_FRAMES } from './steady.ts';
import { NO_RESISTOR, READ, streamResult, UNSURE } from './streamFixtures.ts';

vi.mock('./picture.ts', async (importOriginal) => ({
  ...(await importOriginal<object>()),
  pictureBlob: vi.fn(),
}));
const makePicture = vi.mocked(pictureBlob);

class FakeSocket {
  static all: FakeSocket[] = [];
  readyState = 0;
  bufferedAmount = 0;
  onopen: ((event: Event) => void) | null = null;
  onclose: ((event: CloseEvent) => void) | null = null;
  onmessage: ((event: MessageEvent) => void) | null = null;
  onerror: ((event: Event) => void) | null = null;
  closed: number | null = null;
  readonly url: string;

  constructor(url: string) {
    this.url = url;
    FakeSocket.all.push(this);
  }
  send() {}
  close(code?: number) {
    this.closed = code ?? 1000;
    this.readyState = 3;
  }
  open() {
    act(() => {
      this.readyState = 1;
      this.onopen?.(new Event('open'));
    });
  }
  answer(data: unknown) {
    act(() =>
      this.onmessage?.(
        new MessageEvent('message', { data: JSON.stringify(data) }),
      ),
    );
  }
  /** `count` answers in a row, from frame `from`. */
  answers(answer: PredictResponse, from: number, count: number) {
    for (let i = 0; i < count; i++) this.answer(streamResult(answer, from + i));
  }
}

const track = {
  stop: vi.fn(),
  getSettings: () => ({ deviceId: 'cam-1', facingMode: 'user' }),
  addEventListener: vi.fn(),
};
const stream = {
  getTracks: () => [track],
  getVideoTracks: () => [track],
} as unknown as MediaStream;

let getUserMedia: Mock<
  (constraints: MediaStreamConstraints) => Promise<MediaStream>
>;

/** Mock fetch: each POST /api/predict gets the next answer. */
function stubPredict(...answers: PredictResponse[]) {
  const queue = [...answers];
  const fetch = vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
    void input;
    void init;
    const body = queue.shift();
    if (body === undefined) throw new Error('no answer left for /api/predict');
    return Promise.resolve(
      new Response(JSON.stringify(body), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    );
  });
  vi.stubGlobal('fetch', fetch);
  return fetch;
}

beforeEach(() => {
  FakeSocket.all = [];
  track.stop.mockClear();
  getUserMedia = vi.fn(() => Promise.resolve(stream));
  vi.stubGlobal('WebSocket', FakeSocket);
  makePicture.mockResolvedValue(new Blob(['png bytes'], { type: 'image/png' }));
  Object.defineProperty(window, 'isSecureContext', {
    configurable: true,
    value: true,
  });
  Object.defineProperty(navigator, 'mediaDevices', {
    configurable: true,
    value: {
      getUserMedia: (constraints: MediaStreamConstraints) =>
        getUserMedia(constraints),
      enumerateDevices: () =>
        Promise.resolve([
          { kind: 'videoinput', deviceId: 'cam-1', label: 'Integrated Webcam' },
        ]),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    },
  });
  // jsdom has no object URLs; the picture is shown from one.
  Object.defineProperty(URL, 'createObjectURL', {
    configurable: true,
    value: vi.fn(() => 'blob:picture'),
  });
  Object.defineProperty(URL, 'revokeObjectURL', {
    configurable: true,
    value: vi.fn(),
  });
  // jsdom plays no video.
  vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue(undefined);
});

afterEach(() => {
  Reflect.deleteProperty(navigator, 'mediaDevices');
  Reflect.deleteProperty(window, 'isSecureContext');
  Reflect.deleteProperty(document, 'visibilityState');
  vi.useRealTimers();
});

function renderLive() {
  const onUseUpload = vi.fn();
  const user = userEvent.setup();
  const { unmount } = render(
    <ToastProvider>
      <LiveView onUseUpload={onUseUpload} />
    </ToastProvider>,
  );
  return { user, onUseUpload, unmount };
}

async function startCamera(user: ReturnType<typeof userEvent.setup>) {
  await user.click(screen.getByRole('button', { name: 'Start camera' }));
  const heading = screen.getByRole('heading', { name: 'Live reading' });
  await waitFor(() => expect(heading).toHaveFocus());
  await waitFor(() => expect(FakeSocket.all).toHaveLength(1));
  return FakeSocket.all[0]!;
}

function finding() {
  return screen.getByRole('meter', { name: 'Finding the resistor' });
}

function sentPicture(fetch: ReturnType<typeof stubPredict>): File {
  const init = fetch.mock.calls[0]![1]!;
  return (init.body as FormData).get('image') as File;
}

describe('before the camera starts', () => {
  it('says frames are not saved, and asks for nothing until Start camera', () => {
    renderLive();
    expect(
      screen.getByText(/Frames are processed in memory and are not saved/),
    ).toBeVisible();
    expect(screen.getByText(/Start the camera to read a resistor live/));
    expect(getUserMedia).not.toHaveBeenCalled();
  });
});

describe('reading live', () => {
  it('streams to the service, previews its vote and counts the resistor found', async () => {
    const { user } = renderLive();
    const socket = await startCamera(user);
    expect(socket.url).toBe('ws://localhost:3000/api/stream');

    socket.open();
    expect(screen.getByText('Connected: reading live')).toBeInTheDocument();

    socket.answer(streamResult(NO_RESISTOR, 1));
    expect(
      screen.getByText(/Hold one resistor up to the camera/),
    ).toBeInTheDocument();
    expect(finding()).toHaveAttribute('aria-valuenow', '0');

    socket.answers(READ, 2, 3);
    expect(screen.getByRole('region', { name: 'Reading' })).toHaveTextContent(
      '5.23 kΩ±0.5%',
    );
    expect(finding()).toHaveAttribute('aria-valuenow', '3');

    // A frame without the resistor starts the count again.
    socket.answer(streamResult(NO_RESISTOR, 5));
    expect(finding()).toHaveAttribute('aria-valuenow', '0');
    expect(makePicture).not.toHaveBeenCalled();
    expect(socket.closed).toBeNull();
  });

  it('stops the stream and the camera when the user stops it', async () => {
    const { user } = renderLive();
    const socket = await startCamera(user);
    socket.open();

    await user.click(screen.getByRole('button', { name: 'Stop camera' }));

    expect(track.stop).toHaveBeenCalled();
    expect(socket.closed).toBe(1000);
    expect(screen.getByRole('button', { name: 'Start camera' })).toHaveFocus();
  });

  it('pauses while the tab is hidden, and turns the camera off after 30 s', async () => {
    const { user } = renderLive();
    const socket = await startCamera(user);
    socket.open();
    vi.useFakeTimers();

    Object.defineProperty(document, 'visibilityState', {
      configurable: true,
      get: () => 'hidden',
    });
    act(() => {
      document.dispatchEvent(new Event('visibilitychange'));
    });
    expect(socket.closed).toBe(1000);
    expect(
      screen.getByText('Paused while the tab is hidden'),
    ).toBeInTheDocument();
    expect(track.stop).not.toHaveBeenCalled();

    act(() => {
      vi.advanceTimersByTime(HIDDEN_STOP_MS);
    });

    expect(track.stop).toHaveBeenCalled();
    expect(
      screen.getByText(/turned off because this tab was hidden/),
    ).toBeInTheDocument();
  });

  it('closes the stream and releases the camera when the view goes', async () => {
    const { user, unmount } = renderLive();
    const socket = await startCamera(user);
    socket.open();
    expect(track.stop).not.toHaveBeenCalled();

    unmount();

    expect(track.stop).toHaveBeenCalled();
    expect(socket.closed).toBe(1000);
  });
});

describe('the picture, once the resistor is steadily found', () => {
  it(`is taken after ${STEADY_FRAMES} frames in a row, sent as a PNG and read like an upload`, async () => {
    const fetch = stubPredict(READ);
    const { user } = renderLive();
    const socket = await startCamera(user);
    socket.open();

    socket.answers(READ, 1, STEADY_FRAMES - 1);
    expect(makePicture).not.toHaveBeenCalled();
    expect(socket.closed).toBeNull();

    socket.answer(streamResult(READ, STEADY_FRAMES));

    expect(socket.closed).toBe(1000);
    expect(makePicture).toHaveBeenCalledOnce();
    const result = await screen.findByRole('heading', { name: 'Result' });
    await waitFor(() => expect(result).toHaveFocus());
    expect(screen.getByText('Picture taken')).toBeInTheDocument();
    expect(
      screen.getByRole('region', { name: 'Resistance' }),
    ).toHaveTextContent('5.23 kΩ');
    expect(screen.getByRole('region', { name: 'Step by step' })).toBeVisible();

    const sent = sentPicture(fetch);
    expect(fetch.mock.calls[0]![0]).toBe('/api/predict');
    expect(sent.name).toBe('Camera picture');
    expect(sent.type).toBe('image/png');

    // The live view is out of the way while the result shows.
    expect(screen.queryByRole('heading', { name: 'Live reading' })).toBeNull();
    // jsdom keeps no frame, so there is nothing to save.
    expect(
      screen.getByRole('button', { name: 'Capture snapshot' }),
    ).toBeDisabled();

    // An answer still on its way changes nothing.
    socket.answer(streamResult(UNSURE, STEADY_FRAMES + 1));
    expect(
      screen.getByRole('region', { name: 'Resistance' }),
    ).toHaveTextContent('5.23 kΩ');
    expect(fetch).toHaveBeenCalledOnce();
  });

  it('reads again on a fresh connection after Scan again', async () => {
    stubPredict(READ);
    const { user } = renderLive();
    const socket = await startCamera(user);
    socket.open();
    socket.answers(READ, 1, STEADY_FRAMES);
    await screen.findByRole('heading', { name: 'Result' });

    await user.click(screen.getByRole('button', { name: 'Scan again' }));

    expect(screen.queryByText('Picture taken')).toBeNull();
    const heading = screen.getByRole('heading', { name: 'Live reading' });
    await waitFor(() => expect(heading).toHaveFocus());
    expect(finding()).toHaveAttribute('aria-valuenow', '0');
    await waitFor(() => expect(FakeSocket.all).toHaveLength(2));
    const fresh = FakeSocket.all[1]!;
    fresh.open();
    fresh.answer(streamResult(UNSURE, 1));
    expect(screen.getByRole('region', { name: 'Reading' })).toHaveTextContent(
      '13 Ω±1%',
    );
  });

  it('says so when the picture shows no resistor, with Scan again', async () => {
    stubPredict(NO_RESISTOR);
    const { user } = renderLive();
    const socket = await startCamera(user);
    socket.open();
    socket.answers(READ, 1, STEADY_FRAMES);

    await screen.findByRole('heading', { name: 'No resistor found' });
    // One in the picture's bar, one with the tips under "No resistor found".
    const again = screen.getAllByRole('button', { name: 'Scan again' });
    expect(again).toHaveLength(2);
    expect(
      screen.queryByRole('button', { name: 'Choose another photo' }),
    ).toBeNull();

    await user.click(again[1]!);
    await waitFor(() => expect(FakeSocket.all).toHaveLength(2));
  });

  it('keeps the result when the camera is stopped, and starts it again on Scan again', async () => {
    stubPredict(READ);
    const { user } = renderLive();
    const socket = await startCamera(user);
    socket.open();
    socket.answers(READ, 1, STEADY_FRAMES);
    await screen.findByRole('heading', { name: 'Result' });

    await user.click(screen.getByRole('button', { name: 'Stop camera' }));

    expect(track.stop).toHaveBeenCalled();
    expect(
      screen.getByRole('region', { name: 'Resistance' }),
    ).toHaveTextContent('5.23 kΩ');
    expect(screen.queryByRole('button', { name: 'Stop camera' })).toBeNull();

    await user.click(screen.getByRole('button', { name: 'Scan again' }));
    expect(getUserMedia).toHaveBeenCalledTimes(2);
    await waitFor(() =>
      expect(
        screen.getByRole('heading', { name: 'Live reading' }),
      ).toHaveFocus(),
    );
  });

  it('goes on streaming, with a message, when the browser cannot make the picture', async () => {
    makePicture.mockResolvedValue(null);
    const fetch = stubPredict();
    const { user } = renderLive();
    const socket = await startCamera(user);
    socket.open();
    socket.answers(READ, 1, STEADY_FRAMES);

    expect(
      await screen.findByText('The picture was not taken'),
    ).toBeInTheDocument();
    expect(fetch).not.toHaveBeenCalled();
    await waitFor(() => expect(FakeSocket.all).toHaveLength(2));
    expect(finding()).toHaveAttribute('aria-valuenow', '0');
  });
});

describe('when the camera cannot start', () => {
  it('shows the help for a blocked camera, focused, with Try again and Upload', async () => {
    getUserMedia = vi.fn(() =>
      Promise.reject(new DOMException('Permission denied', 'NotAllowedError')),
    );
    const { user, onUseUpload } = renderLive();

    await user.click(screen.getByRole('button', { name: 'Start camera' }));

    const heading = await screen.findByRole('heading', {
      name: 'The camera is blocked',
    });
    await waitFor(() => expect(heading).toHaveFocus());
    expect(
      screen.getByText(/Set Camera to Allow for this site/),
    ).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Try again' }));
    expect(getUserMedia).toHaveBeenCalledTimes(2);
    await user.click(
      await screen.findByRole('button', { name: 'Use Upload instead' }),
    );
    expect(onUseUpload).toHaveBeenCalledOnce();
  });

  it('explains a page that is not secure, without a pointless Try again', async () => {
    Object.defineProperty(window, 'isSecureContext', {
      configurable: true,
      value: false,
    });
    const { user } = renderLive();

    await user.click(screen.getByRole('button', { name: 'Start camera' }));

    expect(
      await screen.findByRole('heading', {
        name: 'The camera needs a secure page',
      }),
    ).toHaveFocus();
    expect(screen.queryByRole('button', { name: 'Try again' })).toBeNull();
    expect(getUserMedia).not.toHaveBeenCalled();
  });

  it.each([
    ['NotFoundError', 'No camera was found'],
    ['NotReadableError', 'The camera is in use'],
  ])('a %s shows "%s"', async (name, title) => {
    getUserMedia = vi.fn(() => Promise.reject(new DOMException('', name)));
    const { user } = renderLive();
    await user.click(screen.getByRole('button', { name: 'Start camera' }));
    expect(
      await screen.findByRole('heading', { name: title }),
    ).toBeInTheDocument();
  });
});
