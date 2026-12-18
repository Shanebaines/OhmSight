/**
 * Live camera mode, with the camera mocked (getUserMedia) and the stream
 * mocked (a fake WebSocket fed the service's real answers).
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

import { ToastProvider } from '../components/ToastProvider.tsx';
import { HIDDEN_STOP_MS, LiveView } from './LiveView.tsx';
import { NO_RESISTOR, READ, streamResult, UNSURE } from './streamFixtures.ts';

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

beforeEach(() => {
  FakeSocket.all = [];
  track.stop.mockClear();
  getUserMedia = vi.fn(() => Promise.resolve(stream));
  vi.stubGlobal('WebSocket', FakeSocket);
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
  it('streams to the service and follows its vote', async () => {
    const { user } = renderLive();
    const socket = await startCamera(user);
    expect(socket.url).toBe('ws://localhost:3000/api/stream');

    socket.open();
    expect(screen.getByText('Connected: reading live')).toBeInTheDocument();

    socket.answer(streamResult(NO_RESISTOR, 1));
    expect(
      screen.getByText(/Hold one resistor up to the camera/),
    ).toBeInTheDocument();

    socket.answer(streamResult(READ, 2, { streak: 3 }));
    expect(screen.getByRole('region', { name: 'Reading' })).toHaveTextContent(
      '5.23 kΩ±0.5%',
    );
    expect(
      screen.getByRole('meter', { name: 'Holding steady' }),
    ).toHaveAttribute('aria-valuenow', '3');
  });

  it('locks when the service does: frozen readout, "Locked", then Scan again', async () => {
    const { user } = renderLive();
    const socket = await startCamera(user);
    socket.open();
    socket.answer(streamResult(READ, 1, { streak: 7 }));
    socket.answer(streamResult(READ, 2, { streak: 8, locked: true }));

    expect(screen.getByText('Locked')).toBeInTheDocument();
    expect(
      screen.getByRole('region', { name: 'Locked reading' }),
    ).toHaveTextContent('5.23 kΩ');
    expect(
      screen.getByText('Paused: the reading is locked'),
    ).toBeInTheDocument();
    expect(socket.closed).toBe(1000);
    await waitFor(() =>
      expect(screen.getByText('Locked on 5.23 kΩ ±0.5%.')).toBeInTheDocument(),
    );
    // No picture was kept in jsdom, so there is nothing to save.
    expect(
      screen.getByRole('button', { name: 'Capture snapshot' }),
    ).toBeDisabled();

    // An answer still on its way changes nothing.
    socket.answer(streamResult(UNSURE, 3, { value: '13 Ω ±1%' }));
    expect(
      screen.getByRole('region', { name: 'Locked reading' }),
    ).toHaveTextContent('5.23 kΩ');

    await user.click(screen.getByRole('button', { name: 'Scan again' }));

    expect(screen.queryByText('Locked')).not.toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'Live reading' })).toHaveFocus();
    await waitFor(() => expect(FakeSocket.all).toHaveLength(2));
    const fresh = FakeSocket.all[1]!;
    fresh.open();
    fresh.answer(streamResult(UNSURE, 1));
    expect(screen.getByRole('region', { name: 'Reading' })).toHaveTextContent(
      '13 Ω±1%',
    );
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
