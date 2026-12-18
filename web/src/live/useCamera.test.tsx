import { act, renderHook, waitFor } from '@testing-library/react';
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  vi,
  type Mock,
} from 'vitest';

import type { CameraEnvironment } from './camera.ts';
import { useCamera } from './useCamera.ts';

interface FakeTrack {
  stop: ReturnType<typeof vi.fn>;
  getSettings: () => MediaTrackSettings;
  addEventListener: (type: string, listener: () => void) => void;
  end: () => void;
}

function fakeStream(settings: MediaTrackSettings = { deviceId: 'cam-1' }) {
  let onEnded: (() => void) | undefined;
  const track: FakeTrack = {
    stop: vi.fn(),
    getSettings: () => settings,
    addEventListener: (type, listener) => {
      if (type === 'ended') onEnded = listener;
    },
    end: () => onEnded?.(),
  };
  const stream = {
    getTracks: () => [track],
    getVideoTracks: () => [track],
  } as unknown as MediaStream;
  return { stream, track };
}

function failWith(name: string) {
  return vi.fn(() =>
    Promise.reject(new DOMException(`${name} from the browser`, name)),
  );
}

let getUserMedia: Mock<
  (constraints: MediaStreamConstraints) => Promise<MediaStream>
>;

/** A secure page whose browser answers getUserMedia as the test says. */
const secure = (): CameraEnvironment => ({
  isSecureContext: true,
  mediaDevices: { getUserMedia },
});

beforeEach(() => {
  getUserMedia = vi.fn();
  Object.defineProperty(navigator, 'mediaDevices', {
    configurable: true,
    value: {
      getUserMedia,
      enumerateDevices: vi.fn(() =>
        Promise.resolve([
          { kind: 'videoinput', deviceId: 'cam-1', label: 'Integrated Webcam' },
          { kind: 'videoinput', deviceId: 'cam-2', label: 'USB Camera' },
        ]),
      ),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    },
  });
});

afterEach(() => {
  Reflect.deleteProperty(navigator, 'mediaDevices');
});

describe('useCamera: why the camera did not start', () => {
  it.each([
    ['NotAllowedError', 'denied'],
    ['NotFoundError', 'no-camera'],
    ['NotReadableError', 'in-use'],
    ['OverconstrainedError', 'no-camera'],
    ['UnknownError', 'unknown'],
  ])('a %s from getUserMedia is shown as %s', async (name, kind) => {
    getUserMedia = failWith(name);
    const { result } = renderHook(() => useCamera(secure));

    act(() => result.current.start());
    expect(result.current.state.status).toBe('starting');

    await waitFor(() =>
      expect(result.current.state).toEqual({
        status: 'error',
        error: { kind, detail: `${name} from the browser` },
      }),
    );
  });

  it('says a page that is not secure needs https, without asking the browser', () => {
    const { result } = renderHook(() =>
      useCamera(() => ({ isSecureContext: false, mediaDevices: undefined })),
    );

    act(() => result.current.start());

    expect(result.current.state).toEqual({
      status: 'error',
      error: { kind: 'insecure', detail: 'the page is not a secure context' },
    });
    expect(getUserMedia).not.toHaveBeenCalled();
  });

  it('says a browser without the camera API cannot use one', () => {
    const { result } = renderHook(() =>
      useCamera(() => ({ isSecureContext: true, mediaDevices: undefined })),
    );

    act(() => result.current.start());

    expect(result.current.state).toMatchObject({
      status: 'error',
      error: { kind: 'unsupported' },
    });
  });

  it('says the camera stopped when its track ends', async () => {
    const { stream, track } = fakeStream();
    getUserMedia = vi.fn(() => Promise.resolve(stream));
    const { result } = renderHook(() => useCamera(secure));

    act(() => result.current.start());
    await waitFor(() => expect(result.current.state.status).toBe('on'));
    act(() => track.end());

    expect(result.current.state).toMatchObject({
      status: 'error',
      error: { kind: 'ended' },
    });
  });
});

describe('useCamera: running', () => {
  it('starts, lists the cameras, and stops every track on stop', async () => {
    const { stream, track } = fakeStream({
      deviceId: 'cam-1',
      facingMode: 'user',
    });
    getUserMedia = vi.fn(() => Promise.resolve(stream));
    const { result } = renderHook(() => useCamera(secure));

    act(() => result.current.start());

    await waitFor(() =>
      expect(result.current.state).toEqual({
        status: 'on',
        stream,
        deviceId: 'cam-1',
      }),
    );
    expect(getUserMedia).toHaveBeenCalledWith({
      audio: false,
      video: {
        width: { ideal: 1280 },
        height: { ideal: 720 },
        facingMode: { ideal: 'environment' },
      },
    });
    await waitFor(() =>
      expect(result.current.devices).toEqual([
        { id: 'cam-1', label: 'Integrated Webcam' },
        { id: 'cam-2', label: 'USB Camera' },
      ]),
    );
    expect(result.current.mirror).toBe(true);

    act(() => result.current.stop());

    expect(result.current.state).toEqual({ status: 'off' });
    expect(track.stop).toHaveBeenCalled();
  });

  it('does not mirror a back camera, unless the user says so', async () => {
    const { stream } = fakeStream({
      deviceId: 'back',
      facingMode: 'environment',
    });
    getUserMedia = vi.fn(() => Promise.resolve(stream));
    const { result } = renderHook(() => useCamera(secure));

    act(() => result.current.start());
    await waitFor(() => expect(result.current.state.status).toBe('on'));
    expect(result.current.mirror).toBe(false);

    act(() => result.current.setMirror(true));
    expect(result.current.mirror).toBe(true);
  });

  it('switches to the camera picked, stopping the one before', async () => {
    const first = fakeStream({ deviceId: 'cam-1' });
    const second = fakeStream({ deviceId: 'cam-2' });
    getUserMedia = vi
      .fn()
      .mockResolvedValueOnce(first.stream)
      .mockResolvedValueOnce(second.stream);
    const { result } = renderHook(() => useCamera(secure));

    act(() => result.current.start());
    await waitFor(() => expect(result.current.state.status).toBe('on'));
    act(() => result.current.selectDevice('cam-2'));

    await waitFor(() =>
      expect(result.current.state).toMatchObject({ deviceId: 'cam-2' }),
    );
    expect(first.track.stop).toHaveBeenCalled();
    const asked = getUserMedia.mock.lastCall?.[0] as MediaStreamConstraints;
    expect(asked.video).toMatchObject({ deviceId: { exact: 'cam-2' } });
  });

  it('falls back to the default camera when the one picked is gone', async () => {
    const { stream } = fakeStream({ deviceId: 'cam-1' });
    getUserMedia = vi
      .fn()
      .mockRejectedValueOnce(
        new DOMException('no such camera', 'OverconstrainedError'),
      )
      .mockResolvedValueOnce(stream);
    const { result } = renderHook(() => useCamera(secure));

    act(() => result.current.start('unplugged'));

    await waitFor(() =>
      expect(result.current.state).toMatchObject({
        status: 'on',
        deviceId: 'cam-1',
      }),
    );
    expect(getUserMedia).toHaveBeenCalledTimes(2);
  });

  it('turns a camera that arrives after stop off at once', async () => {
    const { stream, track } = fakeStream();
    let answer: (stream: MediaStream) => void = () => undefined;
    getUserMedia = vi.fn(
      () =>
        new Promise<MediaStream>((resolve) => {
          answer = resolve;
        }),
    );
    const { result } = renderHook(() => useCamera(secure));

    act(() => result.current.start());
    act(() => result.current.stop());
    await act(async () => {
      answer(stream);
      await Promise.resolve();
    });

    expect(result.current.state).toEqual({ status: 'off' });
    expect(track.stop).toHaveBeenCalled();
  });

  it('turns the camera off when the component using it goes', async () => {
    const { stream, track } = fakeStream();
    getUserMedia = vi.fn(() => Promise.resolve(stream));
    const { result, unmount } = renderHook(() => useCamera(secure));

    act(() => result.current.start());
    await waitFor(() => expect(result.current.state.status).toBe('on'));
    unmount();

    expect(track.stop).toHaveBeenCalled();
  });
});
