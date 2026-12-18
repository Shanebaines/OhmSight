import { useCallback, useEffect, useRef, useState } from 'react';

import {
  cameraErrorOf,
  camerasOf,
  constraintsFor,
  currentEnvironment,
  mirrorByDefault,
  unavailableReason,
  type CameraDevice,
  type CameraEnvironment,
  type CameraError,
} from './camera.ts';

export type CameraState =
  | { status: 'off' }
  | { status: 'starting' }
  | { status: 'on'; stream: MediaStream; deviceId: string | null }
  | { status: 'error'; error: CameraError };

export interface Camera {
  state: CameraState;
  /** The cameras found; labelled once the camera has been allowed. */
  devices: CameraDevice[];
  /** Whether the view is mirrored. Only the view: never the frames sent. */
  mirror: boolean;
  setMirror: (mirror: boolean) => void;
  /** Ask for the camera (the chosen one, or the browser's default). */
  start: (deviceId?: string | null) => void;
  /** Switch to another camera; it starts if the camera is on. */
  selectDevice: (deviceId: string) => void;
  /** Stop the camera and let the browser release it. */
  stop: () => void;
}

function stopTracks(stream: MediaStream): void {
  for (const track of stream.getTracks()) track.stop();
}

function isMissingDevice(error: unknown): boolean {
  const name = (error as { name?: unknown } | null)?.name;
  return name === 'OverconstrainedError' || name === 'NotFoundError';
}

/**
 * The camera: start and stop it, list and pick cameras, mirror the view.
 *
 * Starting asks for video only, ideally 1280 × 720 (camera.ts). A failure is
 * turned into a kind the page can explain (denied, no camera, in use, not a
 * secure page, ...). A camera that was chosen but is gone falls back to the
 * default one. The tracks are stopped on stop(), when another start
 * replaces them, and when the component using the hook goes, so the browser
 * turns the camera off.
 */
export function useCamera(
  environment: () => CameraEnvironment = currentEnvironment,
): Camera {
  const [state, setState] = useState<CameraState>({ status: 'off' });
  const [devices, setDevices] = useState<CameraDevice[]>([]);
  const [mirror, setMirrorState] = useState(true);
  const mirrorChosen = useRef(false);
  const stream = useRef<MediaStream | null>(null);
  /** Counts starts and stops, so a late answer to an old start is thrown away. */
  const generation = useRef(0);
  const deviceId = useRef<string | null>(null);

  const release = useCallback(() => {
    if (stream.current !== null) stopTracks(stream.current);
    stream.current = null;
  }, []);

  const listDevices = useCallback(async () => {
    const media = navigator.mediaDevices as MediaDevices | undefined;
    if (typeof media?.enumerateDevices !== 'function') return;
    try {
      setDevices(camerasOf(await media.enumerateDevices()));
    } catch {
      // The list is a convenience: without it, the default camera is used.
    }
  }, []);

  const start = useCallback(
    (chosen: string | null = deviceId.current) => {
      const mine = ++generation.current;
      release();
      const env = environment();
      const unavailable = unavailableReason(env);
      if (unavailable !== null) {
        setState({ status: 'error', error: unavailable });
        return;
      }
      const media = env.mediaDevices!;
      setState({ status: 'starting' });

      const ask = async (): Promise<MediaStream> => {
        try {
          return await media.getUserMedia(constraintsFor(chosen));
        } catch (error) {
          if (chosen === null || !isMissingDevice(error)) throw error;
          // The camera chosen is gone: use the default one.
          chosen = null;
          return media.getUserMedia(constraintsFor(null));
        }
      };

      ask().then(
        (got) => {
          if (mine !== generation.current) {
            stopTracks(got);
            return;
          }
          stream.current = got;
          const track = got.getVideoTracks()[0];
          const settings = track?.getSettings();
          deviceId.current = settings?.deviceId ?? chosen;
          if (!mirrorChosen.current) {
            setMirrorState(mirrorByDefault(settings?.facingMode));
          }
          track?.addEventListener('ended', () => {
            if (mine !== generation.current) return;
            release();
            setState({
              status: 'error',
              error: { kind: 'ended', detail: 'the camera track ended' },
            });
          });
          setState({ status: 'on', stream: got, deviceId: deviceId.current });
          void listDevices();
        },
        (error: unknown) => {
          if (mine !== generation.current) return;
          setState({ status: 'error', error: cameraErrorOf(error) });
        },
      );
    },
    [environment, listDevices, release],
  );

  const stop = useCallback(() => {
    generation.current += 1;
    release();
    setState({ status: 'off' });
  }, [release]);

  const selectDevice = useCallback(
    (id: string) => {
      deviceId.current = id;
      if (stream.current !== null) start(id);
    },
    [start],
  );

  const setMirror = useCallback((value: boolean) => {
    mirrorChosen.current = true;
    setMirrorState(value);
  }, []);

  // Keep the list of cameras up to date as cameras come and go.
  useEffect(() => {
    const media = navigator.mediaDevices as MediaDevices | undefined;
    if (typeof media?.addEventListener !== 'function') return;
    const onChange = () => void listDevices();
    media.addEventListener('devicechange', onChange);
    return () => media.removeEventListener('devicechange', onChange);
  }, [listDevices]);

  // The page is going: turn the camera off.
  useEffect(
    () => () => {
      generation.current += 1;
      release();
    },
    [release],
  );

  return { state, devices, mirror, setMirror, start, selectDevice, stop };
}
