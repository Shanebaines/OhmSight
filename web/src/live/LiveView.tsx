import {
  useCallback,
  useEffect,
  useId,
  useReducer,
  useRef,
  useState,
} from 'react';

import type { StreamResult } from '../api/types.ts';
import { Button } from '../components/Button.tsx';
import {
  CameraIcon,
  GaugeIcon,
  InfoIcon,
  StopIcon,
} from '../components/icons.tsx';
import { useToast } from '../components/useToast.ts';
import { ViewfinderCorners } from '../components/ViewfinderCorners.tsx';
import { cx } from '../lib/cx.ts';
import { NO_TRACK, trackBox, type BoxTrack } from './boxFilter.ts';
import { CameraHelp } from './CameraHelp.tsx';
import { ConnectionBadge, type PauseReason } from './ConnectionBadge.tsx';
import type { ConnectionStatus } from './connection.ts';
import { LiveOverlay } from './LiveOverlay.tsx';
import { LiveReadout } from './LiveReadout.tsx';
import type { Size } from './overlay.ts';
import { overlayPalette } from './palette.ts';
import { PerfPanel } from './PerfPanel.tsx';
import { liveReducer, NO_READING, readoutOf } from './reading.ts';
import { DEFAULT_FPS, MAX_FPS } from './scheduler.ts';
import { LiveSession, type PerfStats } from './session.ts';
import { download, snapshotBlob, snapshotName } from './snapshot.ts';
import {
  LUMA_FRAMES,
  logTip,
  nextTip,
  NO_TIPS,
  TIPS,
  VALUE_FRAMES,
  type TipLog,
} from './tips.ts';
import { useCamera } from './useCamera.ts';
import { useOverlayTheme } from './useOverlayTheme.ts';

/** A tab hidden this long turns the camera off. */
export const HIDDEN_STOP_MS = 30_000;
/** Rates the user can pick, in frames a second. */
const FPS_CHOICES = [4, DEFAULT_FPS, 12, MAX_FPS] as const;
/** How long a new voted value must stay before it is announced (ms). */
const ANNOUNCE_AFTER_MS = 1500;
const NO_STATS: PerfStats = { roundTripMs: null, serviceFps: null };

interface LiveViewProps {
  /** Switch the page to Upload mode. */
  onUseUpload: () => void;
}

/**
 * Live camera mode: the camera's view with the overlay, the live readout,
 * and the camera's settings. Frames go to WS /api/stream and are read in
 * memory; nothing is kept unless the user saves a snapshot.
 */
export function LiveView({ onUseUpload }: LiveViewProps) {
  const camera = useCamera();
  const { start: startCameraStream, stop: stopCameraStream } = camera;
  const toast = useToast();
  const theme = useOverlayTheme();

  const video = useRef<HTMLVideoElement>(null);
  const session = useRef<LiveSession | null>(null);
  const heading = useRef<HTMLHeadingElement>(null);
  const helpHeading = useRef<HTMLHeadingElement>(null);
  const startButton = useRef<HTMLButtonElement>(null);
  const shownStatus = useRef(camera.state.status);
  const lockedRef = useRef(false);
  const lumas = useRef<number[]>([]);
  const values = useRef<(string | null)[]>([]);
  const tipLog = useRef<TipLog>(NO_TIPS);

  const [reading, dispatch] = useReducer(liveReducer, NO_READING);
  const [track, setTrack] = useState<BoxTrack>(NO_TRACK);
  const [status, setStatus] = useState<ConnectionStatus>({ kind: 'idle' });
  const [still, setStill] = useState<ImageBitmap | null>(null);
  const [videoSize, setVideoSize] = useState<Size | null>(null);
  const [fps, setFps] = useState<number>(DEFAULT_FPS);
  const [showPerf, setShowPerf] = useState(false);
  const [hidden, setHidden] = useState(
    () => document.visibilityState === 'hidden',
  );
  const [stoppedWhileHidden, setStoppedWhileHidden] = useState(false);
  const [announcement, setAnnouncement] = useState('');

  const ids = {
    camera: useId(),
    fps: useId(),
    mirror: useId(),
    perf: useId(),
    settings: useId(),
  };

  const on = camera.state.status === 'on';
  const stream = camera.state.status === 'on' ? camera.state.stream : null;
  const deviceId = camera.state.status === 'on' ? camera.state.deviceId : null;
  const locked = reading.locked !== null;
  const paused: PauseReason | null = !on
    ? null
    : locked
      ? 'locked'
      : hidden
        ? 'hidden'
        : null;
  const readout = on ? readoutOf(reading) : null;

  /** Forget the last reading: a fresh start. */
  const forget = useCallback(() => {
    lockedRef.current = false;
    values.current = [];
    lumas.current = [];
    dispatch({ type: 'clear' });
    setTrack(NO_TRACK);
    setStill(null);
  }, []);

  const startCamera = (deviceId?: string | null) => {
    forget();
    setStoppedWhileHidden(false);
    startCameraStream(deviceId);
  };

  const stopCamera = useCallback(() => {
    forget();
    stopCameraStream();
  }, [forget, stopCameraStream]);

  // The camera's picture in the video element.
  useEffect(() => {
    const element = video.current;
    if (element === null) return;
    element.srcObject = stream;
    if (stream !== null) {
      const playing = element.play() as Promise<void> | undefined;
      playing?.catch(() => undefined);
    }
  }, [stream]);

  // One session per camera stream: frames out, answers in.
  useEffect(() => {
    const element = video.current;
    if (stream === null || element === null) return;
    const live = new LiveSession(
      element,
      {
        onStatus: setStatus,
        onLuma: (luma) => {
          lumas.current = [...lumas.current, luma].slice(-LUMA_FRAMES);
        },
        onResult: (result: StreamResult) => {
          if (lockedRef.current) return;
          if (result.smoothing.locked && result.smoothing.value !== null) {
            // Lock now, before the next answer replaces this frame's picture.
            lockedRef.current = true;
            setStill(live.takeStill(result.frame_id));
            live.pause();
            setAnnouncement(`Locked on ${result.smoothing.value}.`);
          }
          dispatch({ type: 'result', result });
          setTrack((current) =>
            trackBox(current, result.resistor?.box ?? null),
          );
          values.current = [
            ...values.current,
            result.value?.text ?? null,
          ].slice(-VALUE_FRAMES);
          if (lockedRef.current) return;
          const now = performance.now();
          const tip = nextTip(
            lumas.current,
            values.current,
            tipLog.current,
            now,
          );
          if (tip !== null) {
            tipLog.current = logTip(tipLog.current, tip, now);
            toast.notify({ tone: 'info', ...TIPS[tip] });
          }
        },
      },
      { fps: DEFAULT_FPS },
    );
    session.current = live;
    return () => {
      live.dispose();
      session.current = null;
    };
  }, [stream, toast]);

  // The chosen rate, for the session of this stream.
  useEffect(() => {
    if (session.current !== null) session.current.fps = fps;
  }, [fps, stream]);

  // Stream while the camera is on, unless the reading is locked or the tab
  // is hidden.
  useEffect(() => {
    const live = session.current;
    if (live === null) return;
    if (paused === null) live.start();
    else live.pause();
  }, [paused, stream]);

  // The tab: pause while hidden; after 30 s hidden, turn the camera off.
  useEffect(() => {
    const onVisibility = () => setHidden(document.visibilityState === 'hidden');
    document.addEventListener('visibilitychange', onVisibility);
    return () => document.removeEventListener('visibilitychange', onVisibility);
  }, []);
  useEffect(() => {
    if (!hidden || !on) return;
    const timer = window.setTimeout(() => {
      stopCamera();
      setStoppedWhileHidden(true);
    }, HIDDEN_STOP_MS);
    return () => window.clearTimeout(timer);
  }, [hidden, on, stopCamera]);

  // Leaving the page for another (or the browser's back-forward cache).
  useEffect(() => {
    window.addEventListener('pagehide', stopCamera);
    return () => window.removeEventListener('pagehide', stopCamera);
  }, [stopCamera]);

  // A frozen frame is let go when replaced or when the view goes.
  useEffect(() => () => still?.close(), [still]);

  // Focus follows the camera: to the reading when it starts, to the help
  // when it fails, back to "Start camera" when it stops.
  useEffect(() => {
    const before = shownStatus.current;
    const now = camera.state.status;
    shownStatus.current = now;
    if (before === now) return;
    if (now === 'on') heading.current?.focus();
    else if (now === 'error') helpHeading.current?.focus();
    else if (now === 'off' && before !== 'starting')
      startButton.current?.focus();
  }, [camera.state.status]);

  // Announce a new voted value once it has held for a moment.
  const voted = !locked && readout !== null ? readout.text : null;
  useEffect(() => {
    if (voted === null) return;
    const timer = window.setTimeout(
      () => setAnnouncement(`Reading ${voted}.`),
      ANNOUNCE_AFTER_MS,
    );
    return () => window.clearTimeout(timer);
  }, [voted]);

  const scanAgain = () => {
    forget();
    setAnnouncement('Scanning again.');
    heading.current?.focus();
  };

  const saveSnapshot = async () => {
    const lockedOn = reading.locked;
    if (still === null || lockedOn === null) return;
    const blob = await snapshotBlob(
      still,
      lockedOn,
      lockedOn.smoothing.value ?? '',
      overlayPalette(theme),
    );
    if (blob === null) {
      toast.notify({
        tone: 'error',
        title: 'The snapshot was not saved',
        message: 'The browser could not make the picture. Try again.',
      });
      return;
    }
    const name = snapshotName();
    download(blob, name);
    toast.notify({
      title: 'Snapshot saved',
      message: `${name} is in your downloads.`,
    });
  };

  const readStats = useCallback(() => session.current?.stats() ?? NO_STATS, []);

  const shown = reading.locked ?? (on ? reading.latest : null);
  const overlayBox = reading.locked
    ? (reading.locked.resistor?.box ?? null)
    : track.box;
  const corners = locked
    ? 'locked'
    : on && track.box !== null
      ? 'idle'
      : 'searching';

  return (
    <section aria-label="Live camera" className="mt-8">
      <p role="status" className="sr-only">
        {announcement}
      </p>
      <div className="grid gap-8 lg:grid-cols-12">
        <div className="lg:col-span-7">
          {camera.state.status === 'error' ? (
            <CameraHelp
              error={camera.state.error}
              headingRef={helpHeading}
              onRetry={() => startCamera()}
              onUseUpload={onUseUpload}
            />
          ) : (
            <ViewfinderCorners
              state={on ? corners : 'idle'}
              size="clamp(12px, 6%, 32px)"
              className="p-3"
            >
              <div
                className="relative overflow-hidden rounded-xl border border-line bg-main-tint"
                style={{
                  aspectRatio:
                    on && videoSize !== null
                      ? `${videoSize.width} / ${videoSize.height}`
                      : '16 / 9',
                }}
              >
                <video
                  ref={video}
                  muted
                  playsInline
                  aria-hidden="true"
                  onLoadedMetadata={(event) =>
                    setVideoSize({
                      width: event.currentTarget.videoWidth,
                      height: event.currentTarget.videoHeight,
                    })
                  }
                  onResize={(event) =>
                    setVideoSize({
                      width: event.currentTarget.videoWidth,
                      height: event.currentTarget.videoHeight,
                    })
                  }
                  className={cx(
                    'absolute inset-0 size-full object-cover',
                    camera.mirror && '-scale-x-100',
                    (!on || locked) && 'invisible',
                  )}
                />
                {on && (
                  <LiveOverlay
                    result={shown}
                    box={overlayBox}
                    readout={readout?.text ?? null}
                    status={
                      readout === null
                        ? null
                        : readout.locked
                          ? 'Locked'
                          : `${readout.streak} of ${readout.lockAfter} in a row`
                    }
                    locked={locked}
                    mirror={camera.mirror}
                    still={still}
                  />
                )}
                {!on && (
                  <div className="absolute inset-0 grid place-items-center p-6 text-center">
                    <div className="max-w-sm">
                      <CameraIcon className="mx-auto size-10 text-main" />
                      {camera.state.status === 'starting' ? (
                        <p className="mt-3 font-semibold">
                          Waiting for the camera… If the browser asks, allow it.
                        </p>
                      ) : (
                        <>
                          <p className="mt-3 font-semibold">
                            {stoppedWhileHidden
                              ? 'The camera was turned off because this tab was hidden for 30 seconds.'
                              : 'Read a resistor live: hold it up to the camera.'}
                          </p>
                          <Button
                            ref={startButton}
                            variant="accent"
                            size="lg"
                            icon={<CameraIcon className="size-5" />}
                            onClick={() => startCamera()}
                            className="mt-4"
                          >
                            Start camera
                          </Button>
                        </>
                      )}
                    </div>
                  </div>
                )}
              </div>
            </ViewfinderCorners>
          )}
          <p className="mt-3 flex items-start gap-2 text-sm text-ink-muted">
            <InfoIcon className="mt-px size-4 shrink-0" />
            <span>
              Frames are processed in memory and are not saved. A picture is
              saved only when you press Capture snapshot, to your own downloads.
            </span>
          </p>
        </div>

        <div className="space-y-6 lg:col-span-5">
          <LiveReadout
            data={readout}
            cameraOn={on}
            headingRef={heading}
            onSnapshot={() => void saveSnapshot()}
            onScanAgain={scanAgain}
            snapshotDisabled={still === null}
          />

          <section
            aria-labelledby={ids.settings}
            className="rounded-2xl border border-line bg-surface p-5 shadow-card sm:p-6"
          >
            <div className="flex flex-wrap items-center justify-between gap-3">
              <h2
                id={ids.settings}
                className="text-lg font-extrabold tracking-tight"
              >
                Camera
              </h2>
              {on && (
                <Button
                  variant="secondary"
                  size="sm"
                  icon={<StopIcon className="size-4" />}
                  onClick={stopCamera}
                >
                  Stop camera
                </Button>
              )}
            </div>
            {on && (
              <div className="mt-3">
                <ConnectionBadge status={status} paused={paused} />
              </div>
            )}
            <div className="mt-4 grid gap-4 sm:grid-cols-2">
              {on && camera.devices.length > 1 && (
                <div className="sm:col-span-2">
                  <label
                    htmlFor={ids.camera}
                    className="label-mono text-ink-muted"
                  >
                    Camera
                  </label>
                  <select
                    id={ids.camera}
                    value={deviceId ?? ''}
                    onChange={(event) => {
                      forget();
                      camera.selectDevice(event.target.value);
                    }}
                    className="mt-1.5 block h-10 w-full rounded-lg border border-line-strong bg-surface px-3 text-sm"
                  >
                    {camera.devices.map((device) => (
                      <option key={device.id} value={device.id}>
                        {device.label}
                      </option>
                    ))}
                  </select>
                </div>
              )}
              <div>
                <label htmlFor={ids.fps} className="label-mono text-ink-muted">
                  Frames a second
                </label>
                <select
                  id={ids.fps}
                  value={fps}
                  onChange={(event) => setFps(Number(event.target.value))}
                  className="mt-1.5 block h-10 w-full rounded-lg border border-line-strong bg-surface px-3 text-sm"
                >
                  {FPS_CHOICES.map((choice) => (
                    <option key={choice} value={choice}>
                      {choice}
                      {choice === DEFAULT_FPS ? ' (default)' : ''}
                      {choice === MAX_FPS ? ' (most)' : ''}
                    </option>
                  ))}
                </select>
              </div>
              <div className="space-y-3 sm:pt-6">
                <div className="flex items-start gap-2.5">
                  <input
                    id={ids.mirror}
                    type="checkbox"
                    checked={camera.mirror}
                    onChange={(event) => camera.setMirror(event.target.checked)}
                    className="mt-0.5 size-4 accent-main"
                    aria-describedby={`${ids.mirror}-hint`}
                  />
                  <label htmlFor={ids.mirror} className="text-sm font-semibold">
                    Mirror the view
                  </label>
                </div>
                <div className="flex items-start gap-2.5">
                  <input
                    id={ids.perf}
                    type="checkbox"
                    checked={showPerf}
                    onChange={(event) => setShowPerf(event.target.checked)}
                    className="mt-0.5 size-4 accent-main"
                  />
                  <label htmlFor={ids.perf} className="text-sm font-semibold">
                    Show performance
                  </label>
                </div>
              </div>
            </div>
            <p
              id={`${ids.mirror}-hint`}
              className="mt-3 text-xs text-ink-muted"
            >
              The mirror flips only the picture on screen. Frames are sent as
              the camera sees them.
            </p>
            {showPerf && (
              <div className="mt-5 border-t border-line pt-4">
                <h3 className="flex items-center gap-2 text-sm font-bold">
                  <GaugeIcon className="size-4 text-main" />
                  Performance
                </h3>
                <div className="mt-3">
                  {on && !locked ? (
                    <PerfPanel stats={readStats} fps={fps} />
                  ) : (
                    <p className="text-sm text-ink-muted">
                      Figures appear while the camera streams.
                    </p>
                  )}
                </div>
              </div>
            )}
          </section>
        </div>
      </div>
    </section>
  );
}
