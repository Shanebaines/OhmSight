/**
 * A live session: grab frames from the camera's video, send them over
 * WS /api/stream, and hand the answers back.
 *
 * - Each frame is drawn from the video element onto a canvas as the camera
 *   gives it, never mirrored (mirroring is only the view on screen), made at
 *   most 640 pixels on its longest side and encoded as JPEG at quality 0.8.
 * - FrameScheduler decides when to grab and when to send: latest frame wins,
 *   nothing is queued.
 * - The full-size picture of each frame sent is kept until its answer is
 *   superseded, so a locked reading can be shown and saved on the very frame
 *   it was read from.
 * - Frames are kept in memory only, and let go as soon as they are not needed.
 */
import { streamUrl } from '../api/client.ts';
import type { StreamMessage, StreamResult } from '../api/types.ts';
import { LiveConnection, type ConnectionStatus } from './connection.ts';
import { FrameScheduler } from './scheduler.ts';
import { meanLuma } from './tips.ts';

/** The longest side of a frame sent, in pixels: enough for the bands, quick to read. */
export const MAX_SIDE = 640;
export const JPEG_QUALITY = 0.8;
/** How often the session checks whether a frame is due (ms). */
const TICK_MS = 1000 / 30;
/** Answers whose round trip is averaged. */
const ROUND_TRIPS = 10;
/** Seconds of answers the service's frame rate is measured over. */
const RATE_WINDOW_MS = 3000;
/** The least span of answers that gives a rate worth showing. */
const RATE_MIN_SPAN_MS = 500;

/** The size of a frame sent: scaled down to MAX_SIDE, never up, aspect kept. */
export function frameSize(
  width: number,
  height: number,
  maxSide: number = MAX_SIDE,
): { width: number; height: number } {
  const scale = Math.min(1, maxSide / Math.max(width, height));
  return {
    width: Math.max(1, Math.round(width * scale)),
    height: Math.max(1, Math.round(height * scale)),
  };
}

export interface PerfStats {
  /** Median time from sending a frame to its answer, over the last 10 (ms). */
  roundTripMs: number | null;
  /** Frames the service read a second, over the last 3 seconds. */
  serviceFps: number | null;
}

export interface SessionEvents {
  onStatus: (status: ConnectionStatus) => void;
  onResult: (result: StreamResult) => void;
  /** The brightness of each frame grabbed, 0 to 255. */
  onLuma?: (luma: number) => void;
}

interface Grabbed {
  blob: Blob;
  /** The frame at the camera's full size, for a locked view and the snapshot. */
  still: ImageBitmap | null;
}

function closeStill(still: ImageBitmap | null | undefined): void {
  still?.close();
}

function median(values: readonly number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1
    ? sorted[mid]!
    : (sorted[mid - 1]! + sorted[mid]!) / 2;
}

export class LiveSession {
  private readonly video: HTMLVideoElement;
  private readonly events: SessionEvents;
  private readonly scheduler: FrameScheduler<Grabbed>;
  private readonly connection: LiveConnection;
  private readonly canvas = document.createElement('canvas');
  private readonly tiny = document.createElement('canvas');
  private timer: number | null = null;
  private running = false;
  private readonly onOnline = () => this.connection.online();

  /** Full-size pictures of the frames sent and not yet answered, by id. */
  private readonly stills = new Map<number, ImageBitmap>();
  /** The picture of the frame last answered. */
  private answered: { id: number; still: ImageBitmap } | null = null;
  private readonly sentAt = new Map<number, number>();
  private roundTrips: number[] = [];
  private reads: { at: number; read: number }[] = [];

  constructor(
    video: HTMLVideoElement,
    events: SessionEvents,
    options: { fps: number; url?: string },
  ) {
    this.video = video;
    this.events = events;
    this.tiny.width = 32;
    this.tiny.height = 18;
    this.scheduler = new FrameScheduler<Grabbed>({
      fps: options.fps,
      onDrop: (frame) => closeStill(frame.still),
    });
    this.connection = new LiveConnection({
      url: options.url ?? streamUrl(),
      onStatus: events.onStatus,
      onMessage: (message) => this.receive(message),
      onOpen: () => this.restart(),
    });
  }

  set fps(fps: number) {
    this.scheduler.fps = fps;
  }

  /** Start (or go on) streaming. */
  start(): void {
    if (this.running) return;
    this.running = true;
    window.addEventListener('online', this.onOnline);
    this.connection.start();
    this.timer = window.setInterval(() => this.tick(), TICK_MS);
  }

  /**
   * Stop streaming but keep the session: the connection is closed and no
   * frame is grabbed until start(). The picture of the frame last answered
   * stays, for takeStill().
   */
  pause(): void {
    if (!this.running) return;
    this.running = false;
    window.removeEventListener('online', this.onOnline);
    if (this.timer !== null) window.clearInterval(this.timer);
    this.timer = null;
    this.connection.stop();
    this.forgetSent();
    this.scheduler.restart();
  }

  /** Stop for good and let every frame go. */
  dispose(): void {
    this.pause();
    closeStill(this.answered?.still);
    this.answered = null;
  }

  /** Take the full-size picture of an answered frame; the caller closes it. */
  takeStill(frameId: number): ImageBitmap | null {
    if (this.answered?.id !== frameId) return null;
    const { still } = this.answered;
    this.answered = null;
    return still;
  }

  stats(): PerfStats {
    const roundTripMs =
      this.roundTrips.length === 0 ? null : median(this.roundTrips);
    let serviceFps: number | null = null;
    const first = this.reads[0];
    const last = this.reads.at(-1);
    if (
      first !== undefined &&
      last !== undefined &&
      last.at - first.at >= RATE_MIN_SPAN_MS
    ) {
      serviceFps = ((last.read - first.read) * 1000) / (last.at - first.at);
    }
    return { roundTripMs, serviceFps };
  }

  // ---- Frames out ------------------------------------------------------------

  private tick(): void {
    const now = performance.now();
    if (
      this.video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA &&
      this.scheduler.due(now)
    ) {
      this.scheduler.captureStarted(now);
      void this.grab().then(
        (frame) => {
          if (!this.running) {
            closeStill(frame?.still);
            this.scheduler.offer(null);
            return;
          }
          this.scheduler.offer(frame);
          this.send();
        },
        () => this.scheduler.offer(null),
      );
    }
    this.send();
  }

  private async grab(): Promise<Grabbed | null> {
    const { videoWidth, videoHeight } = this.video;
    if (videoWidth === 0 || videoHeight === 0) return null;
    const still =
      typeof createImageBitmap === 'function'
        ? await createImageBitmap(this.video)
        : null;
    const size = frameSize(videoWidth, videoHeight);
    this.canvas.width = size.width;
    this.canvas.height = size.height;
    const context = this.canvas.getContext('2d');
    if (context === null) {
      closeStill(still);
      return null;
    }
    // As the camera gives it: the mirror is only the view on screen.
    context.drawImage(still ?? this.video, 0, 0, size.width, size.height);

    const tiny = this.tiny.getContext('2d', { willReadFrequently: true });
    if (tiny !== null) {
      tiny.drawImage(this.canvas, 0, 0, this.tiny.width, this.tiny.height);
      const pixels = tiny.getImageData(0, 0, this.tiny.width, this.tiny.height);
      this.events.onLuma?.(meanLuma(pixels.data));
    }

    const blob = await new Promise<Blob | null>((resolve) =>
      this.canvas.toBlob(resolve, 'image/jpeg', JPEG_QUALITY),
    );
    if (blob === null) {
      closeStill(still);
      return null;
    }
    return { blob, still };
  }

  private send(): void {
    const now = performance.now();
    const out = this.scheduler.take(now, this.connection.lineClear);
    if (out === null) return;
    if (!this.connection.send(out.frame.blob)) {
      closeStill(out.frame.still);
      return;
    }
    this.sentAt.set(out.id, now);
    if (out.frame.still !== null) this.stills.set(out.id, out.frame.still);
  }

  // ---- Answers in ------------------------------------------------------------

  private receive(message: StreamMessage): void {
    if (message.type === 'ack') return;
    const frameId = message.frame_id;
    if (frameId === null) return;
    const now = performance.now();
    this.scheduler.answered(frameId, now);

    // Frames before this one were read or dropped: their pictures can go.
    for (const [id, still] of this.stills) {
      if (id < frameId) {
        still.close();
        this.stills.delete(id);
      }
    }
    for (const id of this.sentAt.keys())
      if (id < frameId) this.sentAt.delete(id);

    if (message.type === 'result') {
      const sent = this.sentAt.get(frameId);
      if (sent !== undefined) {
        this.roundTrips = [...this.roundTrips, now - sent].slice(-ROUND_TRIPS);
        this.sentAt.delete(frameId);
      }
      this.reads = [
        ...this.reads.filter((sample) => now - sample.at <= RATE_WINDOW_MS),
        { at: now, read: message.frames.read },
      ];
      const still = this.stills.get(frameId);
      this.stills.delete(frameId);
      closeStill(this.answered?.still);
      this.answered = still === undefined ? null : { id: frameId, still };
      this.events.onResult(message);
    } else {
      closeStill(this.stills.get(frameId));
      this.stills.delete(frameId);
      this.sentAt.delete(frameId);
    }
    this.send();
  }

  /** A new connection counts frames from 1: forget the old ones. */
  private restart(): void {
    this.forgetSent();
    this.scheduler.restart();
    this.reads = [];
  }

  private forgetSent(): void {
    for (const still of this.stills.values()) still.close();
    this.stills.clear();
    this.sentAt.clear();
  }
}
