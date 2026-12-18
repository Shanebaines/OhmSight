/**
 * When to grab a camera frame and when to send it: latest frame wins.
 *
 * Frames are grabbed at a steady rate. Encoding one takes a moment, so a
 * grabbed frame waits in a slot that holds one frame. A newer frame replaces
 * it, and the replaced one is let go, never sent: frames are never queued.
 * The frame in the slot is sent when the line is clear and the service is
 * not already holding enough frames.
 *
 * The service does the same on its side (docs/decisions/0024): it reads one
 * frame at a time and keeps only the newest waiting one. So sending more than
 * it holds would only waste bandwidth: those frames would be dropped there.
 * Frame ids count from 1 on each connection, as the service counts them, and
 * an answer for frame k means every frame before k is done (read or dropped).
 */

/** Frames a second, unless the user picks another rate. */
export const DEFAULT_FPS = 8;
/** The most the service takes from one stream (stream_max_fps). */
export const MAX_FPS = 15;
export const MIN_FPS = 1;
/** Frames the service holds for a stream: one being read, one waiting. */
export const MAX_IN_FLIGHT = 2;
/** Without an answer for this long, the unanswered frames count as lost. */
export const STALL_MS = 4000;

/** A frame rate the stream can use: a whole number from 1 to 15. */
export function clampFps(fps: number): number {
  if (!Number.isFinite(fps)) return DEFAULT_FPS;
  return Math.min(MAX_FPS, Math.max(MIN_FPS, Math.round(fps)));
}

export interface SchedulerOptions<T> {
  fps?: number;
  maxInFlight?: number;
  stallMs?: number;
  /** Called with each frame let go without being sent, to free it. */
  onDrop?: (frame: T) => void;
}

/** A frame to send now, with the id the service will give it. */
export interface Outgoing<T> {
  id: number;
  frame: T;
}

export class FrameScheduler<T> {
  private intervalMs: number;
  private readonly maxInFlight: number;
  private readonly stallMs: number;
  private readonly onDrop: (frame: T) => void;

  private pending: T | null = null;
  private capturing = false;
  private lastCapture = Number.NEGATIVE_INFINITY;
  private lastSent = 0;
  private lastAnswered = 0;
  private lastProgress = 0;

  /** Frames replaced in the slot before they could be sent. */
  replaced = 0;

  constructor(options: SchedulerOptions<T> = {}) {
    this.intervalMs = 1000 / clampFps(options.fps ?? DEFAULT_FPS);
    this.maxInFlight = options.maxInFlight ?? MAX_IN_FLIGHT;
    this.stallMs = options.stallMs ?? STALL_MS;
    this.onDrop = options.onDrop ?? (() => undefined);
  }

  get fps(): number {
    return 1000 / this.intervalMs;
  }

  set fps(fps: number) {
    this.intervalMs = 1000 / clampFps(fps);
  }

  /** Frames sent that have no answer yet. */
  get inFlight(): number {
    return this.lastSent - this.lastAnswered;
  }

  /** Whether a frame is waiting in the slot. */
  get hasPending(): boolean {
    return this.pending !== null;
  }

  /**
   * Whether to grab a frame now: no grab is under way, and a frame interval
   * has passed since the last one. A timer that fires a little early still
   * counts (2 ms of slack), so the rate does not halve.
   */
  due(now: number): boolean {
    return !this.capturing && now - this.lastCapture >= this.intervalMs - 2;
  }

  /** A grab has started; its frame comes to offer() when it is encoded. */
  captureStarted(now: number): void {
    this.capturing = true;
    this.lastCapture = now;
  }

  /**
   * The grabbed frame is ready (null if the grab failed). It takes the slot,
   * and a frame still waiting there is let go.
   */
  offer(frame: T | null): void {
    this.capturing = false;
    if (frame === null) return;
    if (this.pending !== null) {
      this.replaced += 1;
      this.onDrop(this.pending);
    }
    this.pending = frame;
  }

  /**
   * The frame to send now, or null. A frame goes when one is waiting, the
   * line is clear (the last one has left) and fewer than maxInFlight frames
   * are unanswered. If no answer has come for stallMs, the unanswered frames
   * are taken as lost, so a missing answer cannot stop the stream.
   */
  take(now: number, lineClear: boolean): Outgoing<T> | null {
    if (this.pending === null || !lineClear) return null;
    if (this.inFlight >= this.maxInFlight) {
      if (now - this.lastProgress < this.stallMs) return null;
      this.lastAnswered = this.lastSent;
    }
    const frame = this.pending;
    this.pending = null;
    this.lastSent += 1;
    this.lastProgress = now;
    return { id: this.lastSent, frame };
  }

  /** An answer (a result or an error) came for frame `frameId`. */
  answered(frameId: number, now: number): void {
    if (frameId > this.lastAnswered) {
      this.lastAnswered = Math.min(frameId, this.lastSent);
    }
    this.lastProgress = now;
  }

  /**
   * A new connection: the service counts frames from 1 again. The frame in
   * the slot is let go, and the next grab may start at once.
   */
  restart(): void {
    if (this.pending !== null) this.onDrop(this.pending);
    this.pending = null;
    this.capturing = false;
    this.lastCapture = Number.NEGATIVE_INFINITY;
    this.lastSent = 0;
    this.lastAnswered = 0;
    this.lastProgress = 0;
  }
}
