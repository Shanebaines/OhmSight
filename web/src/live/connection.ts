/**
 * The live stream's connection (WS /api/stream): open it, say how it is
 * doing, and open it again with a growing wait when it drops.
 *
 * Close codes the service uses (ohmsight/api/stream.py): 1000 idle, 1009
 * frame too large, 1011 the service failed, 1013 too many streams. A page
 * whose origin the service does not allow is refused before the handshake
 * ends, so the browser sees 1006, as when the service is down: the two
 * cannot be told apart here.
 */
import type { StreamMessage } from '../api/types.ts';

/** Why the connection is waiting to try again. */
export type DropReason = 'unreachable' | 'busy' | 'failed' | 'closed';

export type ConnectionStatus =
  | { kind: 'idle' }
  | { kind: 'connecting'; attempt: number }
  | { kind: 'open' }
  | { kind: 'waiting'; attempt: number; delayMs: number; reason: DropReason }
  | { kind: 'offline' };

/** The first wait before trying again, and the longest. */
export const FIRST_RETRY_MS = 500;
export const MAX_RETRY_MS = 10_000;

/**
 * How long to wait before try number `attempt` (1 for the first retry):
 * 0.5 s, 1 s, 2 s, 4 s, 8 s, then 10 s, each spread by up to ±20% so that
 * several pages do not all come back at the same moment. A busy service
 * (too many streams) gets at least 4 s.
 */
export function retryDelay(
  attempt: number,
  reason: DropReason,
  random: () => number = Math.random,
): number {
  const base = Math.min(
    MAX_RETRY_MS,
    FIRST_RETRY_MS * 2 ** Math.max(0, attempt - 1),
  );
  const spread = base * (0.8 + 0.4 * random());
  const floor = reason === 'busy' ? 4000 : 0;
  return Math.round(Math.min(MAX_RETRY_MS, Math.max(floor, spread)));
}

/** Why a close happened, from its code. */
export function dropReason(code: number): DropReason {
  switch (code) {
    case 1013:
      return 'busy';
    case 1011:
      return 'failed';
    case 1006:
      return 'unreachable';
    default:
      return 'closed';
  }
}

/** The part of WebSocket the connection uses, so tests can pass a fake. */
export interface SocketLike {
  readonly readyState: number;
  readonly bufferedAmount: number;
  onopen: ((event: Event) => void) | null;
  onclose: ((event: CloseEvent) => void) | null;
  onmessage: ((event: MessageEvent) => void) | null;
  onerror: ((event: Event) => void) | null;
  send(data: Blob | string): void;
  close(code?: number, reason?: string): void;
}

export interface ConnectionOptions {
  url: string;
  onStatus: (status: ConnectionStatus) => void;
  onMessage: (message: StreamMessage) => void;
  /** A new connection is open: the service counts frames from 1 again. */
  onOpen: () => void;
  createSocket?: (url: string) => SocketLike;
  setTimer?: (run: () => void, ms: number) => unknown;
  clearTimer?: (timer: unknown) => void;
  isOnline?: () => boolean;
  random?: () => number;
}

const OPEN = 1;

function isStreamMessage(value: unknown): value is StreamMessage {
  if (typeof value !== 'object' || value === null) return false;
  const type = (value as { type?: unknown }).type;
  return type === 'result' || type === 'ack' || type === 'error';
}

export class LiveConnection {
  private readonly options: Required<ConnectionOptions>;
  private socket: SocketLike | null = null;
  private timer: unknown = null;
  private running = false;
  /** Failed tries since the last message: a message shows the service works. */
  private failures = 0;

  constructor(options: ConnectionOptions) {
    this.options = {
      createSocket: (url) => new WebSocket(url),
      setTimer: (run, ms) => window.setTimeout(run, ms),
      clearTimer: (timer) => window.clearTimeout(timer as number),
      isOnline: () => navigator.onLine,
      random: Math.random,
      ...options,
    };
  }

  /** Whether a frame can be sent now without queueing behind another. */
  get lineClear(): boolean {
    return (
      this.socket !== null &&
      this.socket.readyState === OPEN &&
      this.socket.bufferedAmount === 0
    );
  }

  /** Open the connection, and keep it open until stop(). */
  start(): void {
    if (this.running) return;
    this.running = true;
    this.failures = 0;
    this.connect();
  }

  /** Close the connection for good; no retry follows. */
  stop(): void {
    this.running = false;
    this.cancelTimer();
    this.drop(1000, 'the page stopped the stream');
    this.options.onStatus({ kind: 'idle' });
  }

  /** The browser is back online: try again now rather than at the next retry. */
  online(): void {
    if (!this.running || this.socket !== null) return;
    this.cancelTimer();
    this.connect();
  }

  /** Send a frame or a command; false if the connection is not open. */
  send(data: Blob | string): boolean {
    if (this.socket === null || this.socket.readyState !== OPEN) return false;
    this.socket.send(data);
    return true;
  }

  private connect(): void {
    if (!this.options.isOnline()) {
      this.options.onStatus({ kind: 'offline' });
      return;
    }
    this.options.onStatus({ kind: 'connecting', attempt: this.failures + 1 });
    let socket: SocketLike;
    try {
      socket = this.options.createSocket(this.options.url);
    } catch {
      this.retry('unreachable');
      return;
    }
    this.socket = socket;
    socket.onopen = () => {
      if (this.socket !== socket) return;
      this.options.onStatus({ kind: 'open' });
      this.options.onOpen();
    };
    socket.onmessage = (event) => {
      if (this.socket !== socket || typeof event.data !== 'string') return;
      let message: unknown;
      try {
        message = JSON.parse(event.data);
      } catch {
        return;
      }
      if (!isStreamMessage(message)) return;
      this.failures = 0;
      this.options.onMessage(message);
    };
    socket.onerror = () => undefined; // onclose follows, with the code.
    socket.onclose = (event) => {
      if (this.socket !== socket) return;
      this.socket = null;
      if (this.running) this.retry(dropReason(event.code));
    };
  }

  private retry(reason: DropReason): void {
    if (!this.options.isOnline()) {
      this.options.onStatus({ kind: 'offline' });
      return;
    }
    this.failures += 1;
    const delayMs = retryDelay(this.failures, reason, this.options.random);
    this.options.onStatus({
      kind: 'waiting',
      attempt: this.failures + 1,
      delayMs,
      reason,
    });
    this.timer = this.options.setTimer(() => {
      this.timer = null;
      if (this.running) this.connect();
    }, delayMs);
  }

  private drop(code: number, reason: string): void {
    const socket = this.socket;
    this.socket = null;
    if (socket === null) return;
    socket.onopen = null;
    socket.onmessage = null;
    socket.onclose = null;
    socket.onerror = null;
    try {
      socket.close(code, reason);
    } catch {
      // Closing a socket that never opened can throw; it is gone either way.
    }
  }

  private cancelTimer(): void {
    if (this.timer !== null) this.options.clearTimer(this.timer);
    this.timer = null;
  }
}
