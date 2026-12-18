import { describe, expect, it, vi } from 'vitest';

import {
  dropReason,
  LiveConnection,
  retryDelay,
  type ConnectionStatus,
  type SocketLike,
} from './connection.ts';
import { READ, streamResult } from './streamFixtures.ts';

class FakeSocket implements SocketLike {
  readyState = 0;
  bufferedAmount = 0;
  onopen: ((event: Event) => void) | null = null;
  onclose: ((event: CloseEvent) => void) | null = null;
  onmessage: ((event: MessageEvent) => void) | null = null;
  onerror: ((event: Event) => void) | null = null;
  sent: (Blob | string)[] = [];
  closed: number | null = null;

  send(data: Blob | string) {
    this.sent.push(data);
  }
  close(code?: number) {
    this.closed = code ?? 1000;
    this.readyState = 3;
  }
  open() {
    this.readyState = 1;
    this.onopen?.(new Event('open'));
  }
  receive(data: unknown) {
    this.onmessage?.(
      new MessageEvent('message', { data: JSON.stringify(data) }),
    );
  }
  drop(code: number) {
    this.readyState = 3;
    this.onclose?.({ code } as CloseEvent);
  }
}

function setup(online = () => true) {
  const sockets: FakeSocket[] = [];
  const timers: { run: () => void; ms: number }[] = [];
  const statuses: ConnectionStatus[] = [];
  const onMessage = vi.fn();
  const onOpen = vi.fn();
  const connection = new LiveConnection({
    url: 'ws://test/api/stream',
    onStatus: (status) => statuses.push(status),
    onMessage,
    onOpen,
    createSocket: () => {
      const socket = new FakeSocket();
      sockets.push(socket);
      return socket;
    },
    setTimer: (run, ms) => timers.push({ run, ms }),
    clearTimer: () => undefined,
    isOnline: online,
    random: () => 0.5, // no spread
  });
  return { connection, sockets, timers, statuses, onMessage, onOpen };
}

describe('retryDelay', () => {
  it('doubles from 0.5 s to at most 10 s, spread by up to ±20%', () => {
    const middle = () => 0.5;
    expect(
      [1, 2, 3, 4, 5, 6, 9].map((n) => retryDelay(n, 'closed', middle)),
    ).toEqual([500, 1000, 2000, 4000, 8000, 10000, 10000]);
    expect(retryDelay(1, 'closed', () => 0)).toBe(400);
    expect(retryDelay(1, 'closed', () => 1)).toBe(600);
  });

  it('waits at least 4 s for a busy service', () => {
    expect(retryDelay(1, 'busy', () => 0.5)).toBe(4000);
  });
});

describe('dropReason', () => {
  it('reads the service’s close codes', () => {
    expect(dropReason(1013)).toBe('busy');
    expect(dropReason(1011)).toBe('failed');
    expect(dropReason(1006)).toBe('unreachable');
    expect(dropReason(1000)).toBe('closed');
  });
});

describe('LiveConnection', () => {
  it('opens, hands over answers, and says when the line is clear', () => {
    const { connection, sockets, statuses, onMessage, onOpen } = setup();
    connection.start();
    expect(statuses.at(-1)).toEqual({ kind: 'connecting', attempt: 1 });
    expect(connection.lineClear).toBe(false);

    sockets[0]!.open();
    expect(statuses.at(-1)).toEqual({ kind: 'open' });
    expect(onOpen).toHaveBeenCalledOnce();
    expect(connection.lineClear).toBe(true);
    sockets[0]!.bufferedAmount = 1200;
    expect(connection.lineClear).toBe(false);

    const result = streamResult(READ, 1);
    sockets[0]!.receive(result);
    sockets[0]!.receive({ not: 'a stream message' });
    expect(onMessage).toHaveBeenCalledExactlyOnceWith(result);
  });

  it('opens again after a drop, waiting longer each time it fails', () => {
    const { connection, sockets, timers, statuses } = setup();
    connection.start();
    sockets[0]!.open();
    sockets[0]!.drop(1006);

    expect(statuses.at(-1)).toEqual({
      kind: 'waiting',
      attempt: 2,
      delayMs: 500,
      reason: 'unreachable',
    });
    timers.shift()!.run();
    expect(sockets).toHaveLength(2);
    sockets[1]!.drop(1006);
    expect(timers[0]!.ms).toBe(1000);
    timers.shift()!.run();
    sockets[2]!.drop(1006);
    expect(timers[0]!.ms).toBe(2000);
  });

  it('starts the waits over once the service answers again', () => {
    const { connection, sockets, timers } = setup();
    connection.start();
    sockets[0]!.drop(1006);
    timers.shift()!.run();
    sockets[1]!.drop(1006);
    timers.shift()!.run();
    sockets[2]!.open();
    sockets[2]!.receive(streamResult(READ, 1));
    sockets[2]!.drop(1011);
    expect(timers[0]!.ms).toBe(500);
  });

  it('waits at least 4 s when the service has too many streams', () => {
    const { connection, sockets, statuses } = setup();
    connection.start();
    sockets[0]!.open();
    sockets[0]!.drop(1013);
    expect(statuses.at(-1)).toMatchObject({
      kind: 'waiting',
      reason: 'busy',
      delayMs: 4000,
    });
  });

  it('closes for good on stop: no retry follows', () => {
    const { connection, sockets, timers, statuses } = setup();
    connection.start();
    sockets[0]!.open();
    connection.stop();

    expect(sockets[0]!.closed).toBe(1000);
    expect(statuses.at(-1)).toEqual({ kind: 'idle' });
    expect(timers).toHaveLength(0);
    expect(connection.send('reset')).toBe(false);
  });

  it('waits while offline and connects when the browser is back online', () => {
    let online = false;
    const { connection, sockets, statuses } = setup(() => online);
    connection.start();
    expect(statuses.at(-1)).toEqual({ kind: 'offline' });
    expect(sockets).toHaveLength(0);

    online = true;
    connection.online();
    expect(sockets).toHaveLength(1);
  });
});
