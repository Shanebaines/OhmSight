import { describe, expect, it, vi } from 'vitest';

import {
  clampFps,
  DEFAULT_FPS,
  FrameScheduler,
  MAX_FPS,
  MAX_IN_FLIGHT,
  STALL_MS,
} from './scheduler.ts';

/** Grab a frame at `now`: start, then offer it encoded. */
function grab(scheduler: FrameScheduler<string>, frame: string, now: number) {
  scheduler.captureStarted(now);
  scheduler.offer(frame);
}

describe('clampFps', () => {
  it('keeps the rate a whole number from 1 to 15, defaulting to 8', () => {
    expect(clampFps(8)).toBe(8);
    expect(clampFps(30)).toBe(MAX_FPS);
    expect(clampFps(0)).toBe(1);
    expect(clampFps(7.6)).toBe(8);
    expect(clampFps(Number.NaN)).toBe(DEFAULT_FPS);
  });
});

describe('when a frame is due', () => {
  it('grabs at the configured rate: one frame each 125 ms at 8 a second', () => {
    const scheduler = new FrameScheduler<string>({ fps: 8 });
    expect(scheduler.due(0)).toBe(true);
    grab(scheduler, 'a', 0);
    expect(scheduler.due(60)).toBe(false);
    expect(scheduler.due(124)).toBe(true); // a timer firing a little early still counts
    scheduler.fps = 4;
    expect(scheduler.due(200)).toBe(false);
    expect(scheduler.due(250)).toBe(true);
  });

  it('never grabs two frames at once', () => {
    const scheduler = new FrameScheduler<string>({ fps: 15 });
    scheduler.captureStarted(0);
    expect(scheduler.due(1000)).toBe(false);
    scheduler.offer(null); // the grab failed
    expect(scheduler.due(1000)).toBe(true);
  });
});

describe('latest frame wins', () => {
  it('sends the newest frame and lets the replaced one go, unsent', () => {
    const onDrop = vi.fn();
    const scheduler = new FrameScheduler<string>({ onDrop });
    grab(scheduler, 'old', 0);
    grab(scheduler, 'new', 125);

    expect(onDrop).toHaveBeenCalledWith('old');
    expect(scheduler.replaced).toBe(1);
    expect(scheduler.take(130, true)).toEqual({ id: 1, frame: 'new' });
    expect(scheduler.take(131, true)).toBeNull(); // nothing queued behind it
  });

  it('holds at most one frame while the line is busy', () => {
    const onDrop = vi.fn();
    const scheduler = new FrameScheduler<string>({ onDrop });
    for (let i = 0; i < 5; i++) {
      grab(scheduler, `frame ${i}`, i * 125);
      expect(scheduler.take(i * 125, false)).toBeNull();
    }
    expect(onDrop).toHaveBeenCalledTimes(4);
    expect(scheduler.take(700, true)).toEqual({ id: 1, frame: 'frame 4' });
  });

  it(`keeps at most ${MAX_IN_FLIGHT} frames at the service, then waits for an answer`, () => {
    const scheduler = new FrameScheduler<string>();
    grab(scheduler, 'a', 0);
    expect(scheduler.take(0, true)?.id).toBe(1);
    grab(scheduler, 'b', 125);
    expect(scheduler.take(125, true)?.id).toBe(2);
    expect(scheduler.inFlight).toBe(2);

    grab(scheduler, 'c', 250);
    expect(scheduler.take(250, true)).toBeNull();
    expect(scheduler.hasPending).toBe(true);

    scheduler.answered(1, 300);
    expect(scheduler.take(300, true)).toEqual({ id: 3, frame: 'c' });
  });

  it('takes an answer for frame k as the end of every frame before it', () => {
    const scheduler = new FrameScheduler<string>({ maxInFlight: 3 });
    for (const [i, frame] of ['a', 'b', 'c'].entries()) {
      grab(scheduler, frame, i * 125);
      scheduler.take(i * 125, true);
    }
    expect(scheduler.inFlight).toBe(3);
    // The service dropped frame 2 and answered frame 3.
    scheduler.answered(3, 400);
    expect(scheduler.inFlight).toBe(0);
    // An answer that comes late changes nothing.
    scheduler.answered(1, 410);
    expect(scheduler.inFlight).toBe(0);
  });

  it(`counts unanswered frames as lost after ${STALL_MS} ms, so the stream goes on`, () => {
    const scheduler = new FrameScheduler<string>();
    for (const at of [0, 125]) {
      grab(scheduler, `at ${at}`, at);
      scheduler.take(at, true);
    }
    grab(scheduler, 'waiting', 250);
    expect(scheduler.take(125 + STALL_MS - 1, true)).toBeNull();
    expect(scheduler.take(125 + STALL_MS, true)).toEqual({
      id: 3,
      frame: 'waiting',
    });
  });

  it('starts counting from 1 again on a new connection, and lets the waiting frame go', () => {
    const onDrop = vi.fn();
    const scheduler = new FrameScheduler<string>({ onDrop });
    grab(scheduler, 'a', 0);
    scheduler.take(0, true);
    grab(scheduler, 'b', 125);

    scheduler.restart();

    expect(onDrop).toHaveBeenCalledWith('b');
    expect(scheduler.inFlight).toBe(0);
    expect(scheduler.due(126)).toBe(true);
    grab(scheduler, 'c', 126);
    expect(scheduler.take(126, true)).toEqual({ id: 1, frame: 'c' });
  });
});
