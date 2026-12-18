/**
 * Steady the detected box between frames. The detector's box shifts by a
 * few pixels from frame to frame even when nothing moves; drawn as is, the
 * corners would jitter. Each new box is blended with the previous one, but a
 * box somewhere else (the resistor moved, or another one is in view) is
 * taken as it is, so the corners do not slide across the picture.
 */
import type { Box } from '../api/types.ts';

/** Weight of the new box in the blend: 0.5 halves the jitter, with a short lag. */
export const BLEND = 0.5;
/** Below this overlap with the previous box, the new box is taken as it is. */
export const SNAP_IOU = 0.3;

/** Overlap of two boxes: intersection over union, 0 to 1. */
export function iou(a: Box, b: Box): number {
  const width = Math.min(a.right, b.right) - Math.max(a.left, b.left);
  const height = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
  if (width <= 0 || height <= 0) return 0;
  const inter = width * height;
  const area = (box: Box) => (box.right - box.left) * (box.bottom - box.top);
  return inter / (area(a) + area(b) - inter);
}

function mix(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

/** Move `from` toward `to` by `t` (0: stay, 1: arrive). */
export function blendBox(from: Box, to: Box, t: number): Box {
  return {
    left: mix(from.left, to.left, t),
    top: mix(from.top, to.top, t),
    right: mix(from.right, to.right, t),
    bottom: mix(from.bottom, to.bottom, t),
  };
}

/** The next steadied box, from the previous one and the one just detected. */
export function followBox(previous: Box | null, detected: Box): Box {
  if (previous === null || iou(previous, detected) < SNAP_IOU) return detected;
  return blendBox(previous, detected, BLEND);
}

/** Frames in a row without a box before the corners are taken away. */
export const MISSES_TO_HIDE = 2;

/**
 * The box to draw, kept through one frame without a detection: a single
 * missed frame should not make the corners blink.
 */
export interface BoxTrack {
  box: Box | null;
  misses: number;
}

export const NO_TRACK: BoxTrack = { box: null, misses: 0 };

export function trackBox(track: BoxTrack, detected: Box | null): BoxTrack {
  if (detected !== null) {
    return { box: followBox(track.box, detected), misses: 0 };
  }
  const misses = track.misses + 1;
  return misses >= MISSES_TO_HIDE ? NO_TRACK : { box: track.box, misses };
}
