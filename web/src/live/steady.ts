/**
 * When the live camera takes its picture: once the detector has found the
 * resistor in the same place in STEADY_FRAMES answers in a row. Then the
 * frame is sent at full size, lossless, and read like an upload
 * (docs/decisions/0028-live-picture.md).
 *
 * Only the detector's box counts, not the value read from each frame, so a
 * live reading that flickers does not hold the picture back.
 */
import type { Box } from '../api/types.ts';
import { iou } from './boxFilter.ts';

/** Answers in a row with the resistor in the same place: about a second at 8 a second. */
export const STEADY_FRAMES = 8;
/** Overlap with the previous answer's box that still counts as the same place. */
export const SAME_PLACE_IOU = 0.5;

export interface Steady {
  /** The box in the last answer, or null when it found no resistor. */
  box: Box | null;
  /** Answers in a row, up to the last, with the resistor in the same place. */
  count: number;
}

export const NOT_FOUND: Steady = { box: null, count: 0 };

/** The run after one more answer, given the box it found (or null). */
export function steadyAfter(previous: Steady, detected: Box | null): Steady {
  if (detected === null) return NOT_FOUND;
  const samePlace =
    previous.box !== null && iou(previous.box, detected) >= SAME_PLACE_IOU;
  return { box: detected, count: samePlace ? previous.count + 1 : 1 };
}

/** Whether the run is long enough to take the picture. */
export function isSteady(steady: Steady): boolean {
  return steady.count >= STEADY_FRAMES;
}
