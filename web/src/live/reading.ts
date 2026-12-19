/**
 * What the live readout shows, from the stream's answers.
 *
 * The readout follows the service's smoothing (ohmsight/smoothing.py): the
 * voted value, not each frame's, so it does not flicker. It is a preview:
 * the result comes from the picture taken once the resistor is steadily
 * found (steady.ts, picture.ts).
 */
import type { Color, StreamResult } from '../api/types.ts';

export interface LiveReading {
  /** The latest answer. */
  latest: StreamResult | null;
  /** The latest answer that read the voted value: the readout's details. */
  backing: StreamResult | null;
}

export type LiveEvent =
  | { type: 'result'; result: StreamResult }
  /** Read afresh: nothing to show. */
  | { type: 'clear' };

export const NO_READING: LiveReading = { latest: null, backing: null };

export function liveReducer(state: LiveReading, event: LiveEvent): LiveReading {
  switch (event.type) {
    case 'result': {
      const { result } = event;
      const voted = result.smoothing.value;
      const backing =
        voted === null
          ? null
          : result.value?.text === voted
            ? result
            : state.backing?.value?.text === voted
              ? state.backing
              : null;
      return { latest: result, backing };
    }
    case 'clear':
      return NO_READING;
  }
}

/** The readout's content, or null while no value is voted. */
export interface LiveReadoutData {
  /** The voted value's text, such as "4.7 kΩ ±5%". */
  text: string;
  /** Confidence of the latest frame that read it, 0 to 1 (0 if none yet). */
  confidence: number;
  unsure: boolean;
  /** The colors read, in reading order, if known. */
  colors: Color[];
}

export function readoutOf(reading: LiveReading): LiveReadoutData | null {
  const voted = reading.latest?.smoothing.value ?? null;
  if (voted === null) return null;
  const { backing } = reading;
  return {
    text: voted,
    confidence: backing?.confidence?.overall ?? 0,
    unsure: backing?.value?.unsure ?? false,
    colors: backing?.value?.colors ?? [],
  };
}
