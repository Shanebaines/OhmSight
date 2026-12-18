/**
 * What the live readout shows, from the stream's answers.
 *
 * The readout follows the service's smoothing (ohmsight/smoothing.py): the
 * voted value, not each frame's, so it does not flicker. Once the service
 * says the stream is locked, the reading freezes on the answer that locked
 * it, and later answers are ignored until "Scan again".
 */
import type { Color, StreamResult } from '../api/types.ts';

export interface LiveReading {
  /** The latest answer while the reading is not locked. */
  latest: StreamResult | null;
  /** The latest answer that read the voted value: the readout's details. */
  backing: StreamResult | null;
  /** The answer the stream locked on. While set, the reading stays still. */
  locked: StreamResult | null;
}

export type LiveEvent =
  | { type: 'result'; result: StreamResult }
  /** Unlock and read afresh. */
  | { type: 'scan-again' }
  /** The camera stopped: nothing to show. */
  | { type: 'clear' };

export const NO_READING: LiveReading = {
  latest: null,
  backing: null,
  locked: null,
};

export function liveReducer(state: LiveReading, event: LiveEvent): LiveReading {
  switch (event.type) {
    case 'result': {
      if (state.locked !== null) return state;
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
      return {
        latest: result,
        backing,
        locked: result.smoothing.locked && voted !== null ? result : null,
      };
    }
    case 'scan-again':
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
  locked: boolean;
  /** Readings in a row of this value, and how many lock the stream. */
  streak: number;
  lockAfter: number;
}

export function readoutOf(reading: LiveReading): LiveReadoutData | null {
  const shown = reading.locked ?? reading.latest;
  if (shown === null) return null;
  const { smoothing } = shown;
  if (smoothing.value === null) return null;
  const backing = reading.locked ?? reading.backing;
  return {
    text: smoothing.value,
    confidence: backing?.confidence?.overall ?? 0,
    unsure: backing?.value?.unsure ?? false,
    colors: backing?.value?.colors ?? [],
    locked: reading.locked !== null,
    streak: Math.min(smoothing.streak, smoothing.lock_after),
    lockAfter: smoothing.lock_after,
  };
}
