/**
 * Stream answers for tests: the service's real answers to the sample photos
 * (src/scan/fixtures/), with the stream's extra fields around them.
 */
import type {
  PredictResponse,
  SmoothingState,
  StreamResult,
} from '../api/types.ts';
import noResistorAnswer from '../scan/fixtures/answer-no-resistor.json';
import readAnswer from '../scan/fixtures/answer-read.json';
import unsureAnswer from '../scan/fixtures/answer-unsure.json';

export const READ = readAnswer as PredictResponse;
export const UNSURE = unsureAnswer as PredictResponse;
export const NO_RESISTOR = noResistorAnswer as PredictResponse;

/** An answer as the stream sends it, for frame `frameId`. */
export function streamResult(
  answer: PredictResponse,
  frameId: number,
  smoothing: Partial<SmoothingState> = {},
): StreamResult {
  const value = answer.value?.text ?? null;
  const streak = smoothing.streak ?? 1;
  const lockAfter = smoothing.lock_after ?? 8;
  return {
    ...answer,
    type: 'result',
    frame_id: frameId,
    waited_ms: 0,
    smoothing: {
      value,
      support: value === null ? 0 : 1,
      votes: value === null ? 0 : streak,
      window: 12,
      locked: false,
      streak,
      lock_after: lockAfter,
      lock_progress: Math.min(1, streak / lockAfter),
      ...smoothing,
    },
    frames: {
      received: frameId,
      read: frameId,
      dropped: 0,
      over_rate: 0,
      rejected: 0,
    },
  };
}
