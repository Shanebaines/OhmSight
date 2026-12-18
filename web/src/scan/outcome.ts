/**
 * What a scan came to, and what to tell the reader: the service's answer
 * sorted into a few outcomes, and each failure's title and retake tips.
 */
import type { ErrorCode, PredictResponse, Value } from '../api/types.ts';
import { ApiError } from '../api/client.ts';

/** What the service's answer to a photo says. */
export type Outcome =
  /** A value: trusted, or the best guess of an unsure reading. */
  | { kind: 'read'; value: Value; unsure: boolean }
  | { kind: 'no-resistor'; message: string }
  /** A resistor, but no value: too few bands, no valid reading, ... */
  | { kind: 'unreadable'; code: ErrorCode; message: string };

export function outcomeOf(answer: PredictResponse): Outcome {
  const code = answer.error?.code;
  if (answer.value !== null && (answer.ok || code === 'low_confidence')) {
    return {
      kind: 'read',
      value: answer.value,
      unsure: !answer.ok || answer.value.unsure,
    };
  }
  const message = answer.error?.message ?? 'the service gave no value';
  if (code === 'no_resistor') return { kind: 'no-resistor', message };
  return { kind: 'unreadable', code: code ?? 'no_valid_reading', message };
}

/** Why a request gave no answer to show. */
export type Problem =
  /** The browser has no network. */
  | { kind: 'offline' }
  /** The browser is online, but the service does not answer. */
  | { kind: 'unreachable' }
  /** The service answered with a refusal, or with something unexpected. */
  | {
      kind: 'refused';
      status: number;
      code: string;
      message: string;
      requestId: string | null;
    };

export function problemOf(error: unknown, online: boolean): Problem {
  if (error instanceof ApiError) {
    if (error.code === 'network_error') {
      return { kind: online ? 'unreachable' : 'offline' };
    }
    return {
      kind: 'refused',
      status: error.status,
      code: error.code,
      message: error.message,
      requestId: error.requestId,
    };
  }
  return {
    kind: 'refused',
    status: 0,
    code: 'unexpected_response',
    message: String(error),
    requestId: null,
  };
}

/** The title of a refusal, by its code. */
export function refusalTitle(code: string): string {
  switch (code) {
    case 'too_large':
      return 'This photo is too large';
    case 'invalid_image':
      return 'This file cannot be read as a photo';
    case 'internal_error':
      return 'The service failed while reading this photo';
    case 'unexpected_response':
      return 'The service gave an unexpected answer';
    default:
      return 'The service refused this photo';
  }
}

/** The title of a reading with a resistor but no value, by its code. */
export function unreadableTitle(code: ErrorCode): string {
  switch (code) {
    case 'too_small':
      return 'The resistor is too small to read';
    case 'too_few_bands':
      return 'Too few bands were found';
    case 'too_many_bands':
      return 'More bands were found than a resistor has';
    case 'no_color':
      return 'The band colors could not be told';
    default:
      return 'The bands do not make a valid value';
  }
}

/** A message from the service as a sentence: a capital first, a full stop last. */
export function sentence(text: string): string {
  const trimmed = text.trim();
  if (trimmed === '') return trimmed;
  const capital = trimmed[0]!.toUpperCase() + trimmed.slice(1);
  return /[.!?]$/.test(capital) ? capital : `${capital}.`;
}

/** Tips for a photo the detector found no resistor in. */
export const NO_RESISTOR_TIPS = [
  'Fill more of the frame: get closer, or crop the photo.',
  'Put the resistor on a plain background that contrasts with its body.',
  'Use even light, and keep the photo sharp.',
  'One resistor per photo reads best.',
];

/** Tips for a resistor whose bands could not be read. */
export const RETAKE_TIPS = [
  'Turn the resistor so every band faces the camera.',
  'Get closer, and keep the photo sharp.',
  'Use even, white light: colored light shifts the band colors.',
];

/** Tips for an unsure reading. */
export const UNSURE_TIPS = [
  'Use even light, without glare or shadow.',
  'Hold the resistor flat, side on to the camera.',
  'Fill more of the frame with the resistor.',
];
