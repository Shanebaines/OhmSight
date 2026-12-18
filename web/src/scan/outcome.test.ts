import { describe, expect, it } from 'vitest';

import { ApiError } from '../api/client.ts';
import type { PredictResponse, Value } from '../api/types.ts';
import noResistorAnswer from './fixtures/answer-no-resistor.json';
import readAnswer from './fixtures/answer-read.json';
import unsureAnswer from './fixtures/answer-unsure.json';
import {
  colorList,
  digitIndexes,
  equationLine,
  photoAlt,
  shareText,
  splitValue,
} from './format.ts';
import {
  outcomeOf,
  problemOf,
  refusalTitle,
  sentence,
  unreadableTitle,
} from './outcome.ts';
import { SAMPLES } from './samples.ts';

const read = readAnswer as PredictResponse;
const unsure = unsureAnswer as PredictResponse;
const none = noResistorAnswer as PredictResponse;
const value = read.value!;

describe('outcomeOf', () => {
  it('sorts the recorded answers', () => {
    expect(outcomeOf(read)).toEqual({ kind: 'read', value, unsure: false });
    expect(outcomeOf(unsure)).toEqual({
      kind: 'read',
      value: unsure.value,
      unsure: true,
    });
    expect(outcomeOf(none)).toEqual({
      kind: 'no-resistor',
      message: 'no resistor found: no box scored 0.25 or more',
    });
  });

  it('flags a trusted value the decoder is unsure of', () => {
    const answer = { ...read, value: { ...value, unsure: true } };
    expect(outcomeOf(answer)).toMatchObject({ kind: 'read', unsure: true });
  });

  it('calls a resistor without a value unreadable', () => {
    const answer: PredictResponse = {
      ...unsure,
      value: null,
      error: { code: 'too_few_bands', message: 'too few bands: 2 found' },
    };
    expect(outcomeOf(answer)).toEqual({
      kind: 'unreadable',
      code: 'too_few_bands',
      message: 'too few bands: 2 found',
    });
    expect(outcomeOf({ ...answer, error: null })).toEqual({
      kind: 'unreadable',
      code: 'no_valid_reading',
      message: 'the service gave no value',
    });
  });
});

describe('problemOf', () => {
  it('tells offline from a service that does not answer', () => {
    const lost = new ApiError(0, 'network_error', 'unreachable');
    expect(problemOf(lost, false)).toEqual({ kind: 'offline' });
    expect(problemOf(lost, true)).toEqual({ kind: 'unreachable' });
  });

  it('keeps a refusal’s code, message and request ID', () => {
    const refused = new ApiError(413, 'too_large', 'too big', 'r1');
    expect(problemOf(refused, true)).toEqual({
      kind: 'refused',
      status: 413,
      code: 'too_large',
      message: 'too big',
      requestId: 'r1',
    });
    expect(problemOf(new Error('boom'), true)).toMatchObject({
      kind: 'refused',
      code: 'unexpected_response',
      message: 'Error: boom',
    });
  });
});

describe('titles and sentences', () => {
  it('titles each refusal and each unreadable reading', () => {
    expect(refusalTitle('too_large')).toBe('This photo is too large');
    expect(refusalTitle('invalid_image')).toMatch('cannot be read');
    expect(refusalTitle('internal_error')).toMatch('failed');
    expect(refusalTitle('unexpected_response')).toMatch('unexpected');
    expect(refusalTitle('anything else')).toMatch('refused');
    expect(unreadableTitle('too_small')).toMatch('too small');
    expect(unreadableTitle('too_few_bands')).toBe('Too few bands were found');
    expect(unreadableTitle('too_many_bands')).toMatch('More bands');
    expect(unreadableTitle('no_color')).toMatch('colors');
    expect(unreadableTitle('no_valid_reading')).toMatch('valid value');
  });

  it('turns the service’s message into a sentence', () => {
    expect(sentence('no resistor found: no box')).toBe(
      'No resistor found: no box.',
    );
    expect(sentence(' Done! ')).toBe('Done!');
    expect(sentence('')).toBe('');
  });
});

describe('format', () => {
  it('splits the value from its tolerance and temperature coefficient', () => {
    expect(splitValue('4.7 kΩ ±5%')).toEqual({
      value: '4.7 kΩ',
      tolerance: '±5%',
    });
    expect(splitValue('47 kΩ ±1%, 50 ppm/K')).toEqual({
      value: '47 kΩ',
      tolerance: '±1%, 50 ppm/K',
    });
    expect(splitValue('47 kΩ')).toEqual({ value: '47 kΩ' });
  });

  it('writes shares of the score', () => {
    expect(shareText(0.5)).toBe('50%');
    expect(shareText(0.0049)).toBe('0.5%');
    expect(shareText(0.000_02)).toBe('< 0.1%');
    expect(shareText(0)).toBe('0%');
  });

  it('writes the equation line from the multiplier step', () => {
    expect(equationLine(value)).toBe('523 × 10 = 5,230 Ω, tolerance ±0.5%');
    const sixBands: Value = { ...value, tempco_ppm_per_k: 50 };
    expect(equationLine(sixBands)).toBe(
      '523 × 10 = 5,230 Ω, tolerance ±0.5%, 50 ppm/K',
    );
    const threeBands: Value = {
      ...value,
      tolerance_percent: 20,
      steps: value.steps.filter((step) => step.role !== 'tolerance'),
    };
    expect(equationLine(threeBands)).toBe(
      '523 × 10 = 5,230 Ω, tolerance ±20% (no tolerance band)',
    );
  });

  it('names colors, numbers digits and describes photos', () => {
    expect(colorList(value.colors)).toBe('Green, red, orange, brown, green');
    expect(digitIndexes(value)).toEqual([1, 2, 3, undefined, undefined]);
    const sample = SAMPLES[0]!;
    expect(
      photoAlt({ url: 'blob:x', name: sample.file, blob: new Blob(), sample }),
    ).toBe(sample.alt);
    expect(
      photoAlt({ url: 'blob:x', name: 'IMG_1.jpg', blob: new Blob() }),
    ).toBe('Your photo, IMG_1.jpg');
  });
});
