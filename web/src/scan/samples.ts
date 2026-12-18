/**
 * The sample photos the Scan page offers: three synthetic renders made by
 * scripts/make_web_samples.py with OhmSight's own generator (no third-party
 * image), described in samples/samples.json.
 */
import type { Color } from '../api/types.ts';
import described from './samples/samples.json';

const urls = import.meta.glob<string>('./samples/*.jpg', {
  eager: true,
  query: '?url',
  import: 'default',
});

export interface Sample {
  /** The file name without its extension, such as "seed2029-345". */
  id: string;
  /** The file name, sent as the upload's name. */
  file: string;
  url: string;
  title: string;
  /** What the photo shows, for screen readers. */
  alt: string;
  /** The value the resistor was rendered with: the right answer. */
  value: string;
  /** Its colors, in reading order. */
  bands: Color[];
  /** How it was made: generator, seed and image index. */
  madeBy: string;
}

export const SAMPLES: readonly Sample[] = described.map((sample) => {
  const url = urls[`./samples/${sample.file}`];
  if (url === undefined) throw new Error(`no image for ${sample.file}`);
  return {
    id: sample.file.replace(/\.jpg$/, ''),
    file: sample.file,
    url,
    title: sample.title,
    alt: sample.alt,
    value: sample.value,
    bands: sample.bands as Color[],
    madeBy: sample.made_by,
  };
});

/** Where a sample comes from, in words. */
export function sampleCredit(sample: Sample): string {
  return `Synthetic image rendered by OhmSight's own generator (${sample.madeBy}); no third-party content.`;
}
