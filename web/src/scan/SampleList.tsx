import { useId } from 'react';

import { stagger } from '../design/motion.ts';
import { SAMPLES, type Sample } from './samples.ts';

interface SampleListProps {
  onSample: (sample: Sample) => void;
}

/** The three sample photos as cards: picture, title and true value. */
export function SampleList({ onSample }: SampleListProps) {
  const headingId = useId();
  return (
    <section aria-labelledby={headingId} className="mt-12">
      <h2 id={headingId} className="text-xl font-extrabold tracking-tight">
        No photo at hand? Try a sample
      </h2>
      <p className="mt-1.5 max-w-prose text-sm text-ink-muted">
        Synthetic photos rendered by OhmSight&rsquo;s own generator: no
        third-party images. Each was made with a known value, so you can check
        the answer.
      </p>
      <ul className="mt-5 grid gap-5 sm:grid-cols-3">
        {SAMPLES.map((sample, index) => (
          <li key={sample.id} className="enter" style={stagger(index + 2)}>
            <button
              type="button"
              onClick={() => onSample(sample)}
              className="block w-full overflow-hidden rounded-2xl border border-line bg-surface text-left shadow-card transition-colors duration-200 ease-out-soft hover:border-line-strong"
            >
              <img
                src={sample.url}
                alt=""
                width={640}
                height={480}
                className="block aspect-[4/3] w-full object-cover"
              />
              <span className="block p-4">
                <span className="sr-only">Read the sample:</span>{' '}
                <span className="block font-bold">{sample.title}</span>{' '}
                <span className="mt-1 block font-mono text-sm text-ink-muted">
                  True value {sample.value}
                </span>
              </span>
            </button>
            <p className="mt-2 font-mono text-xs text-ink-muted">
              {sample.madeBy}
            </p>
          </li>
        ))}
      </ul>
    </section>
  );
}

/** The samples as small pictures, for the bar above a result. */
export function SampleThumbnails({ onSample }: SampleListProps) {
  const labelId = useId();
  return (
    <div className="flex items-center gap-2">
      <span id={labelId} className="label-mono text-ink-muted">
        Samples
      </span>
      <ul aria-labelledby={labelId} className="flex gap-2">
        {SAMPLES.map((sample) => (
          <li key={sample.id}>
            <button
              type="button"
              onClick={() => onSample(sample)}
              title={sample.title}
              className="block overflow-hidden rounded-lg border border-line-strong"
            >
              <img
                src={sample.url}
                alt=""
                width={64}
                height={48}
                className="block h-9 w-12 object-cover"
              />
              <span className="sr-only">Read the sample: {sample.title}</span>
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}
