import { useMemo, type CSSProperties, type Ref } from 'react';

import type { PredictResponse, Value } from '../api/types.ts';
import { Banner } from '../components/Banner.tsx';
import { Card } from '../components/Card.tsx';
import { DecodeCard } from '../components/DecodeCard.tsx';
import { RotateIcon } from '../components/icons.tsx';
import { Readout } from '../components/Readout.tsx';
import { stagger } from '../design/motion.ts';
import { CopyButton } from './CopyButton.tsx';
import {
  colorList,
  digitIndexes,
  equationLine,
  shareText,
  splitValue,
} from './format.ts';
import { levelView, tiltText } from './geometry.ts';
import { sentence, UNSURE_TIPS } from './outcome.ts';
import { PhotoWithBox } from './PhotoWithBox.tsx';
import { ResistorCloseUp } from './ResistorCloseUp.tsx';
import { TipList } from './TipList.tsx';
import type { Photo } from './useScan.ts';

interface ResultViewProps {
  photo: Photo;
  answer: PredictResponse;
  value: Value;
  unsure: boolean;
  headingRef: Ref<HTMLHeadingElement>;
}

/** A reading: the value, how it was decoded, and where the bands are in the photo. */
export function ResultView({
  photo,
  answer,
  value,
  unsure,
  headingRef,
}: ResultViewProps) {
  const view = useMemo(() => levelView(answer), [answer]);
  const parts = splitValue(value.text);
  const confidence = answer.confidence?.overall ?? value.confidence;
  const name = photo.sample ? `Sample: ${photo.sample.title}` : photo.name;
  return (
    <div className="mt-6">
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <h2
          ref={headingRef}
          tabIndex={-1}
          className="scroll-mt-24 text-2xl font-black tracking-tight"
        >
          Result
        </h2>
        <p className="text-sm text-ink-muted">
          {name} · read in{' '}
          <span className="font-mono">
            {Math.round(answer.timings_ms.total ?? 0)} ms
          </span>
        </p>
      </div>
      {unsure && (
        <Banner
          tone="warning"
          className="mt-4 enter"
          title="Unsure reading: check the bands before you use this value."
        >
          <p>
            {sentence(
              answer.error?.message ??
                'The decoder is unsure: another value is close behind',
            )}
          </p>
          <p className="mt-2 font-bold">For a surer reading:</p>
          <TipList tips={UNSURE_TIPS} className="mt-1" />
        </Banner>
      )}
      <div className="mt-6 grid gap-6 lg:grid-cols-2">
        <div className="space-y-6">
          <Readout
            live
            label={unsure ? 'Best guess' : 'Resistance'}
            value={parts.value}
            tolerance={parts.tolerance}
            confidence={confidence}
            unsure={unsure}
            caption={colorList(value.colors)}
            actions={<CopyButton text={value.text} />}
            className="enter"
          />
          <Alternatives value={value} style={stagger(1)} />
          <Orientation answer={answer} value={value} style={stagger(2)} />
        </div>
        <div className="space-y-6">
          <PhotoWithBox photo={photo} answer={answer} />
          {view !== null && (
            <ResistorCloseUp
              photo={photo}
              answer={answer}
              value={value}
              view={view}
            />
          )}
        </div>
      </div>
      <DecodeSteps value={value} />
    </div>
  );
}

function DecodeSteps({ value }: { value: Value }) {
  const digits = digitIndexes(value);
  return (
    <Card
      eyebrow="Decode"
      title="Step by step"
      description="Each band in reading order: its color, what it means and how sure the color classifier is."
      className="mt-6"
    >
      <ol
        className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-(--steps)"
        style={
          {
            '--steps': `repeat(${value.steps.length}, minmax(0, 1fr))`,
          } as CSSProperties
        }
      >
        {value.steps.map((step, i) => (
          <li key={step.band} className="enter" style={stagger(i)}>
            <DecodeCard
              band={i + 1}
              color={step.color}
              role={step.role}
              digitIndex={digits[i]}
              probability={step.probability}
              className="h-full"
            />
          </li>
        ))}
      </ol>
      <p className="mt-5 font-mono text-lg">{equationLine(value)}</p>
    </Card>
  );
}

function Alternatives({
  value,
  style,
}: {
  value: Value;
  style?: CSSProperties;
}) {
  return (
    <Card
      eyebrow="Alternatives"
      title="Runner-up values"
      description="Other values the decoder weighed, with their share of its score."
      className="enter"
      style={style}
    >
      {value.alternatives.length === 0 ? (
        <p className="text-sm">No other value came close.</p>
      ) : (
        <ol className="divide-y divide-line">
          {value.alternatives.map((alternative, i) => (
            <li
              key={alternative.text}
              className="flex items-baseline justify-between gap-4 py-2"
            >
              <span className="font-mono">
                <span className="text-ink-muted">{i + 1}.</span>{' '}
                {alternative.text}
              </span>
              <span className="font-mono text-sm text-ink-muted">
                {shareText(alternative.score)}
              </span>
            </li>
          ))}
        </ol>
      )}
      <p className="mt-3 text-xs text-ink-muted">
        The value read has{' '}
        <span className="font-mono">{shareText(value.confidence)}</span> of the
        score.
      </p>
    </Card>
  );
}

function Orientation({
  answer,
  value,
  style,
}: {
  answer: PredictResponse;
  value: Value;
  style?: CSSProperties;
}) {
  const rotation = answer.resistor?.rotation_degrees ?? null;
  const dropped = value.dropped_band;
  return (
    <Card
      eyebrow="Orientation"
      title="How the resistor lies"
      className="enter"
      style={style}
    >
      <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-2 text-sm">
        {rotation !== null && (
          <>
            <dt className="label-mono text-ink-muted">Tilt</dt>
            <dd className="flex items-center gap-2">
              <RotateIcon className="size-4 shrink-0 text-ink-muted" />
              {tiltText(rotation)}
            </dd>
          </>
        )}
        <dt className="label-mono text-ink-muted">Read</dt>
        <dd>
          {value.orientation === 'reversed'
            ? 'Reversed: from the right-hand end of the resistor laid level'
            : 'Forward: from the left-hand end of the resistor laid level'}
        </dd>
        <dt className="label-mono text-ink-muted">Bands</dt>
        <dd>
          {value.band_count} read
          {dropped !== null &&
            `; one more was left out as a likely false detection`}
        </dd>
      </dl>
      <p className="mt-3 text-xs text-ink-muted">
        The tolerance band, set apart by a wider gap, is read last; gold and
        silver never come first. The close-up is turned to read left to right.
      </p>
    </Card>
  );
}
