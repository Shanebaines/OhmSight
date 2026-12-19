import type { Ref } from 'react';

import type { ErrorCode, PredictResponse } from '../api/types.ts';
import { Banner } from '../components/Banner.tsx';
import { Button } from '../components/Button.tsx';
import { OfflineIcon, SearchIcon } from '../components/icons.tsx';
import { photoAlt } from './format.ts';
import {
  NO_RESISTOR_TIPS,
  refusalTitle,
  RETAKE_TIPS,
  sentence,
  unreadableTitle,
  type Problem,
} from './outcome.ts';
import { PhotoWithBox } from './PhotoWithBox.tsx';
import { TipList } from './TipList.tsx';
import type { Photo } from './useScan.ts';

/** The button that starts over, unless a view says otherwise. */
const CHOOSE = 'Choose another photo';

interface AnswerProblemProps {
  photo: Photo;
  answer: PredictResponse;
  message: string;
  headingRef: Ref<HTMLHeadingElement>;
  onChoose: () => void;
  /** The words on the button that starts over. */
  chooseLabel?: string;
}

/** The photo was read, and the detector found no resistor in it. */
export function NoResistorView({
  photo,
  answer,
  message,
  headingRef,
  onChoose,
  chooseLabel = CHOOSE,
}: AnswerProblemProps) {
  return (
    <div className="mt-6 grid items-start gap-6 lg:grid-cols-2">
      <Banner
        tone="warning"
        icon={SearchIcon}
        title="No resistor found"
        titleLevel={2}
        titleRef={headingRef}
      >
        <p>The detector found no resistor in this photo.</p>
        <p className="mt-3 font-bold">For the next photo:</p>
        <TipList tips={NO_RESISTOR_TIPS} className="mt-1" />
        <p className="mt-3 text-xs text-ink-muted">
          The service said: {sentence(message)}
        </p>
        <Button className="mt-4" onClick={onChoose}>
          {chooseLabel}
        </Button>
      </Banner>
      <PhotoWithBox photo={photo} answer={answer} />
    </div>
  );
}

/** A resistor was found, but its bands gave no value. */
export function UnreadableView({
  photo,
  answer,
  code,
  message,
  headingRef,
  onChoose,
  chooseLabel = CHOOSE,
}: AnswerProblemProps & { code: ErrorCode }) {
  return (
    <div className="mt-6 grid items-start gap-6 lg:grid-cols-2">
      <Banner
        tone="warning"
        title={unreadableTitle(code)}
        titleLevel={2}
        titleRef={headingRef}
      >
        <p>The resistor was found, but its bands gave no value.</p>
        <p className="mt-3 font-bold">For the next photo:</p>
        <TipList tips={RETAKE_TIPS} className="mt-1" />
        <p className="mt-3 text-xs text-ink-muted">
          The service said: {sentence(message)}
        </p>
        <Button className="mt-4" onClick={onChoose}>
          {chooseLabel}
        </Button>
      </Banner>
      <PhotoWithBox photo={photo} answer={answer} state="idle" />
    </div>
  );
}

interface FailedViewProps {
  photo: Photo;
  problem: Problem;
  headingRef: Ref<HTMLHeadingElement>;
  onRetry: () => void;
  onChoose: () => void;
  /** The words on the button that starts over. */
  chooseLabel?: string;
}

/** The request gave no answer to show: offline, no service, or a refusal. */
export function FailedView({
  photo,
  problem,
  headingRef,
  onRetry,
  onChoose,
  chooseLabel = CHOOSE,
}: FailedViewProps) {
  const retry = (
    <Button className="mt-4" onClick={onRetry}>
      Try again
    </Button>
  );
  const choose = (primary: boolean) => (
    <Button
      variant={primary ? 'primary' : 'secondary'}
      className="mt-4"
      onClick={onChoose}
    >
      {chooseLabel}
    </Button>
  );
  let banner;
  if (problem.kind === 'offline') {
    banner = (
      <Banner
        tone="warning"
        icon={OfflineIcon}
        title="You are offline"
        titleLevel={2}
        titleRef={headingRef}
      >
        <p>
          Reading a photo needs the OhmSight service. Reconnect, then try again.
        </p>
        <div className="flex flex-wrap gap-3">
          {retry}
          {choose(false)}
        </div>
      </Banner>
    );
  } else if (problem.kind === 'unreachable') {
    banner = (
      <Banner
        tone="error"
        title="The OhmSight service is not answering"
        titleLevel={2}
        titleRef={headingRef}
      >
        <p>
          The request got no answer. If you run OhmSight yourself, start the
          service with <code className="font-mono">make serve</code>, then try
          again.
        </p>
        <div className="flex flex-wrap gap-3">
          {retry}
          {choose(false)}
        </div>
      </Banner>
    );
  } else {
    const canRetry =
      problem.code === 'internal_error' ||
      problem.code === 'unexpected_response';
    banner = (
      <Banner
        tone="error"
        title={refusalTitle(problem.code)}
        titleLevel={2}
        titleRef={headingRef}
      >
        <p>{sentence(problem.message)}</p>
        {problem.requestId !== null && (
          <p className="mt-2 text-xs text-ink-muted">
            Request ID:{' '}
            <span className="font-mono select-all">{problem.requestId}</span>
          </p>
        )}
        <div className="flex flex-wrap gap-3">
          {canRetry && retry}
          {choose(!canRetry)}
        </div>
      </Banner>
    );
  }
  return (
    <div className="mt-6 grid items-start gap-6 lg:grid-cols-2">
      {banner}
      {problem.kind !== 'refused' && (
        <img
          src={photo.url}
          alt={photoAlt(photo)}
          className="block w-full rounded-xl border border-line"
        />
      )}
    </div>
  );
}
