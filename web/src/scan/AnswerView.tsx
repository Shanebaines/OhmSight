import type { Ref } from 'react';

import type { PredictResponse } from '../api/types.ts';
import { outcomeOf } from './outcome.ts';
import { NoResistorView, UnreadableView } from './ProblemViews.tsx';
import { ResultView } from './ResultView.tsx';
import type { Photo } from './useScan.ts';

interface AnswerViewProps {
  photo: Photo;
  answer: PredictResponse;
  headingRef: Ref<HTMLHeadingElement>;
  /** Start over with another photo (Upload) or another picture (Live). */
  onChoose: () => void;
  /** The words on that button. */
  chooseLabel?: string;
}

/**
 * The service's answer for one photo: the reading, or why there is none.
 * Upload mode and the live camera's picture show it alike.
 */
export function AnswerView({
  photo,
  answer,
  headingRef,
  onChoose,
  chooseLabel,
}: AnswerViewProps) {
  const outcome = outcomeOf(answer);
  switch (outcome.kind) {
    case 'read':
      return (
        <ResultView
          photo={photo}
          answer={answer}
          value={outcome.value}
          unsure={outcome.unsure}
          headingRef={headingRef}
        />
      );
    case 'no-resistor':
      return (
        <NoResistorView
          photo={photo}
          answer={answer}
          message={outcome.message}
          headingRef={headingRef}
          onChoose={onChoose}
          chooseLabel={chooseLabel}
        />
      );
    case 'unreadable':
      return (
        <UnreadableView
          photo={photo}
          answer={answer}
          code={outcome.code}
          message={outcome.message}
          headingRef={headingRef}
          onChoose={onChoose}
          chooseLabel={chooseLabel}
        />
      );
  }
}
