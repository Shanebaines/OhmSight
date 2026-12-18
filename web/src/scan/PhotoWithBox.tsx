import type { PredictResponse } from '../api/types.ts';
import {
  ViewfinderCorners,
  type ViewfinderState,
} from '../components/ViewfinderCorners.tsx';
import { photoAlt } from './format.ts';
import { boxPercent } from './geometry.ts';
import { sampleCredit } from './samples.ts';
import type { Photo } from './useScan.ts';

/** How far the corners start outside the box: the "locked" frame closes in by as much. */
const LOCK_INSET = 10;

interface PhotoWithBoxProps {
  photo: Photo;
  answer: PredictResponse;
  /** locked: a reading; idle: a resistor found but not read. */
  state?: ViewfinderState;
}

/** The photo, with copper viewfinder corners closing in on the resistor found. */
export function PhotoWithBox({
  photo,
  answer,
  state = 'locked',
}: PhotoWithBoxProps) {
  const resistor = answer.resistor;
  const box = resistor ? boxPercent(resistor.box, answer.image) : null;
  const others = answer.other_resistors.length;
  return (
    <figure>
      <div className="relative">
        <img
          src={photo.url}
          alt={photoAlt(photo)}
          className="block w-full rounded-xl border border-line"
        />
        {box !== null && (
          <div
            className="absolute"
            style={{
              left: `calc(${box.left}% - ${LOCK_INSET}px)`,
              top: `calc(${box.top}% - ${LOCK_INSET}px)`,
              width: `calc(${box.width}% + ${2 * LOCK_INSET}px)`,
              height: `calc(${box.height}% + ${2 * LOCK_INSET}px)`,
            }}
          >
            <ViewfinderCorners
              state={state}
              size="clamp(8px, 30%, 24px)"
              className="size-full"
            />
          </div>
        )}
      </div>
      <figcaption className="mt-2 space-y-1 text-sm text-ink-muted">
        {resistor !== null && (
          <span className="block">
            The copper corners mark the resistor found (detector score{' '}
            <span className="font-mono">{resistor.score.toFixed(2)}</span>).
            {others > 0 &&
              ` ${others} more ${others === 1 ? 'resistor was' : 'resistors were'} found and not read.`}
          </span>
        )}
        {photo.sample !== undefined && (
          <span className="block">
            {sampleCredit(photo.sample)} True value:{' '}
            <span className="font-mono">{photo.sample.value}</span>.
          </span>
        )}
      </figcaption>
    </figure>
  );
}
