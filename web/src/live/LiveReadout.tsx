import { useId, type Ref } from 'react';

import { Readout } from '../components/Readout.tsx';
import { colorList, splitValue } from '../scan/format.ts';
import type { LiveReadoutData } from './reading.ts';
import { STEADY_FRAMES } from './steady.ts';

/**
 * How close the camera is to taking its picture: answers in a row with the
 * resistor in the same place.
 */
function FindProgress({ count }: { count: number }) {
  const labelId = useId();
  const shown = Math.min(count, STEADY_FRAMES);
  return (
    <div className="mt-4">
      <div className="flex items-baseline justify-between gap-4 text-sm">
        <span id={labelId} className="font-semibold">
          Finding the resistor
        </span>
        <span className="font-mono">
          {shown} of {STEADY_FRAMES} in a row
        </span>
      </div>
      <div
        role="meter"
        aria-labelledby={labelId}
        aria-valuemin={0}
        aria-valuemax={STEADY_FRAMES}
        aria-valuenow={shown}
        aria-valuetext={`Found in the same place in ${shown} of ${STEADY_FRAMES} frames in a row`}
        className="mt-2 flex gap-1"
      >
        {Array.from({ length: STEADY_FRAMES }, (_, i) => (
          <span
            key={i}
            className={
              i < shown
                ? 'h-2 flex-1 rounded-full bg-main'
                : 'h-2 flex-1 rounded-full border border-line-strong'
            }
          />
        ))}
      </div>
      <p className="mt-2 text-sm text-ink-muted">
        When the resistor stays in place for {STEADY_FRAMES} frames in a row,
        the camera takes a picture and reads it in full, like an upload.
      </p>
    </div>
  );
}

export interface LiveReadoutProps {
  /** The live vote, or null while none. */
  data: LiveReadoutData | null;
  /** Answers in a row with the resistor in the same place. */
  found: number;
  /** Whether the camera is on. */
  cameraOn: boolean;
  headingRef: Ref<HTMLHeadingElement>;
}

/**
 * The live reading: a preview of the value while the camera streams, and
 * how close it is to taking the picture that gives the result.
 */
export function LiveReadout({
  data,
  found,
  cameraOn,
  headingRef,
}: LiveReadoutProps) {
  const headingId = useId();
  return (
    <section aria-labelledby={headingId}>
      <div className="flex min-h-9 flex-wrap items-center justify-between gap-3">
        <h2
          id={headingId}
          ref={headingRef}
          tabIndex={-1}
          className="scroll-mt-24 text-xl font-extrabold tracking-tight"
        >
          Live reading
        </h2>
      </div>

      {data === null ? (
        <div className="mt-3 rounded-2xl border border-dashed border-line-strong p-6 text-ink-muted">
          {cameraOn
            ? 'Hold one resistor up to the camera, side on. The reading appears here.'
            : 'Start the camera to read a resistor live.'}
        </div>
      ) : (
        <Readout
          {...splitValue(data.text)}
          confidence={data.confidence}
          unsure={data.unsure}
          label="Reading"
          caption={data.colors.length > 0 ? colorList(data.colors) : undefined}
          className="mt-3"
        />
      )}
      {cameraOn && <FindProgress count={found} />}
    </section>
  );
}
