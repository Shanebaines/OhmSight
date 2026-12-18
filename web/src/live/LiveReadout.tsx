import { useId, type Ref } from 'react';

import { Button } from '../components/Button.tsx';
import { DownloadIcon, LockIcon, RotateIcon } from '../components/icons.tsx';
import { Readout } from '../components/Readout.tsx';
import { colorList, splitValue } from '../scan/format.ts';
import { CopyButton } from '../scan/CopyButton.tsx';
import type { LiveReadoutData } from './reading.ts';

/** "Locked", in words with a padlock: the state never rests on color. */
export function LockedBadge() {
  return (
    <p className="inline-flex items-center gap-1.5 rounded-full border border-accent-ink bg-accent-tint px-3 py-1 font-mono text-sm font-medium">
      <LockIcon className="size-4 text-accent-ink" />
      Locked
    </p>
  );
}

/** How close the reading is to locking: readings in a row of one value. */
function LockProgress({
  streak,
  lockAfter,
}: {
  streak: number;
  lockAfter: number;
}) {
  const labelId = useId();
  return (
    <div className="mt-4">
      <div className="flex items-baseline justify-between gap-4 text-sm">
        <span id={labelId} className="font-semibold">
          Holding steady
        </span>
        <span className="font-mono">
          {streak} of {lockAfter} in a row
        </span>
      </div>
      <div
        role="meter"
        aria-labelledby={labelId}
        aria-valuemin={0}
        aria-valuemax={lockAfter}
        aria-valuenow={streak}
        aria-valuetext={`${streak} of ${lockAfter} readings in a row agree`}
        className="mt-2 flex gap-1"
      >
        {Array.from({ length: lockAfter }, (_, i) => (
          <span
            key={i}
            className={
              i < streak
                ? 'h-2 flex-1 rounded-full bg-main'
                : 'h-2 flex-1 rounded-full border border-line-strong'
            }
          />
        ))}
      </div>
      <p className="mt-2 text-sm text-ink-muted">
        The reading locks when {lockAfter} readings in a row agree.
      </p>
    </div>
  );
}

export interface LiveReadoutProps {
  data: LiveReadoutData | null;
  /** Whether the camera is on. */
  cameraOn: boolean;
  headingRef: Ref<HTMLHeadingElement>;
  onSnapshot: () => void;
  onScanAgain: () => void;
  /** No picture to save (the browser could not keep the frame). */
  snapshotDisabled?: boolean;
}

/**
 * The live reading: the voted value with its confidence while the stream
 * reads; once the service locks it, the value stays still under a
 * "Locked" badge, with "Capture snapshot" and "Scan again".
 */
export function LiveReadout({
  data,
  cameraOn,
  headingRef,
  onSnapshot,
  onScanAgain,
  snapshotDisabled = false,
}: LiveReadoutProps) {
  const headingId = useId();
  const locked = data?.locked ?? false;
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
        {locked && <LockedBadge />}
      </div>

      {data === null ? (
        <div className="mt-3 rounded-2xl border border-dashed border-line-strong p-6 text-ink-muted">
          {cameraOn
            ? 'Hold one resistor up to the camera, side on. The reading appears here.'
            : 'Start the camera to read a resistor live.'}
        </div>
      ) : (
        <>
          <Readout
            {...splitValue(data.text)}
            confidence={data.confidence}
            unsure={data.unsure}
            label={locked ? 'Locked reading' : 'Reading'}
            caption={
              data.colors.length > 0 ? colorList(data.colors) : undefined
            }
            actions={locked ? <CopyButton text={data.text} /> : undefined}
            className="mt-3"
          />
          {locked ? (
            <div className="mt-4 flex flex-wrap gap-3">
              <Button
                variant="accent"
                icon={<DownloadIcon className="size-4" />}
                onClick={onSnapshot}
                disabled={snapshotDisabled}
              >
                Capture snapshot
              </Button>
              <Button
                variant="secondary"
                icon={<RotateIcon className="size-4" />}
                onClick={onScanAgain}
              >
                Scan again
              </Button>
            </div>
          ) : (
            <LockProgress streak={data.streak} lockAfter={data.lockAfter} />
          )}
        </>
      )}
    </section>
  );
}
