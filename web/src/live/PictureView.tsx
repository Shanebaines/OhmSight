import type { Ref } from 'react';

import { Button } from '../components/Button.tsx';
import {
  CameraIcon,
  DownloadIcon,
  RotateIcon,
  StopIcon,
} from '../components/icons.tsx';
import { AnswerView } from '../scan/AnswerView.tsx';
import { FailedView } from '../scan/ProblemViews.tsx';
import { ReadingView } from '../scan/ReadingView.tsx';
import type { ScanState } from '../scan/useScan.ts';
import { STEADY_FRAMES } from './steady.ts';

const SCAN_AGAIN = 'Scan again';

export interface PictureViewProps {
  /** The picture's reading; empty while the picture is being made. */
  state: ScanState;
  /** Whether the camera is still on (it can be stopped while the result shows). */
  cameraOn: boolean;
  headingRef: Ref<HTMLHeadingElement>;
  onScanAgain: () => void;
  onRetry: () => void;
  onSnapshot: () => void;
  snapshotDisabled: boolean;
  onStopCamera: () => void;
}

/**
 * The picture the live camera took once the resistor was steadily found,
 * read like an upload: the same result, problems and tips as Upload mode.
 */
export function PictureView({
  state,
  cameraOn,
  headingRef,
  onScanAgain,
  onRetry,
  onSnapshot,
  snapshotDisabled,
  onStopCamera,
}: PictureViewProps) {
  return (
    <div>
      <div className="flex flex-wrap items-start justify-between gap-4 rounded-2xl border border-line bg-surface p-4 shadow-card sm:p-5">
        <div className="flex max-w-prose min-w-0 items-start gap-3">
          <span className="grid size-10 shrink-0 place-items-center rounded-full bg-main-tint text-main">
            <CameraIcon className="size-5" />
          </span>
          <div>
            <p className="font-bold">Picture taken</p>
            <p className="mt-0.5 text-sm text-ink-muted">
              The resistor stayed in place for {STEADY_FRAMES} frames, so the
              camera took this picture at full size and read it like an upload.
              It is read in memory and is not saved.
            </p>
          </div>
        </div>
        <div className="flex flex-wrap gap-3">
          <Button
            variant="accent"
            icon={<RotateIcon className="size-4" />}
            onClick={onScanAgain}
          >
            {SCAN_AGAIN}
          </Button>
          <Button
            variant="secondary"
            icon={<DownloadIcon className="size-4" />}
            onClick={onSnapshot}
            disabled={snapshotDisabled}
          >
            Capture snapshot
          </Button>
          {cameraOn && (
            <Button
              variant="secondary"
              icon={<StopIcon className="size-4" />}
              onClick={onStopCamera}
            >
              Stop camera
            </Button>
          )}
        </div>
      </div>

      {state.kind === 'empty' && (
        <h2
          ref={headingRef}
          tabIndex={-1}
          className="mt-6 scroll-mt-24 text-2xl font-black tracking-tight"
        >
          Taking the picture…
        </h2>
      )}
      {state.kind === 'reading' && (
        <ReadingView
          photo={state.photo}
          headingRef={headingRef}
          onCancel={onScanAgain}
        />
      )}
      {state.kind === 'done' && (
        <AnswerView
          key={state.answer.request_id}
          photo={state.photo}
          answer={state.answer}
          headingRef={headingRef}
          onChoose={onScanAgain}
          chooseLabel={SCAN_AGAIN}
        />
      )}
      {state.kind === 'failed' && (
        <FailedView
          photo={state.photo}
          problem={state.problem}
          headingRef={headingRef}
          onRetry={onRetry}
          onChoose={onScanAgain}
          chooseLabel={SCAN_AGAIN}
        />
      )}
    </div>
  );
}
