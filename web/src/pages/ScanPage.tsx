import { useEffect, useRef, useState, type DragEvent, type Ref } from 'react';

import { CameraIcon, UploadIcon } from '../components/icons.tsx';
import { Banner } from '../components/Banner.tsx';
import { SegmentedControl } from '../components/SegmentedControl.tsx';
import { stagger } from '../design/motion.ts';
import { cx } from '../lib/cx.ts';
import { LiveView } from '../live/LiveView.tsx';
import { ACCEPT } from '../scan/checks.ts';
import { outcomeOf } from '../scan/outcome.ts';
import {
  FailedView,
  NoResistorView,
  UnreadableView,
} from '../scan/ProblemViews.tsx';
import { ReadingView } from '../scan/ReadingView.tsx';
import { ResultView } from '../scan/ResultView.tsx';
import { PhotoBar, UploadPanel } from '../scan/UploadPanel.tsx';
import { useScan, type ScanState } from '../scan/useScan.ts';

type Mode = 'upload' | 'live';

const MODES = [
  {
    value: 'upload',
    label: 'Upload',
    icon: <UploadIcon className="size-4" />,
  },
  {
    value: 'live',
    label: 'Live camera',
    icon: <CameraIcon className="size-4" />,
  },
] as const;

function hasFiles(event: DragEvent | globalThis.DragEvent): boolean {
  return event.dataTransfer?.types.includes('Files') ?? false;
}

/** Whether a paste lands in a field that takes text. */
function isEditable(target: EventTarget | null): boolean {
  return (
    target instanceof HTMLElement &&
    (target.isContentEditable ||
      target instanceof HTMLInputElement ||
      target instanceof HTMLTextAreaElement)
  );
}

/**
 * The home page: read a resistor. Upload mode takes a photo dropped, chosen
 * or pasted (or a sample), sends it to the service, and shows the reading.
 * Live camera mode streams the camera to the service and reads as you hold
 * a resistor up to it (src/live).
 */
export function ScanPage() {
  const [mode, setMode] = useState<Mode>('upload');
  const scan = useScan();
  const { state, read, warn } = scan;
  const input = useRef<HTMLInputElement>(null);
  const heading = useRef<HTMLHeadingElement>(null);
  const choose = useRef<HTMLButtonElement>(null);
  const shown = useRef<ScanState>(state);
  const [dragDepth, setDragDepth] = useState(0);

  // Focus follows the flow: to the heading of what appears, and back to
  // "Choose a photo" after a cancel.
  useEffect(() => {
    const before = shown.current;
    shown.current = state;
    if (before === state) return;
    if (state.kind === 'empty') choose.current?.focus();
    else heading.current?.focus();
  }, [state]);

  // Paste a photo anywhere on the page.
  useEffect(() => {
    if (mode !== 'upload') return;
    function onPaste(event: ClipboardEvent) {
      if (isEditable(event.target)) return;
      const file = event.clipboardData?.files[0];
      if (file === undefined) {
        warn(
          'There is no image on the clipboard. Copy a photo, then paste it here.',
        );
        return;
      }
      event.preventDefault();
      read(file, file.name || 'pasted image');
    }
    window.addEventListener('paste', onPaste);
    return () => window.removeEventListener('paste', onPaste);
  }, [mode, read, warn]);

  // A photo dropped beside the drop area must not replace the page.
  useEffect(() => {
    function hold(event: globalThis.DragEvent) {
      if (hasFiles(event)) event.preventDefault();
    }
    window.addEventListener('dragover', hold);
    window.addEventListener('drop', hold);
    return () => {
      window.removeEventListener('dragover', hold);
      window.removeEventListener('drop', hold);
    };
  }, []);

  const openPicker = () => input.current?.click();
  const dragging = dragDepth > 0;

  return (
    <>
      <title>Scan · OhmSight</title>
      <p className="enter label-mono text-accent-ink">Scan</p>
      <h1
        className="mt-3 enter text-4xl leading-[1.05] font-black tracking-tighter sm:text-5xl"
        style={stagger(1)}
      >
        Read a resistor&rsquo;s value.
      </h1>
      <p
        className="mt-4 max-w-prose enter text-lg text-ink-muted"
        style={stagger(2)}
      >
        Show OhmSight a photo of one resistor, or hold one up to the camera: it
        finds the resistor, reads its color bands and works out the value, step
        by step.
      </p>
      <SegmentedControl<Mode>
        legend="How to scan"
        options={MODES}
        value={mode}
        onChange={setMode}
        className="mt-6 enter"
      />

      {mode === 'live' && <LiveView onUseUpload={() => setMode('upload')} />}

      <section
        hidden={mode !== 'upload'}
        aria-label="Upload a photo"
        className="relative mt-8"
        onDragEnter={(event) => {
          if (!hasFiles(event)) return;
          event.preventDefault();
          setDragDepth((depth) => depth + 1);
        }}
        onDragOver={(event) => {
          if (!hasFiles(event)) return;
          event.preventDefault();
          event.dataTransfer.dropEffect = 'copy';
        }}
        onDragLeave={(event) => {
          if (!hasFiles(event)) return;
          setDragDepth((depth) => Math.max(0, depth - 1));
        }}
        onDrop={(event) => {
          event.preventDefault();
          setDragDepth(0);
          const file = event.dataTransfer.files[0];
          if (file !== undefined) read(file, file.name);
        }}
      >
        <input
          ref={input}
          type="file"
          accept={ACCEPT}
          hidden
          data-testid="photo-input"
          onChange={(event) => {
            const file = event.target.files?.[0];
            if (file !== undefined) read(file, file.name);
            event.target.value = '';
          }}
        />

        {scan.notice !== null && (
          <Banner
            tone="warning"
            live
            title="That file was not sent"
            className="mb-6"
          >
            {scan.notice}
          </Banner>
        )}

        {state.kind === 'empty' ? (
          <UploadPanel
            onChoose={openPicker}
            onSample={(sample) => void scan.readSample(sample)}
            chooseRef={choose}
          />
        ) : (
          <PhotoBar
            onChoose={openPicker}
            onSample={(sample) => void scan.readSample(sample)}
          />
        )}

        {state.kind === 'reading' && (
          <ReadingView
            photo={state.photo}
            headingRef={heading}
            onCancel={scan.cancel}
          />
        )}
        {state.kind === 'done' && (
          <Answer
            key={state.answer.request_id}
            state={state}
            headingRef={heading}
            onChoose={openPicker}
          />
        )}
        {state.kind === 'failed' && (
          <FailedView
            photo={state.photo}
            problem={state.problem}
            headingRef={heading}
            onRetry={scan.retry}
            onChoose={openPicker}
          />
        )}

        <div
          aria-hidden="true"
          className={cx(
            'pointer-events-none absolute -inset-3 grid place-items-center rounded-3xl border-2 border-dashed border-main bg-main-tint/95 transition-opacity duration-200 ease-out-soft',
            dragging ? 'opacity-100' : 'opacity-0',
          )}
        >
          <p className="flex items-center gap-3 text-xl font-extrabold">
            <UploadIcon className="size-6 text-main" />
            Drop the photo to read it
          </p>
        </div>
      </section>
    </>
  );
}

function Answer({
  state,
  headingRef,
  onChoose,
}: {
  state: Extract<ScanState, { kind: 'done' }>;
  headingRef: Ref<HTMLHeadingElement>;
  onChoose: () => void;
}) {
  const { photo, answer } = state;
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
        />
      );
  }
}
