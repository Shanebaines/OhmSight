import type { Ref } from 'react';

import { Button } from '../components/Button.tsx';
import { Card } from '../components/Card.tsx';
import { UploadIcon } from '../components/icons.tsx';
import { ViewfinderCorners } from '../components/ViewfinderCorners.tsx';
import { stagger } from '../design/motion.ts';
import { MAX_UPLOAD_MB } from './checks.ts';
import { SampleList, SampleThumbnails } from './SampleList.tsx';
import type { Sample } from './samples.ts';

interface UploadProps {
  onChoose: () => void;
  onSample: (sample: Sample) => void;
  chooseRef?: Ref<HTMLButtonElement>;
}

/** The start: where to drop, choose or paste a photo, tips, and the samples. */
export function UploadPanel({ onChoose, onSample, chooseRef }: UploadProps) {
  return (
    <>
      <div className="grid gap-6 lg:grid-cols-[1.3fr_1fr]">
        <ViewfinderCorners size={32} className="enter">
          <div className="grid min-h-72 place-items-center rounded-2xl border-2 border-dashed border-line-strong bg-surface/80 px-6 py-10 text-center">
            <div>
              <UploadIcon className="mx-auto size-9 text-main" />
              <h2 className="mt-3 text-2xl font-extrabold tracking-tight">
                Drop a photo of a resistor here
              </h2>
              <p className="mt-2 text-ink-muted">or</p>
              <Button
                ref={chooseRef}
                size="lg"
                className="mt-2"
                icon={<UploadIcon className="size-5" />}
                onClick={onChoose}
              >
                Choose a photo
              </Button>
              <p className="mt-5 text-sm text-ink-muted">
                You can also paste one: <Key>Ctrl</Key> + <Key>V</Key>, or{' '}
                <Key>⌘</Key> + <Key>V</Key> on a Mac.
                <br />
                JPEG, PNG or WebP, up to {MAX_UPLOAD_MB} MB.
              </p>
            </div>
          </div>
        </ViewfinderCorners>
        <Card
          eyebrow="Tips"
          title="For a good reading"
          headingLevel={2}
          className="enter"
          style={stagger(1)}
        >
          <ol className="list-decimal space-y-2 pl-5 text-sm">
            <li>One resistor per photo, with every band facing the camera.</li>
            <li>Get close: let the resistor fill much of the frame.</li>
            <li>A plain background, and even, white light without glare.</li>
          </ol>
          <p className="mt-5 border-t border-line pt-4 text-sm text-ink-muted">
            Your photo goes to the OhmSight service, is read in memory and is
            not stored.
          </p>
        </Card>
      </div>
      <SampleList onSample={onSample} />
    </>
  );
}

/** Above a result: choose another photo, or a sample. */
export function PhotoBar({ onChoose, onSample, chooseRef }: UploadProps) {
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-3 rounded-2xl border border-line bg-surface p-3 shadow-card">
      <Button
        ref={chooseRef}
        variant="secondary"
        icon={<UploadIcon className="size-4" />}
        onClick={onChoose}
      >
        Choose another photo
      </Button>
      <p className="text-sm text-ink-muted">or drop or paste one</p>
      <div className="sm:ml-auto">
        <SampleThumbnails onSample={onSample} />
      </div>
    </div>
  );
}

function Key({ children }: { children: string }) {
  return (
    <kbd className="rounded border border-line-strong bg-surface px-1.5 py-px font-mono text-xs text-ink">
      {children}
    </kbd>
  );
}
