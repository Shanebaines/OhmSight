import { useId, type Ref } from 'react';

import { Button } from '../components/Button.tsx';
import { Skeleton } from '../components/Skeleton.tsx';
import { ViewfinderCorners } from '../components/ViewfinderCorners.tsx';
import { photoAlt } from './format.ts';
import type { Photo } from './useScan.ts';

interface ReadingViewProps {
  photo: Photo;
  headingRef: Ref<HTMLHeadingElement>;
  onCancel: () => void;
}

/** While the service reads the photo: its preview, a progress bar, and the result's outline. */
export function ReadingView({ photo, headingRef, onCancel }: ReadingViewProps) {
  const headingId = useId();
  return (
    <div className="mt-6 grid gap-6 lg:grid-cols-2">
      <div>
        <h2
          ref={headingRef}
          id={headingId}
          tabIndex={-1}
          className="scroll-mt-24 text-2xl font-black tracking-tight"
        >
          Reading the photo…
        </h2>
        <p className="mt-1 text-sm text-ink-muted">
          Finding the resistor, then its bands and their colors.
        </p>
        <ViewfinderCorners state="searching" size={32} className="mt-5">
          <img
            src={photo.url}
            alt={photoAlt(photo)}
            className="block w-full rounded-xl border border-line"
          />
        </ViewfinderCorners>
        <div
          role="progressbar"
          aria-labelledby={headingId}
          className="mt-5 h-1.5 overflow-hidden rounded-full bg-line"
        >
          <span className="block h-full progress-sweep rounded-full bg-main" />
        </div>
        <Button variant="secondary" className="mt-5" onClick={onCancel}>
          Cancel
        </Button>
      </div>
      <div aria-hidden="true" className="space-y-6">
        <div className="rounded-2xl border border-line bg-surface p-6 shadow-card sm:p-8">
          <Skeleton className="w-24" />
          <Skeleton shape="block" className="mt-4 h-16 w-3/4" />
          <Skeleton className="mt-4 w-1/2" />
          <Skeleton className="mt-8 h-2 w-full" />
        </div>
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          {[0, 1, 2, 3].map((i) => (
            <Skeleton key={i} shape="block" className="h-36" />
          ))}
        </div>
        <Skeleton shape="block" className="h-40" />
      </div>
    </div>
  );
}
