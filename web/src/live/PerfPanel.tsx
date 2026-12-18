import { useEffect, useState } from 'react';

import type { PerfStats } from './session.ts';

/** How often the figures are refreshed (ms). */
const REFRESH_MS = 500;

/**
 * Round trip and the service's frame rate, refreshed twice a second while
 * shown. Off by default: it is for checking how the stream keeps up.
 */
export function PerfPanel({
  stats,
  fps,
}: {
  /** Reads the session's current figures. */
  stats: () => PerfStats;
  /** Frames a second the page sends. */
  fps: number;
}) {
  const [shown, setShown] = useState<PerfStats>(stats);
  useEffect(() => {
    const timer = window.setInterval(() => setShown(stats()), REFRESH_MS);
    return () => window.clearInterval(timer);
  }, [stats]);

  return (
    <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5 text-sm">
      <dt className="label-mono text-ink-muted">Round trip</dt>
      <dd className="font-mono">
        {shown.roundTripMs === null
          ? 'waiting for answers'
          : `${Math.round(shown.roundTripMs)} ms`}
      </dd>
      <dt className="label-mono text-ink-muted">Service</dt>
      <dd className="font-mono">
        {shown.serviceFps === null
          ? 'measuring'
          : `${shown.serviceFps.toFixed(1)} frames/s`}
      </dd>
      <dt className="label-mono text-ink-muted">Sending</dt>
      <dd className="font-mono">up to {fps} frames/s</dd>
      <dd className="col-span-2 mt-1 text-xs text-ink-muted">
        Round trip: from sending a frame to its answer, the median of the last
        10. Service: frames it read a second, over the last 3 seconds; it skips
        frames it cannot keep up with.
      </dd>
    </dl>
  );
}
