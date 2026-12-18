import { useId } from 'react';

import type { PredictResponse, Value } from '../api/types.ts';
import { Card } from '../components/Card.tsx';
import { Chip } from '../components/Chip.tsx';
import type { LevelView } from './geometry.ts';
import { useLevelCrop } from './useLevelCrop.ts';
import type { Photo } from './useScan.ts';

interface ResistorCloseUpProps {
  photo: Photo;
  answer: PredictResponse;
  value: Value;
  view: LevelView;
}

/**
 * The resistor cropped and turned level, its bands reading left to right,
 * with a leader line from each band down to its chip.
 */
export function ResistorCloseUp({
  photo,
  answer,
  value,
  view,
}: ResistorCloseUpProps) {
  const crop = useLevelCrop(photo.url, answer.image, view);
  const descriptionId = useId();
  const { width, height } = view;
  const count = view.bands.length;
  // The room for the leader lines, and the dot on each band, in crop pixels.
  const lead = Math.max(width * 0.1, height * 0.35);
  const dot = Math.max(width, height) * 0.011;
  const position = new Map(value.steps.map((step, i) => [step.band, i + 1]));

  return (
    <Card
      eyebrow="Close-up"
      title="The bands, left to right"
      description="The resistor cropped and turned level, so its bands read in order."
    >
      <figure>
        <svg
          viewBox={`0 0 ${width} ${height + lead}`}
          role="img"
          aria-labelledby={descriptionId}
          className="block w-full overflow-visible"
        >
          <title id={descriptionId}>
            The resistor turned level, with a line from each band to its color
            below.
          </title>
          {/* Shows while the crop is drawn, then wherever the turned crop
              runs past the photo's edge. */}
          <rect width={width} height={height} className="fill-line" />
          {crop !== null && (
            <image
              href={crop}
              width={width}
              height={height}
              preserveAspectRatio="none"
            />
          )}
          <rect
            width={width}
            height={height}
            fill="none"
            strokeWidth={1}
            vectorEffect="non-scaling-stroke"
            className="stroke-line-strong"
          />
          {view.bands.map((band, i) => {
            const chipX = ((i + 0.5) / count) * width;
            const path = `M ${band.x} ${band.y} V ${height + lead * 0.4} L ${chipX} ${height + lead}`;
            return (
              <g key={band.index} data-band={band.index}>
                <path
                  d={path}
                  fill="none"
                  strokeWidth={4}
                  strokeLinejoin="round"
                  vectorEffect="non-scaling-stroke"
                  className="stroke-surface"
                />
                <path
                  d={path}
                  fill="none"
                  strokeWidth={1.5}
                  strokeLinejoin="round"
                  vectorEffect="non-scaling-stroke"
                  className="stroke-accent-ink"
                />
                <circle
                  cx={band.x}
                  cy={band.y}
                  r={dot}
                  strokeWidth={1.5}
                  vectorEffect="non-scaling-stroke"
                  className="fill-accent-ink stroke-surface"
                />
              </g>
            );
          })}
        </svg>
        <ol
          aria-label="Band colors, left to right"
          className="mt-1 grid gap-1"
          style={{ gridTemplateColumns: `repeat(${count}, minmax(0, 1fr))` }}
        >
          {view.bands.map((band) => {
            const color = answer.bands[band.index]?.color ?? null;
            const place = position.get(band.index);
            return (
              <li key={band.index} className="flex justify-center">
                {color !== null ? (
                  <Chip
                    layout="stack"
                    color={color}
                    detail={place === undefined ? 'left out' : String(place)}
                  />
                ) : (
                  <span className="font-mono text-xs text-ink-muted">
                    not read
                  </span>
                )}
              </li>
            );
          })}
        </ol>
      </figure>
    </Card>
  );
}
