/** From an answer (the stream's, or the picture's) to what the overlay draws. */
import type { Box, PredictResponse } from '../api/types.ts';
import type { OverlayBand, OverlayInput, Size } from './overlay.ts';

/** The bands of an answer, each with its place in reading order. */
export function overlayBands(result: PredictResponse): OverlayBand[] {
  const steps = result.value?.steps ?? [];
  return result.bands.map((band, index) => {
    const step = steps.findIndex((s) => s.band === index);
    return {
      x: band.center.x,
      y: band.center.y,
      color: band.color,
      position:
        result.value === null ? null : step >= 0 ? step + 1 : 'left-out',
    };
  });
}

export interface SceneOptions {
  view: Size;
  mirror: boolean;
  /** The box to draw: the steadied one live, the answer's own on a picture. */
  box: Box | null;
  readout: string | null;
  status: string | null;
  locked: boolean;
}

export function sceneOf(
  result: PredictResponse,
  options: SceneOptions,
): OverlayInput {
  return {
    frame: result.image,
    view: options.view,
    mirror: options.mirror,
    box: options.box,
    detected: result.resistor?.box ?? null,
    // Bands without a box to hang from would float: draw them with one.
    bands: options.box === null ? [] : overlayBands(result),
    readout: options.readout,
    status: options.status,
    locked: options.locked,
  };
}
