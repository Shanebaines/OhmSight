/**
 * "Capture snapshot": the picture the camera took, at its full size, with
 * the reading drawn on it, saved as a PNG to the user's downloads. This is
 * the only way a frame is saved, and only when the user asks for it.
 *
 * The snapshot is the frame as the camera saw it and as it was read: never
 * mirrored, even when the view on screen is.
 */
import type { PredictResponse } from '../api/types.ts';
import { canvasMeasure, drawOverlay, layoutOverlay } from './overlay.ts';
import type { OverlayPalette } from './palette.ts';
import { sceneOf } from './scene.ts';

/** The overlay is laid out for a view this wide, then scaled to the frame. */
const LAYOUT_WIDTH = 960;

function pad(n: number): string {
  return String(n).padStart(2, '0');
}

/** A file name such as ohmsight-snapshot-20261218-140312.png, in local time. */
export function snapshotName(at: Date = new Date()): string {
  const date = `${at.getFullYear()}${pad(at.getMonth() + 1)}${pad(at.getDate())}`;
  const time = `${pad(at.getHours())}${pad(at.getMinutes())}${pad(at.getSeconds())}`;
  return `ohmsight-snapshot-${date}-${time}.png`;
}

/**
 * The PNG: the frame, then the overlay at a size that reads on it. `result`
 * is the answer for the picture; its coordinates are mapped from the size it
 * was read at to the frame's.
 */
export async function snapshotBlob(
  still: ImageBitmap,
  result: PredictResponse,
  readout: string | null,
  status: string | null,
  palette: OverlayPalette,
): Promise<Blob | null> {
  const canvas = document.createElement('canvas');
  canvas.width = still.width;
  canvas.height = still.height;
  const ctx = canvas.getContext('2d');
  if (ctx === null) return null;
  ctx.drawImage(still, 0, 0);
  const scale = Math.max(1, still.width / LAYOUT_WIDTH);
  ctx.scale(scale, scale);
  const layout = layoutOverlay(
    sceneOf(result, {
      view: { width: still.width / scale, height: still.height / scale },
      mirror: false,
      box: result.resistor?.box ?? null,
      readout,
      status,
      locked: false,
    }),
    canvasMeasure(ctx),
  );
  drawOverlay(ctx, layout, palette);
  return new Promise((resolve) => canvas.toBlob(resolve, 'image/png'));
}

/** Save a blob to the user's downloads under a name. */
export function download(blob: Blob, name: string): void {
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = name;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
