/**
 * The picture the live camera reads once the resistor is steadily found:
 * the camera's frame at its own size (at most PICTURE_MAX_SIDE), encoded
 * lossless as PNG, never mirrored.
 *
 * Lossless, because encoding a photo as JPEG again can change what the
 * models read in it, at any quality (reports/encoding_check.md). The stream
 * still sends small JPEGs: it only finds the resistor and shows a preview.
 * Why: docs/decisions/0028-live-picture.md.
 */
import { MAX_UPLOAD_MB } from '../scan/checks.ts';
import { frameSize } from './session.ts';

/** The longest side of the picture: a webcam's 1280 × 720 is sent as it is. */
export const PICTURE_MAX_SIDE = 1920;
/** The longest side when the PNG at full size is over the service's limit. */
export const PICTURE_SMALLER_SIDE = 1280;
/** The picture's name, as the result shows it. */
export const PICTURE_NAME = 'Camera picture';

const LIMIT_BYTES = MAX_UPLOAD_MB * 1024 * 1024;

type Source = ImageBitmap | HTMLVideoElement | HTMLCanvasElement;

function sizeOf(source: Source): { width: number; height: number } {
  return source instanceof HTMLVideoElement
    ? { width: source.videoWidth, height: source.videoHeight }
    : { width: source.width, height: source.height };
}

/** The source drawn on a canvas, scaled down to `maxSide` if larger. */
function drawn(source: Source, maxSide: number): HTMLCanvasElement | null {
  const { width, height } = sizeOf(source);
  if (width === 0 || height === 0) return null;
  const size = frameSize(width, height, maxSide);
  const canvas = document.createElement('canvas');
  canvas.width = size.width;
  canvas.height = size.height;
  const context = canvas.getContext('2d');
  if (context === null) return null;
  // As the camera gives it: the mirror is only the view on screen.
  context.drawImage(source, 0, 0, size.width, size.height);
  return canvas;
}

function png(canvas: HTMLCanvasElement): Promise<Blob | null> {
  return new Promise((resolve) => canvas.toBlob(resolve, 'image/png'));
}

/**
 * The picture as a PNG, or null where the browser cannot draw it. The source
 * is drawn at once, so the caller may let a frame go as soon as this returns.
 * A PNG over the service's upload limit is made again at a smaller size.
 */
export async function pictureBlob(source: Source): Promise<Blob | null> {
  const full = drawn(source, PICTURE_MAX_SIDE);
  if (full === null) return null;
  const blob = await png(full);
  if (blob === null || blob.size <= LIMIT_BYTES) return blob;
  const smaller = drawn(full, PICTURE_SMALLER_SIDE);
  return smaller === null ? null : png(smaller);
}
