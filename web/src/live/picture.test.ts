/** The live camera's picture: full size, lossless, under the upload limit. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { MAX_UPLOAD_MB } from '../scan/checks.ts';
import {
  PICTURE_MAX_SIDE,
  PICTURE_SMALLER_SIDE,
  pictureBlob,
} from './picture.ts';

const MB = 1024 * 1024;

interface Drawing {
  canvas: { width: number; height: number };
  args: unknown[];
}

let drawings: Drawing[];
/** Whether the browser can draw at all: some cannot. */
let canDraw: boolean;
/** Sizes in bytes of the blobs toBlob makes, in turn. */
let blobSizes: number[];
let blobTypes: (string | undefined)[];

beforeEach(() => {
  drawings = [];
  blobSizes = [];
  blobTypes = [];
  canDraw = true;
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(
    function (this: HTMLCanvasElement) {
      if (!canDraw) return null;
      const canvas = { width: this.width, height: this.height };
      return {
        drawImage: (...args: unknown[]) => drawings.push({ canvas, args }),
      } as unknown as CanvasRenderingContext2D;
    },
  );
  vi.spyOn(HTMLCanvasElement.prototype, 'toBlob').mockImplementation(
    (callback: BlobCallback, type?: string) => {
      blobTypes.push(type);
      const size = blobSizes.shift() ?? 1000;
      callback(new Blob([new Uint8Array(size)], { type }));
    },
  );
});

afterEach(() => {
  vi.restoreAllMocks();
});

function bitmap(width: number, height: number): ImageBitmap {
  return { width, height } as unknown as ImageBitmap;
}

describe('pictureBlob', () => {
  it("keeps a webcam's 1280 × 720 frame at its own size, as a PNG", async () => {
    const still = bitmap(1280, 720);

    const blob = await pictureBlob(still);

    expect(blob?.type).toBe('image/png');
    expect(drawings).toHaveLength(1);
    expect(drawings[0]!.canvas).toEqual({ width: 1280, height: 720 });
    expect(drawings[0]!.args).toEqual([still, 0, 0, 1280, 720]);
  });

  it(`shrinks a larger frame to ${PICTURE_MAX_SIDE} on its longest side`, async () => {
    await pictureBlob(bitmap(3840, 2160));
    expect(drawings[0]!.canvas).toEqual({ width: 1920, height: 1080 });
  });

  it("reads a video's size from the frame it shows", async () => {
    const video = document.createElement('video');
    Object.defineProperty(video, 'videoWidth', { value: 640 });
    Object.defineProperty(video, 'videoHeight', { value: 480 });

    await pictureBlob(video);

    expect(drawings[0]!.args).toEqual([video, 0, 0, 640, 480]);
  });

  it(`makes it again at ${PICTURE_SMALLER_SIDE} when the PNG is over ${MAX_UPLOAD_MB} MB`, async () => {
    blobSizes = [MAX_UPLOAD_MB * MB + 1, 3 * MB];

    const blob = await pictureBlob(bitmap(1920, 1080));

    expect(blob?.size).toBe(3 * MB);
    expect(blobTypes).toEqual(['image/png', 'image/png']);
    expect(drawings.map((d) => d.canvas)).toEqual([
      { width: 1920, height: 1080 },
      { width: 1280, height: 720 },
    ]);
  });

  it('keeps a PNG of exactly the limit', async () => {
    blobSizes = [MAX_UPLOAD_MB * MB];
    const blob = await pictureBlob(bitmap(1920, 1080));
    expect(blob?.size).toBe(MAX_UPLOAD_MB * MB);
    expect(drawings).toHaveLength(1);
  });

  it('gives null for a frame with no size, or where the browser cannot draw', async () => {
    expect(await pictureBlob(bitmap(0, 0))).toBeNull();

    canDraw = false;
    expect(await pictureBlob(bitmap(1280, 720))).toBeNull();
  });
});
