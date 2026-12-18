import { useEffect, useState } from 'react';

import type { ImageSize } from '../api/types.ts';
import type { LevelView } from './geometry.ts';

/** The widest close-up drawn, in pixels: enough for a sharp picture. */
const MAX_WIDTH = 1200;

/**
 * Draw the resistor turned level (levelView) from the photo, in the
 * browser, and return it as an object URL; null until it is drawn, or where
 * the browser cannot draw (tests).
 */
export function useLevelCrop(
  photoUrl: string,
  image: ImageSize,
  view: LevelView,
): string | null {
  const [crop, setCrop] = useState<string | null>(null);

  useEffect(() => {
    const picture = new Image();
    if (typeof picture.decode !== 'function') return undefined;
    let cancelled = false;
    let made: string | null = null;
    picture.src = photoUrl;
    picture
      .decode()
      .then(() => {
        if (cancelled) return;
        const scale = Math.min(1, MAX_WIDTH / view.width);
        const canvas = document.createElement('canvas');
        canvas.width = Math.max(1, Math.round(view.width * scale));
        canvas.height = Math.max(1, Math.round(view.height * scale));
        const context = canvas.getContext('2d');
        if (context === null) return;
        context.scale(scale, scale);
        context.translate(view.width / 2, view.height / 2);
        context.rotate((view.turn * Math.PI) / 180);
        context.translate(-view.center.x, -view.center.y);
        // In the service's pixels, whatever size the browser decoded.
        context.drawImage(picture, 0, 0, image.width, image.height);
        canvas.toBlob(
          (blob) => {
            if (cancelled || blob === null) return;
            made = URL.createObjectURL(blob);
            setCrop(made);
          },
          // PNG keeps the corners outside the photo clear, not black.
          'image/png',
        );
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
      if (made !== null) URL.revokeObjectURL(made);
    };
  }, [photoUrl, image.width, image.height, view]);

  return crop;
}
