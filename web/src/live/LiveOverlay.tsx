import { useEffect, useRef, useState } from 'react';

import type { Box, StreamResult } from '../api/types.ts';
import {
  canvasMeasure,
  drawOverlay,
  layoutOverlay,
  type Size,
} from './overlay.ts';
import { overlayPalette } from './palette.ts';
import { sceneOf } from './scene.ts';
import { useOverlayTheme } from './useOverlayTheme.ts';

export interface LiveOverlayProps {
  /** The answer to draw; null draws nothing. */
  result: StreamResult | null;
  box: Box | null;
  readout: string | null;
  status: string | null;
  locked: boolean;
  mirror: boolean;
  /** A frozen frame to draw under the overlay (a locked reading). */
  still: ImageBitmap | null;
}

/**
 * The canvas over the camera view. It is drawn at the screen's pixel
 * density, follows its own size, and redraws when the answer, the box or
 * the theme changes. It is decoration for sighted users: the readout beside
 * it says the same in text.
 */
export function LiveOverlay({
  result,
  box,
  readout,
  status,
  locked,
  mirror,
  still,
}: LiveOverlayProps) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState<Size | null>(null);
  const theme = useOverlayTheme();

  useEffect(() => {
    const element = canvas.current;
    if (element === null || typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(([entry]) => {
      if (entry === undefined) return;
      const { width, height } = entry.contentRect;
      setSize({ width, height });
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const element = canvas.current;
    if (element === null || size === null || size.width === 0) return;
    const ratio = window.devicePixelRatio || 1;
    element.width = Math.round(size.width * ratio);
    element.height = Math.round(size.height * ratio);
    const ctx = element.getContext('2d');
    if (ctx === null) return;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, size.width, size.height);
    if (still !== null) {
      ctx.save();
      if (mirror) {
        ctx.translate(size.width, 0);
        ctx.scale(-1, 1);
      }
      ctx.drawImage(still, 0, 0, size.width, size.height);
      ctx.restore();
    }
    if (result === null) return;
    const layout = layoutOverlay(
      sceneOf(result, { view: size, mirror, box, readout, status, locked }),
      canvasMeasure(ctx),
    );
    drawOverlay(ctx, layout, overlayPalette(theme));
  }, [size, result, box, readout, status, locked, mirror, still, theme]);

  return (
    <canvas
      ref={canvas}
      aria-hidden="true"
      className="pointer-events-none absolute inset-0 size-full"
    />
  );
}
