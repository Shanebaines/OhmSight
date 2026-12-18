/**
 * The live overlay, drawn on a canvas over the camera view: copper corners
 * around the resistor, a chip for each band with a leader line to it, and
 * the readout in a corner. The snapshot draws the same scene on the frame.
 *
 * Layout and drawing are apart: layoutOverlay works out where everything
 * goes (and can be tested with a fake text measure); drawOverlay paints it.
 * Coordinates come in the frame's pixels (the answer's image size) and go
 * out in the view's pixels, mirrored if the view is.
 */
import type { Box, Color } from '../api/types.ts';
import { BAND_COLORS } from '../design/resistorColors.ts';
import type { OverlayPalette } from './palette.ts';

export interface Size {
  width: number;
  height: number;
}

export interface Rect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface OverlayBand {
  /** The band's center, in frame pixels. */
  x: number;
  y: number;
  /** null when no color was read for the band. */
  color: Color | null;
  /**
   * Its place in reading order, from 1; 'left-out' if the decoder left it
   * out as a likely false detection; null when nothing was decoded.
   */
  position: number | 'left-out' | null;
}

export interface OverlayInput {
  /** The frame the answer is about (the answer's image size). */
  frame: Size;
  /** The canvas, in CSS pixels. */
  view: Size;
  mirror: boolean;
  /** The steadied box to draw, in frame pixels; null draws no corners. */
  box: Box | null;
  /** The box this answer detected: the bands sit relative to it. */
  detected: Box | null;
  bands: readonly OverlayBand[];
  /** The readout in the corner, such as "4.7 kΩ ±5%"; null for none. */
  readout: string | null;
  /** A line under the readout, such as "Locked" or "4 of 8 in a row". */
  status: string | null;
  locked: boolean;
}

export interface ChipLayout extends Rect {
  text: string;
  /** A flat color, or null for a band whose color was not read. */
  swatch: string | null;
  /** The leader line, from the band to the chip. */
  line: readonly { x: number; y: number }[];
}

export interface OverlayLayout {
  corners: Rect | null;
  chips: ChipLayout[];
  readout:
    (Rect & { text: string; status: string | null; locked: boolean }) | null;
}

/** Measure a text's width in CSS pixels, in a font. */
export type Measure = (text: string, font: string) => number;

export const CHIP_FONT = '500 12px "DM Mono", ui-monospace, monospace';
export const READOUT_FONT = '500 20px "DM Mono", ui-monospace, monospace';
export const STATUS_FONT = '500 11px "DM Mono", ui-monospace, monospace';

const MARGIN = 8;
const CHIP_HEIGHT = 26;
const CHIP_GAP = 6;
const CHIP_PAD = 8;
const SWATCH = 10;
/** How far the chips sit from the box. */
const CHIP_OFFSET = 30;
/** How far the corners stand off the box; they close in when locked. */
const CORNER_GAP = 8;
/** The padlock before a locked readout's status, and its gap. */
const LOCK_WIDTH = 13;

/**
 * A flat color for a swatch. Gold and silver are gradients on the page;
 * the canvas takes their middle stop.
 */
export function flatSwatch(swatch: string): string {
  if (swatch.startsWith('#')) return swatch;
  const stops = swatch.match(/#[0-9a-f]{6}/gi) ?? [];
  return stops[Math.floor(stops.length / 2)] ?? '#808080';
}

function chipText(band: OverlayBand): string {
  const name = band.color === null ? 'No color' : BAND_COLORS[band.color].name;
  if (band.position === 'left-out') return `${name} (left out)`;
  return band.position === null ? name : `${band.position} ${name}`;
}

function overlaps(a: Rect, b: Rect): boolean {
  return (
    a.x < b.x + b.width &&
    b.x < a.x + a.width &&
    a.y < b.y + b.height &&
    b.y < a.y + a.height
  );
}

function clamp(value: number, low: number, high: number): number {
  return Math.min(Math.max(value, low), Math.max(low, high));
}

export function layoutOverlay(
  input: OverlayInput,
  measure: Measure,
): OverlayLayout {
  const { frame, view, mirror } = input;
  const sx = view.width / frame.width;
  const sy = view.height / frame.height;
  const toX = (x: number) => (mirror ? view.width - x * sx : x * sx);
  const toY = (y: number) => y * sy;

  let corners: Rect | null = null;
  let boxRect: Rect | null = null;
  if (input.box !== null) {
    const a = toX(input.box.left);
    const b = toX(input.box.right);
    boxRect = {
      x: Math.min(a, b),
      y: toY(input.box.top),
      width: Math.abs(b - a),
      height: toY(input.box.bottom) - toY(input.box.top),
    };
    const gap = input.locked ? 0 : CORNER_GAP;
    corners = {
      x: boxRect.x - gap,
      y: boxRect.y - gap,
      width: boxRect.width + 2 * gap,
      height: boxRect.height + 2 * gap,
    };
  }

  // The bands move with the steadied box, so they stay on it.
  let dx = 0;
  let dy = 0;
  if (input.box !== null && input.detected !== null) {
    dx =
      (input.box.left +
        input.box.right -
        input.detected.left -
        input.detected.right) /
      2;
    dy =
      (input.box.top +
        input.box.bottom -
        input.detected.top -
        input.detected.bottom) /
      2;
  }
  const anchors = input.bands
    .map((band) => ({
      band,
      x: toX(band.x + dx),
      y: toY(band.y + dy),
    }))
    // Left to right on screen, so no two leader lines cross.
    .sort((a, b) => a.x - b.x);

  const chips: ChipLayout[] = [];
  if (boxRect !== null && anchors.length > 0) {
    const sized = anchors.map((anchor) => {
      const text = chipText(anchor.band);
      return {
        anchor,
        text,
        width: CHIP_PAD + SWATCH + 6 + measure(text, CHIP_FONT) + CHIP_PAD,
      };
    });
    const total =
      sized.reduce((sum, chip) => sum + chip.width, 0) +
      CHIP_GAP * (sized.length - 1);
    const below = boxRect.y + boxRect.height + CHIP_OFFSET;
    const fitsBelow = below + CHIP_HEIGHT <= view.height - MARGIN;
    const top = fitsBelow
      ? below
      : clamp(
          boxRect.y - CHIP_OFFSET - CHIP_HEIGHT,
          MARGIN,
          view.height - MARGIN - CHIP_HEIGHT,
        );
    const elbowY = fitsBelow ? top - 12 : top + CHIP_HEIGHT + 12;
    const centerX = boxRect.x + boxRect.width / 2;
    let x = clamp(centerX - total / 2, MARGIN, view.width - MARGIN - total);
    for (const chip of sized) {
      const chipCenter = x + chip.width / 2;
      const end = fitsBelow ? top : top + CHIP_HEIGHT;
      chips.push({
        x,
        y: top,
        width: chip.width,
        height: CHIP_HEIGHT,
        text: chip.text,
        swatch:
          chip.anchor.band.color === null
            ? null
            : flatSwatch(BAND_COLORS[chip.anchor.band.color].swatch),
        line: [
          { x: chip.anchor.x, y: chip.anchor.y },
          { x: chip.anchor.x, y: elbowY },
          { x: chipCenter, y: end },
        ],
      });
      x += chip.width + CHIP_GAP;
    }
  }

  let readout: OverlayLayout['readout'] = null;
  if (input.readout !== null) {
    const status = input.status?.toUpperCase() ?? null;
    const lockWidth = input.locked ? LOCK_WIDTH : 0;
    const width =
      Math.max(
        measure(input.readout, READOUT_FONT),
        status === null ? 0 : lockWidth + measure(status, STATUS_FONT),
      ) + 28;
    const height = status === null ? 40 : 56;
    let rect: Rect = { x: MARGIN + 4, y: MARGIN + 4, width, height };
    // Out of the resistor's way: to the bottom corner if it covers the box.
    if (boxRect !== null && overlaps(rect, boxRect)) {
      rect = { ...rect, y: view.height - MARGIN - 4 - height };
    }
    readout = { ...rect, text: input.readout, status, locked: input.locked };
  }

  return { corners, chips, readout };
}

// ---- Drawing ----------------------------------------------------------------

function roundRect(
  ctx: CanvasRenderingContext2D,
  rect: Rect,
  radius: number,
): void {
  ctx.beginPath();
  ctx.roundRect(rect.x, rect.y, rect.width, rect.height, radius);
}

/** Copper brackets at the four corners of a rectangle, as ViewfinderCorners draws them. */
export function drawCorners(
  ctx: CanvasRenderingContext2D,
  rect: Rect,
  color: string,
  thickness = 3,
): void {
  const arm = clamp(Math.min(rect.width, rect.height) * 0.3, 8, 24);
  const { x, y, width: w, height: h } = rect;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = thickness;
  ctx.lineCap = 'square';
  ctx.beginPath();
  for (const [cx, cy, sx, sy] of [
    [x, y, 1, 1],
    [x + w, y, -1, 1],
    [x + w, y + h, -1, -1],
    [x, y + h, 1, -1],
  ] as const) {
    ctx.moveTo(cx, cy + sy * arm);
    ctx.lineTo(cx, cy);
    ctx.lineTo(cx + sx * arm, cy);
  }
  ctx.stroke();
  ctx.restore();
}

/** A small padlock, for the locked readout (the word "Locked" is beside it). */
function drawLock(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  color: string,
): void {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.arc(x + 4, y + 4, 2.5, Math.PI, 0);
  ctx.lineTo(x + 6.5, y + 6);
  ctx.moveTo(x + 1.5, y + 6);
  ctx.lineTo(x + 1.5, y + 4);
  ctx.stroke();
  ctx.fillRect(x, y + 6, 8, 6);
  ctx.restore();
}

export function drawOverlay(
  ctx: CanvasRenderingContext2D,
  layout: OverlayLayout,
  palette: OverlayPalette,
): void {
  ctx.save();
  ctx.textBaseline = 'middle';

  for (const chip of layout.chips) {
    // A halo in the surface color keeps the line visible on any picture.
    for (const [width, color] of [
      [4, palette.surface],
      [1.5, palette.accentInk],
    ] as const) {
      ctx.beginPath();
      chip.line.forEach((point, i) =>
        i === 0 ? ctx.moveTo(point.x, point.y) : ctx.lineTo(point.x, point.y),
      );
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.lineJoin = 'round';
      ctx.stroke();
    }
    const [start] = chip.line;
    if (start !== undefined) {
      ctx.beginPath();
      ctx.arc(start.x, start.y, 3.5, 0, Math.PI * 2);
      ctx.fillStyle = palette.surface;
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = palette.accentInk;
      ctx.stroke();
    }
  }

  if (layout.corners !== null) {
    drawCorners(ctx, layout.corners, palette.accent);
  }

  ctx.font = CHIP_FONT;
  for (const chip of layout.chips) {
    roundRect(ctx, chip, 8);
    ctx.fillStyle = palette.surface;
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.strokeStyle = palette.lineStrong;
    ctx.stroke();
    const cy = chip.y + chip.height / 2;
    ctx.beginPath();
    ctx.arc(chip.x + CHIP_PAD + SWATCH / 2, cy, SWATCH / 2, 0, Math.PI * 2);
    if (chip.swatch !== null) {
      ctx.fillStyle = chip.swatch;
      ctx.fill();
    }
    ctx.strokeStyle = palette.lineStrong;
    ctx.stroke();
    ctx.fillStyle = palette.ink;
    ctx.fillText(chip.text, chip.x + CHIP_PAD + SWATCH + 6, cy + 0.5);
  }

  const { readout } = layout;
  if (readout !== null) {
    roundRect(ctx, readout, 12);
    ctx.globalAlpha = 0.94;
    ctx.fillStyle = palette.surface;
    ctx.fill();
    ctx.globalAlpha = 1;
    ctx.lineWidth = 1;
    ctx.strokeStyle = palette.lineStrong;
    ctx.stroke();
    ctx.fillStyle = palette.ink;
    ctx.font = READOUT_FONT;
    ctx.fillText(readout.text, readout.x + 14, readout.y + 21);
    if (readout.status !== null) {
      ctx.font = STATUS_FONT;
      ctx.fillStyle = palette.inkMuted;
      if (readout.locked) {
        drawLock(ctx, readout.x + 14, readout.y + 38, palette.ink);
      }
      ctx.fillText(
        readout.status,
        readout.x + 14 + (readout.locked ? LOCK_WIDTH : 0),
        readout.y + 44,
      );
    }
  }
  ctx.restore();
}

/** Measure with a canvas context, keeping its font as it was. */
export function canvasMeasure(ctx: CanvasRenderingContext2D): Measure {
  return (text, font) => {
    const before = ctx.font;
    ctx.font = font;
    const width = ctx.measureText(text).width;
    ctx.font = before;
    return width;
  };
}
