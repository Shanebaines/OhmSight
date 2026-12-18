/**
 * Geometry of a reading, from the service's answer: where the resistor's
 * box sits in the photo, and how to turn the resistor level so its bands
 * read left to right (the close-up with leader lines).
 *
 * Coordinates are pixels of the photo as the service read it (answer.image),
 * y pointing down. rotation_degrees is the direction of the resistor's long
 * axis, clockwise from the x axis.
 */
import type { Box, ImageSize, PredictResponse } from '../api/types.ts';

export interface Point {
  x: number;
  y: number;
}

/** A box as percentages of the photo's size, for CSS left, top, width and height. */
export interface BoxPercent {
  left: number;
  top: number;
  width: number;
  height: number;
}

export function boxPercent(box: Box, image: ImageSize): BoxPercent {
  return {
    left: (box.left / image.width) * 100,
    top: (box.top / image.height) * 100,
    width: ((box.right - box.left) / image.width) * 100,
    height: ((box.bottom - box.top) / image.height) * 100,
  };
}

/** A band in the level view: its index in answer.bands and its center. */
export interface LevelBand {
  index: number;
  x: number;
  y: number;
}

/** The resistor turned level: a crop of the photo, and its bands in it. */
export interface LevelView {
  /** The crop's center, in the photo. */
  center: Point;
  /** The crop's size, in photo pixels. */
  width: number;
  height: number;
  /** Degrees to turn the photo, clockwise, so the bands read left to right. */
  turn: number;
  /** The bands' centers in the crop, left to right: in reading order. */
  bands: LevelBand[];
}

/** Room left around the bands, as a share of their spread. */
const ALONG_MARGIN = 0.12;
const ACROSS_MARGIN = 0.3;

/**
 * The level view of a reading; null without a resistor or its direction.
 *
 * The crop holds the detector's box and every band corner, plus a margin.
 * A reading the decoder made from the last band (orientation "reversed")
 * is turned half a turn more, so the bands always read left to right.
 */
export function levelView(answer: PredictResponse): LevelView | null {
  const resistor = answer.resistor;
  if (resistor === null || resistor.rotation_degrees === null) return null;
  const theta = (resistor.rotation_degrees * Math.PI) / 180;
  const along = { x: Math.cos(theta), y: Math.sin(theta) };
  const across = { x: -along.y, y: along.x };
  const { left, top, right, bottom } = resistor.box;
  const middle = { x: (left + right) / 2, y: (top + bottom) / 2 };
  const project = (p: Point, axis: Point) =>
    (p.x - middle.x) * axis.x + (p.y - middle.y) * axis.y;

  // The box's reach along the axis, then the band corners'.
  const halfLength =
    ((right - left) * Math.abs(along.x) + (bottom - top) * Math.abs(along.y)) /
    2;
  const halfWidth =
    ((right - left) * Math.abs(across.x) +
      (bottom - top) * Math.abs(across.y)) /
    2;
  const corners = answer.bands.flatMap((band) => band.corners);
  let [alongLow, alongHigh] = [-halfLength, halfLength];
  let [acrossLow, acrossHigh] = [-halfWidth, halfWidth];
  if (corners.length > 0) {
    const a = corners.map((c) => project(c, along));
    const b = corners.map((c) => project(c, across));
    const spreadA = Math.max(...a) - Math.min(...a);
    const spreadB = Math.max(...b) - Math.min(...b);
    alongLow = Math.min(alongLow, Math.min(...a) - spreadA * ALONG_MARGIN);
    alongHigh = Math.max(alongHigh, Math.max(...a) + spreadA * ALONG_MARGIN);
    // Across, the bands span the body: keep to them, not the whole box.
    acrossLow = Math.min(...b) - spreadB * ACROSS_MARGIN;
    acrossHigh = Math.max(...b) + spreadB * ACROSS_MARGIN;
  }
  const width = alongHigh - alongLow;
  const height = acrossHigh - acrossLow;
  const midAlong = (alongLow + alongHigh) / 2;
  const midAcross = (acrossLow + acrossHigh) / 2;
  const reversed = answer.value?.orientation === 'reversed';

  const bands = answer.bands
    .map((band, index) => {
      const x = project(band.center, along) - alongLow;
      const y = project(band.center, across) - acrossLow;
      return reversed
        ? { index, x: width - x, y: height - y }
        : { index, x, y };
    })
    .sort((p, q) => p.x - q.x);

  return {
    center: {
      x: middle.x + along.x * midAlong + across.x * midAcross,
      y: middle.y + along.y * midAlong + across.y * midAcross,
    },
    width,
    height,
    turn: -resistor.rotation_degrees + (reversed ? 180 : 0),
    bands,
  };
}

/** How the resistor lies in the photo, in words: "level", or turned so many degrees. */
export function tiltText(rotationDegrees: number): string {
  const degrees = Math.round(Math.abs(rotationDegrees));
  if (degrees < 3) return 'Level';
  if (degrees > 87) return 'Upright';
  return `Turned ${degrees}° ${rotationDegrees < 0 ? 'counterclockwise' : 'clockwise'} from level`;
}
