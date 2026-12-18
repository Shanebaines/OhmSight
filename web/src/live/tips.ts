/**
 * Tips for an unstable reading, shown as toasts: "More light" when the
 * picture is dark, "Hold steady" when the value read keeps changing. They
 * are spaced out, so the user is helped rather than nagged.
 */

export type TipKind = 'more-light' | 'hold-steady';

export const TIPS: Record<TipKind, { title: string; message: string }> = {
  'more-light': {
    title: 'More light',
    message:
      'The picture is dark. Turn on a lamp or move nearer a window, without glare on the bands.',
  },
  'hold-steady': {
    title: 'Hold steady',
    message:
      'The reading keeps changing. Hold the resistor still, side on, and let the camera focus.',
  },
};

/** Mean brightness below this (0 to 255) is too dark to read colors well. */
export const DARK_LUMA = 60;
/** Frames whose brightness is weighed: about two seconds at 8 a second. */
export const LUMA_FRAMES = 16;
/** Answers looked at for a changing value. */
export const VALUE_FRAMES = 10;
/** Changes of value among them that make a reading unsteady. */
export const UNSTEADY_CHANGES = 4;
/** Least time between two tips, and before the same tip comes again. */
export const TIP_GAP_MS = 8_000;
export const SAME_TIP_GAP_MS = 30_000;

/**
 * Mean brightness of RGBA pixels, 0 to 255, weighted as the eye sees
 * (Rec. 709 luma).
 */
export function meanLuma(rgba: ArrayLike<number>): number {
  let sum = 0;
  let count = 0;
  for (let i = 0; i + 2 < rgba.length; i += 4) {
    sum += 0.2126 * rgba[i]! + 0.7152 * rgba[i + 1]! + 0.0722 * rgba[i + 2]!;
    count += 1;
  }
  return count === 0 ? 0 : sum / count;
}

function median(values: readonly number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1
    ? sorted[mid]!
    : (sorted[mid - 1]! + sorted[mid]!) / 2;
}

/** Whether the last frames are dark: their median brightness is low. */
export function isDark(lumas: readonly number[]): boolean {
  const recent = lumas.slice(-LUMA_FRAMES);
  return recent.length >= LUMA_FRAMES / 2 && median(recent) < DARK_LUMA;
}

/**
 * Whether the value read keeps changing: in the last answers, which mostly
 * read a value, it changed at least UNSTEADY_CHANGES times. With no
 * resistor in view (no values), the reading is not unsteady, just empty.
 */
export function isUnsteady(values: readonly (string | null)[]): boolean {
  const recent = values.slice(-VALUE_FRAMES);
  const read = recent.filter((value) => value !== null).length;
  if (read < recent.length / 2 || recent.length < VALUE_FRAMES / 2) {
    return false;
  }
  let changes = 0;
  for (let i = 1; i < recent.length; i++) {
    if (recent[i] !== recent[i - 1]) changes += 1;
  }
  return changes >= UNSTEADY_CHANGES;
}

export interface TipLog {
  /** When each tip was last shown (ms). */
  shown: Partial<Record<TipKind, number>>;
  /** When any tip was last shown. */
  last: number;
}

export const NO_TIPS: TipLog = { shown: {}, last: Number.NEGATIVE_INFINITY };

/** The tip to show now, if any; light first, as it is often the cause. */
export function nextTip(
  lumas: readonly number[],
  values: readonly (string | null)[],
  log: TipLog,
  now: number,
): TipKind | null {
  if (now - log.last < TIP_GAP_MS) return null;
  const ready = (kind: TipKind) =>
    now - (log.shown[kind] ?? Number.NEGATIVE_INFINITY) >= SAME_TIP_GAP_MS;
  if (isDark(lumas) && ready('more-light')) return 'more-light';
  if (isUnsteady(values) && ready('hold-steady')) return 'hold-steady';
  return null;
}

export function logTip(log: TipLog, kind: TipKind, now: number): TipLog {
  return { shown: { ...log.shown, [kind]: now }, last: now };
}
