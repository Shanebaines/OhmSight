export type ConfidenceLevel = 'High' | 'Medium' | 'Low';

/**
 * A confidence (0 to 1) in words, shown beside the meter so it never
 * depends on the bar alone. The thresholds are for display only; whether a
 * reading is unsure is the decoder's call (value.unsure).
 */
export function confidenceLevel(confidence: number): ConfidenceLevel {
  if (confidence >= 0.8) return 'High';
  if (confidence >= 0.5) return 'Medium';
  return 'Low';
}

/** A confidence as a whole percentage, 0 to 100. */
export function confidencePercent(confidence: number): number {
  return Math.round(Math.min(1, Math.max(0, confidence)) * 100);
}
