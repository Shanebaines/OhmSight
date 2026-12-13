# 0007: Probabilistic decoder

- Date: 2026-12-13
- Status: accepted

## What

`decode(bands)` in `ohmsight/decode/decoder.py` turns the color
classifier's output into a value. Its input is the detected bands in order,
from either end. Each band is a probability for each of the 12 colors and,
if known, the gap before it. It returns a `DecodeResult`: value, tolerance,
tempco, text, band count, orientation, confidence, up to three
alternatives, an `unsure` flag and one explanation step per band.

How it works:

1. **Band counts**: the number of bands given. If the caller allows it, it
   also tries one fewer, leaving out one band whose best color is below 50%
   (a likely false detection).
2. **Readings**: for each band count, both directions. A reading fixes the
   role of each position (digit, multiplier, tolerance, tempco). Each
   position keeps its 3 most probable colors among those valid for its role.
   A black or metallic first digit is never valid.
3. **Score** of each combination of colors:
   band probabilities x E-series prior (0006) x orientation prior.
   The orientation prior halves the score when the last band is not gold or
   silver. It divides the score by 10 when another gap is clearly (1.5
   times) wider than the gap before the tolerance band.
4. **Result**: combinations that give the same value add up, so a
   palindrome read both ways counts once. The best value's share of the
   total is its confidence. The result is `unsure` when the confidence is
   below 0.7, or when the runner-up scores at least a quarter of the best.
   Ties go to the input order.

Every factor is a named constant in `decoder.py`. They are starting values,
not tuned ones.

## Why

- The classifier will confuse neighbouring colors (brown, red and orange;
  gold and yellow). With probabilities, a close call can be settled by what
  is known about resistors: valid positions, standard values, which end is
  which.
- Confidence and alternatives come with the method. The UI can show them,
  and `unsure` can ask the user for another photo instead of showing a wrong
  value.
- Keeping 3 colors per position bounds the work at 2 x 3^6 = 1,458
  combinations for six bands. The fourth most likely color of a band almost
  never decides the value. A test checks that a decode averages under 5 ms.
- Some resistors read validly both ways. `brown black black red brown`
  (10 kΩ ±1%) reversed is `brown red black black brown` (120 Ω ±1%), and
  both are standard values. Only the gap tells them apart. Without gaps the
  decoder says it is unsure rather than guess.

## Alternatives rejected

- **Hard labels**: take each band's most likely color, then call
  `bands_to_value`. One wrong band gives a wrong value with no warning. If
  the second band of `red red brown gold` (220 Ω) is 55% brown, hard labels
  read 210 Ω, which is not a standard value. They give no confidence, no
  alternatives, and orientation only by a fixed rule. A most likely color
  that is invalid in its position (gold as a digit) is a dead end instead of
  a reason to try the next color.
- **All 12 colors per band**: up to 2 x 12^6 (about 6 million) combinations
  for six bands, for colors that almost never matter.
- **Learning the decoding end to end**: needs far more labelled photos. The
  rules are known exactly, and a learned decoder could not explain its
  answer step by step.

## Consequences

- The decoder trusts the probabilities, so the color classifier should be
  calibrated (for example with temperature scaling on the validation
  split).
- Detection should report the gaps. Without them, 5-band resistors with a
  brown tolerance band are often flagged unsure.
- Tune the constants on the validation split, never on the test split, and
  save the results under `reports/`.
- `eseries.is_standard` and `eseries.prior` were rewritten as set lookups
  (same results, tested by the same tests) so that a decode stays fast.
