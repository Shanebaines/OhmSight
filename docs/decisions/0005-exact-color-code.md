# 0005: Exact, strict resistor color code

- Date: 2026-12-13
- Status: accepted

## What

`ohmsight/decode/` turns band colors into a value and back, using only the
standard library:

- `colors.py`: the 12 colors, the four roles (digit, multiplier, tolerance,
  tempco), each role's value map and its valid colors. Values are the ones
  in the brief (CLAUDE.md).
- `value.py`: `bands_to_value` for 3 to 6 bands and its exact inverse
  `values_to_bands`.
- `formatting.py`: `format_resistance` (`"4.7 kΩ"`) and `format_tolerance`
  (`"±5%"`).

Rules:

- **Exact numbers.** Digits form an int and the multiplier is a power of ten
  stored as a `Decimal`. Tolerances are `Decimal` percent; tempcos are int
  ppm/K. Floats are refused with a `TypeError`.
- **Strict bands.** Any color outside its role raises `InvalidBandsError`
  (a `ValueError`), naming the band, its role and the allowed colors. A
  black first digit is refused too: no value starts with 0.
- **Formatting keeps every significant digit** and drops trailing zeros. The
  ohm character is Greek capital omega (U+03A9).

## Why

- `4.7` cannot be stored exactly as a float, so float values do not compare
  equal reliably. The decoder's E-series prior will look values up by
  equality, so it needs exact values.
- IEC 60062 never starts a value with 0. Refusing black there makes each
  band sequence map to one value and back (a property test checks this).
  `4-band/4-band.json` labels the 1 Ω resistor `black brown black gold`,
  but its photo (`4-band/4B-1R-T5/4B-1R-T5-1.jpg`) shows
  `brown black gold gold`. So the label is a mistake, not a real exception.
- Rounding the display to fewer digits could turn 999.5 Ω into "1000 Ω".
  Band values have at most three significant digits, so no rounding is
  needed.
- Unicode treats the OHM SIGN (U+2126) as a legacy duplicate of U+03A9.

## Where the brief and IEC 60062 differ

The brief gives grey ±0.05%. IEC 60062:2016 assigns grey ±0.01% and adds
yellow ±0.02%; ±0.05% for grey was an older, non-standard use
([Electronic color code](https://en.wikipedia.org/wiki/Electronic_color_code)).
The code follows the brief. Changing it means editing `TOLERANCE` in
`colors.py` and the `TOLERANCES` table in `tests/decode/test_value.py`.

## Alternatives rejected

- **Floats with `math.isclose`**: comparisons depend on a tolerance you have
  to choose, and printed values can show rounding noise.
- **`fractions.Fraction`**: also exact, but every value here is a decimal,
  and a `Decimal` prints the way the value is written.
- **Accepting a black first digit**: two sequences would then give the same
  value (`black brown black` and `brown black gold` are both 1 Ω). The
  inverse would no longer be unique.
- **A dict instead of `ResistorValue`**: a NamedTuple unpacks like the
  `(ohms, tolerance, tempco)` tuple and also has named fields.

## Consequences

- Callers pass `Decimal("4.7")` or an int, never `4.7`.
- The decoder can catch `InvalidBandsError` to discard readings that cannot
  be valid, such as a reversed orientation.
- Two labels in `4-band/4-band.json` need checking: the 1 Ω row (see Why),
  and the 23 Ω row (`red orange black gold`), whose photo
  (`4-band/4B-23R-T5/4B-23R-T5-1.jpg`) appears to show `red red black gold`,
  22 Ω. Corrections go in the working copies under `data/`, never in the
  original folder.
