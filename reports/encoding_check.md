# Encoding check: the same photo, encoded again

Written by `make encoding-check` (scripts/check_encoding.py) on 2026-12-18T06:13:00+00:00 at commit cd0e55e with uncommitted changes; do not edit, run it again.

Each sample photo of the Scan page is decoded, encoded again with Pillow, and read by the app's pipeline. The pixels differ only by what the encoding changes. Models: detector 20261216T171304Z, bands 20261216T174328Z, color 20261216T180645Z.
Why this is checked: [decision 0028](../docs/decisions/0028-live-picture.md).

## seed2029-345.jpg

True value: 5.23 kΩ ±0.5%. The true value was read in 5 of 8 encodings.

| Encoding | Size (KB) | Bands found | Value read | Outcome | True value read |
| --- | --: | --: | --- | --- | --- |
| Original file | 19 | 5 | 5.23 kΩ ±0.5% | read | yes |
| PNG (lossless) | 199 | 5 | 5.23 kΩ ±0.5% | read | yes |
| JPEG, quality 95 | 39 | 4 | 1.3 kΩ ±0.5% | read | no |
| JPEG, quality 90 | 29 | 5 | 5.23 kΩ ±0.5% | read | yes |
| JPEG, quality 85 | 26 | 5 | 5.23 kΩ ±0.5% | read | yes |
| JPEG, quality 80 | 25 | 4 | 1.3 kΩ ±0.5% | read | no |
| JPEG, quality 75 | 19 | 4 | 1.3 kΩ ±0.5% | read | no |
| JPEG, quality 70 | 19 | 5 | 5.23 kΩ ±0.5% | read | yes |

## seed2029-062.jpg

True value: 1.3 kΩ ±0.5%. The true value was read in 0 of 8 encodings.

| Encoding | Size (KB) | Bands found | Value read | Outcome | True value read |
| --- | --: | --: | --- | --- | --- |
| Original file | 9 | 4 | 13 Ω ±1% | low confidence | no |
| PNG (lossless) | 69 | 4 | 13 Ω ±1% | low confidence | no |
| JPEG, quality 95 | 16 | 4 | 13 Ω ±1% | low confidence | no |
| JPEG, quality 90 | 13 | 4 | 13 Ω ±1% | low confidence | no |
| JPEG, quality 85 | 11 | 4 | 13 Ω ±1% | low confidence | no |
| JPEG, quality 80 | 11 | 5 | 910 kΩ ±1% | read | no |
| JPEG, quality 75 | 10 | 4 | 13 Ω ±1% | low confidence | no |
| JPEG, quality 70 | 10 | 4 | 13 Ω ±1% | low confidence | no |

## seed2029-009.jpg

True value: 220 Ω ±5%. The true value was read in 0 of 8 encodings.

| Encoding | Size (KB) | Bands found | Value read | Outcome | True value read |
| --- | --: | --: | --- | --- | --- |
| Original file | 19 | 0 | none | no resistor found | no |
| PNG (lossless) | 181 | 0 | none | no resistor found | no |
| JPEG, quality 95 | 36 | 0 | none | no resistor found | no |
| JPEG, quality 90 | 27 | 0 | none | no resistor found | no |
| JPEG, quality 85 | 25 | 0 | none | no resistor found | no |
| JPEG, quality 80 | 20 | 0 | none | no resistor found | no |
| JPEG, quality 75 | 19 | 0 | none | no resistor found | no |
| JPEG, quality 70 | 19 | 0 | none | no resistor found | no |
