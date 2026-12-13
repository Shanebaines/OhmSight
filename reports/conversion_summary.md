# Conversion summary

Made by `scripts/convert_data.py` from the folder `Datasets` with `configs/label_map.yaml`. Paths are relative to that folder. The same inputs give the same files: rerun with `make convert SRC=<folder>`. Outputs: `data/canonical/`, `data/manifest.csv` and `DATA_LICENSES.md`.

## Sources

| Source | License | Images found | Converted | Skipped | Used |
|---|---|--:|--:|--:|---|
| 4-band | UNKNOWN | 670 | 0 | 670 | no: license UNKNOWN |
| 5-band | UNKNOWN | 600 | 0 | 600 | no: license UNKNOWN |
| Datasets | CC BY 4.0 | 477 | 474 | 3 | yes |
| **Total** | | 1,747 | 474 | 1,273 | |

## Tasks

In: readable images of the sources used whose labels give the task, and their objects. Out: what was written. The difference is listed under Skipped files.

| Task | Output | Images in | Images out | Objects | Objects in | Objects out |
|---|---|--:|--:|---|--:|--:|
| detection | `data/canonical/detection/` | 477 | 474 | resistor boxes | 873 | 868 |
| band | `data/canonical/band/` | 0 | 0 | band boxes | 0 | 0 |
| color | `data/canonical/colors/` | 0 | 0 | crops | 0 | 0 |
| full_value | `data/canonical/full_value/` | 0 | 0 | - | - | - |

Detection negatives (images with no resistor box): 155. Boxes clipped to the image edge: 0.

## Classes

| Source | Source class | Target | Objects in | Objects out |
|---|---|---|--:|--:|
| Datasets | `resistor` | resistor | 873 | 868 |

## Color crops

No color crops: no source used has band boxes with a color or a folder per color.

## Full-value images

Band colors come from the value through the color code (`ohmsight.decode.values_to_bands`), in reading order from the first digit band. The photos do not say which end that is.

No full-value images: no source used has values in its names.

## Skipped files

| Reason | Files |
|---|--:|
| license UNKNOWN | 1,270 |
| same bytes as a converted image | 3 |

### license UNKNOWN

- source `4-band`: 670 images
- source `5-band`: 600 images

### same bytes as a converted image

- `train/247293_jpg.rf.4e05a9c32f30720256b1a639ebebf30a.jpg`: same bytes as `test/247293_jpg.rf.32b7cb3b2fd0992f603d033c4eb0d9ef.jpg`
- `valid/247294_jpg.rf.d6dd9aa4adf055b2fa75d44e153b6935.jpg`: same bytes as `valid/247294_jpg.rf.3c9ec59cbce0886cf8ceba1eb63b33ae.jpg`
- `valid/247361_jpg.rf.d8d43ae058300de9fd5d5e8500c03da6.jpg`: same bytes as `valid/247361_jpg.rf.947df7f825652e121694e4e97f944284.jpg`
