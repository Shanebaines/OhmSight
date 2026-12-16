# The exported models

The trained models run outside PyTorch as ONNX files in `models/`, with
`model_manifest.json`. `ohmsight/runtime/onnx_models.py` runs them with ONNX
Runtime, numpy and Pillow. Why it works this way:
[decision 0018](decisions/0018-onnx-export.md).

| File | Model | Input | Output |
|---|---|---|---|
| `detector.onnx` | YOLO11 resistor detector | `images` (1, 3, 640, 640) | `output0` (1, 5, 8400) |
| `bands.onnx` | YOLO11 band localizer, on level crops | `images` (1, 3, 320, 320) | `output0` (1, 5, 2100) |
| `color.onnx` | Color classifier | `images` (batch, 3, 64, 64) | `logits` (batch, 12) |
| `color_int8.onnx` | The same, int8 fully connected layers (optional) | as `color.onnx` | as `color.onnx` |

The input sizes are each run's `imgsz` (`configs/detector.yaml`,
`configs/bands.yaml`, `configs/color.yaml`); the manifest records the actual
shapes. Inputs:

- **YOLO models.** RGB from 0 to 1, letterboxed: scaled to fit with the
  aspect ratio kept, centered, padded with gray 114. Each output column is
  one anchor: box center x, center y, width and height in input pixels,
  then its score. NMS is done afterwards, by the wrapper.
- **Color classifier.** A 64 × 64 band crop (`ohmsight.color.crops.cut_band`),
  scaled by the photo's gray-world gains if the manifest's `white_balance`
  is `gray_world`, then ImageNet-normalized (`normalize` in the manifest).
  The batch is dynamic: send every band of a photo in one run.
  Probabilities are softmax(logits / `temperature`).

## Export them

After training, with `make setup-train` installed:

```text
make export-onnx DETECTOR=runs/detector/<time>/weights/best.pt BANDS=runs/bands/<time>/weights/best.pt COLOR=runs/color/<time>/weights/best.pt
```

Add `INT8=1` to also write `color_int8.onnx`. It needs the band crops of
`make color-crops`: the export checks the int8 model against the float one
on the val crops and prints how often they agree. Each export replaces the
files of the one before.

Then check them against their PyTorch weights:

```text
make parity
```

It runs 10 fixture images per model through both and compares the outputs:

- box coordinates within 1 pixel and scores within 1e-3;
- color probabilities within 1e-3;
- the int8 classifier within 0.05.

## Use them

```python
from pathlib import Path

from PIL import Image

from ohmsight.color.calibration import decoder_probabilities
from ohmsight.color.whitebalance import gray_world_gains
from ohmsight.runtime.onnx_models import ColorModel, YoloModel

models = Path("models")
detector = YoloModel.load(models, "detector")
colors = ColorModel.load(models, "color")

photo = Image.open("photo.jpg").convert("RGB")
boxes, scores = detector.predict(photo)  # image pixels, highest score first
# ... level crop, YoloModel.load(models, "bands"), cut_band for each band ...
probabilities = colors.probabilities(band_crops, gray_world_gains(photo))
decoder_input = [decoder_probabilities(row) for row in probabilities]
```

Each wrapper checks its file against the SHA-256 in the manifest when it
opens it, and refuses a file from another export.

## Get them without training

The models are not in git. The float32 files total over 25 MB, and git
would keep every version forever. They are shared as files of a GitHub
release instead.

**Publish** (the student, once the trained models pass `make parity`). Read
the license section of the README first: the YOLO models carry the
Ultralytics AGPL-3.0 terms. Then:

```text
gh release create models-<date> models/detector.onnx models/bands.onnx models/color.onnx models/model_manifest.json --title "Models <date>" --notes "Trained models, exported by make export-onnx."
```

Add `models/color_int8.onnx` if it was exported.

**Download** into `models/` of a clone, with the GitHub CLI:

```text
gh release download models-<date> --repo Shanebaines/OhmSight --dir models
```

Or download the files from the release page in a browser and put them in
`models/`. Keep the manifest with the files it describes: the wrappers
check every file against it.
