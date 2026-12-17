# 0018: Exported models: ONNX, a manifest, numpy wrappers, parity tests

- Date: 2026-12-16
- Status: accepted

## What

- **Export** (`scripts/export_onnx.py`, `make export-onnx`). It takes three
  training runs and writes into `models/`, with `model_manifest.json`:
  - `detector.onnx` and `bands.onnx`:
    - Ultralytics' own ONNX exporter, at opset 17.
    - Fixed input (1, 3, imgsz, imgsz) at the run's `imgsz` (640 and 320).
    - The output is the raw head: per anchor, box center, size and score.
      NMS is not part of the graph.
  - `color.onnx`:
    - PyTorch's TorchScript-based exporter, at opset 17.
    - Input (batch, 3, 64, 64) with a dynamic batch; output: the 12 logits.
  - `color_int8.onnx`, only with `--int8`:
    - The weights of the fully connected layers are stored as int8
      (dynamic quantization); the convolutions stay float32.
    - Each export checks it against the float model on the val crops and
      records the agreement in the manifest.
  - The manifest:
    - **For each model:** name, version (the training run's folder name),
      input and output shapes, classes, temperature, white balance,
      normalization and the file's SHA-256.
    - **Training provenance:** the run's git commit, and the SHA-256 of its
      `config.yaml` and of its weights.
    - **The export:** the git commit and the tool versions.
- **Runtime** (`ohmsight/runtime/onnx_models.py`). Thin wrappers around ONNX
  Runtime, with numpy and Pillow only:
  - `YoloModel`:
    1. Letterbox as Ultralytics does: scale to fit, pad with gray 114. The
       resize uses OpenCV's `INTER_LINEAR` arithmetic, reimplemented in
       numpy.
    2. Run the model.
    3. Keep boxes above a score, NMS per class, map the boxes back to the
       image.
    4. `predict` matches `BandPredictor`, so the band model plugs into
       `locate_bands`.
  - `ColorModel`: resize the crops, apply the photo's gray-world gains if
    the model was trained with them, normalize, run, and return
    softmax(logits / T).
  - Every model file is checked against the manifest's SHA-256 when it is
    opened.
- **Parity tests** (`tests/runtime/test_runtime_parity.py`, marker
  `parity`, `make parity`). 10 inputs per model, from the seeded renderer:
  photos, their level crops, one band crop each. Both sides get the same
  input tensor.
  - **YOLO, raw outputs:** for every anchor, box coordinates within 1 image
    pixel and scores within 1e-3.
  - **YOLO, detections:** every detection of the whole ONNX pipeline is one
    of PyTorch's candidate boxes.
  - **Color:** calibrated probabilities within 1e-3.
  - **color_int8:** within 0.05, with the same top color wherever the
    float model's top two are further apart than that.
  - Without the exported models, their PyTorch weights or the train group,
    the tests skip and say what is missing.
- **Weights in git.** The float32 files together are over 25 MB, so they
  are not committed. [docs/models.md](../models.md) says how to publish them
  as release files and how to download them.

## Why

- **ONNX Runtime for serving.** The API, and later the browser, can run
  the models without installing PyTorch or Ultralytics. ONNX is one file
  per model that any runtime reads.
- **Ultralytics' exporter for the YOLO models.** It knows how to put the
  detection head in export mode. Reproducing that would copy internals that
  change between Ultralytics versions. `YOLO_AUTOINSTALL` is switched off,
  so the exporter cannot install packages outside `uv.lock`. Its simplifier
  is off, because it needs onnxslim and ONNX Runtime optimizes the graph
  when it loads it anyway.
- **NMS outside the graph.** One NumPy NMS serves every runtime, and it is
  tested against Ultralytics' and torchvision's. NMS in the graph needs a
  different export mode with its own operators.
- **Fixed sizes, a dynamic batch only for colors.** Each model was trained
  at one size, and fixed shapes let ONNX Runtime plan its memory once.
  - A photo has several bands, so the color classifier takes them all in
    one run.
  - The detector sees one frame at a time, and a photo has few resistors,
    so their batch stays 1.
- **Opset 17.** It has every operator these networks use, and runtimes
  support it widely.
- **The TorchScript exporter for the color model.** PyTorch's newer
  exporter needs onnxscript, one more dependency. The TorchScript exporter
  is deprecated but still in PyTorch 2.15, and Ultralytics uses it too.
- **Logits out, temperature in the manifest.** The network is exported as
  it was trained. The temperature is a separate, recorded number, and the
  float and int8 models share it.
- **The letterbox resize in numpy.** The YOLO models were trained and
  evaluated on images resized by OpenCV. Pillow's bilinear filter smooths
  when it shrinks an image, so the models would see a different image.
  OpenCV is a large dependency. The numpy version is within one gray level
  of OpenCV's, and a test checks that.
- **A SHA-256 check on open.** A model file from another export than its
  manifest would run with the wrong temperature, classes or sizes, without
  any error.
- **int8 only for the fully connected layers.** In a trial on a classifier
  trained for 10 epochs, two kinds of full int8 changed the predicted color
  of many val crops:
  - static int8 with calibration, whether or not the squeeze-and-excitation
    blocks were kept in float;
  - dynamic int8 of the convolutions, which was also much slower.

  Quantizing only the fully connected layers kept every prediction. It
  shrinks the file less, but an int8 model that picks other colors would be
  worse than none. The export measures the agreement again each time.
- **What parity compares.**
  - Both sides get the same input tensor, so a difference can only come
    from the export. Preprocessing is checked on its own, against
    Ultralytics' letterbox.
  - Lists after NMS are not compared box for box. When overlapping
    candidates score within the tolerance of each other, NMS may keep
    either, so two correct implementations return different lists.
    Under-trained weights give hundreds of scores of exactly 1.0 per image,
    where this happens every time.
  - PyTorch is run twice on each input: with Conv and BatchNorm fused, as
    exported and as Ultralytics predicts, and unfused. Those are the same
    function with different float32 rounding. Each ONNX value must be
    within the tolerance of the range the two span. On the one-epoch smoke
    weights, the two PyTorch computations differed by more than 1e-3 on
    some inputs; the export cannot be held closer to PyTorch than PyTorch
    is to itself. With well-conditioned weights this is the stated
    tolerance.

## Alternatives rejected

- **PyTorch's newer exporter (`dynamo=True`).** It needs onnxscript.
- **NMS in the graph** (`nms=True`). It gives a second NMS to keep in step
  with the first.
- **Full static int8 of the classifier.** It changed predictions.
- **Pillow's resize in the letterbox.** It gives the models different
  pixels than in training.
- **OpenCV as a runtime dependency.** It is large, and only its resize
  would be used.
- **Committing the models to git.** They are over 25 MB, each YOLO file is
  over the 5 MB pre-commit limit, and git keeps every version forever.
- **Git LFS.** It adds a storage quota and a tool every clone needs.
  Release files are enough for a few models.
- **Comparing the lists after NMS box for box.** It is ill-defined when
  scores tie, as explained above.

## Consequences

- After each training: `make export-onnx`, then `make parity`. The parity
  tests also run in `make test` wherever exported models exist. CI has
  none, so there they skip.
- **The parity tests have only run on smoke weights so far:** the one-epoch
  runs and a 10-epoch color classifier. Run them again on the trained
  models.
- A clone has no models: export them, or download them (docs/models.md).
- The serving step must put `onnxruntime` in the `serve` group. Today it
  comes with `make setup-train`.
- If a newer Ultralytics version changes the output layout (end-to-end
  heads, for example), `decode_yolo` must change too. The parity tests
  would fail and show it.
- When PyTorch removes the TorchScript exporter, move to the newer one and
  add onnxscript.
- The exported YOLO files are trained models, so the Ultralytics AGPL-3.0
  terms apply to them as to the weights (README).
