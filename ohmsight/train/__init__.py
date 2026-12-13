"""Shared training infrastructure and color-safe augmentation.

- ``ohmsight.train.common``: seeds, device choice with CPU fallback, checked
  configs from ``configs/*.yaml``, run folders (``runs/<name>/<time>/``) and
  MLflow logging. Why: docs/decisions/0014-training-infrastructure.md.
- ``ohmsight.train.augment``: augmentations that keep band colors
  recognizable. Why: docs/decisions/0013-color-safe-augmentation.md.

Both import without PyTorch and MLflow; the functions that need them say so.
Install the training libraries with ``make setup-train``.
"""
