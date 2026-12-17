"""Test-wide settings: keep tests from changing the environment or each other.

Ultralytics, once imported (the ONNX export and parity tests import it),
replaces ``PIL.Image.open`` for the whole process. Its replacement answers an
unreadable image by trying to install and import ``pi-heif``, so a later test
that expects Pillow's own ``UnidentifiedImageError`` would get another error,
depending on test order. Each test therefore ends with Pillow's own function
back in place, and Ultralytics may never install packages during tests.
"""

import os

import pytest
from PIL import Image

os.environ["YOLO_AUTOINSTALL"] = "false"

PILLOW_OPEN = Image.open


@pytest.fixture(autouse=True)
def pillow_open_restored():
    """Put Pillow's own ``Image.open`` back after a test that replaced it."""
    yield
    if Image.open is not PILLOW_OPEN:
        Image.open = PILLOW_OPEN
