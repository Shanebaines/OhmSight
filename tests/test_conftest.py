"""The test-wide fixture undoes a library's replacement of PIL.Image.open."""

import os

from PIL import Image


def test_a_replaced_image_open_is_restored_after_the_test():
    def replaced(*args, **kwargs):  # what Ultralytics does on import
        raise ModuleNotFoundError("pi_heif")

    Image.open = replaced
    assert Image.open is replaced
    # The autouse fixture restores it when this test ends; the next test checks.


def test_pillows_own_image_open_is_back():
    assert Image.open.__module__ == "PIL.Image"


def test_ultralytics_may_not_install_packages_during_tests():
    assert os.environ["YOLO_AUTOINSTALL"] == "false"
