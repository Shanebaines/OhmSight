"""Tests for ohmsight.color.baseline: strip features and the k-NN classifier.

The fixtures are drawn band crops: a tan body on both sides and a band of one
paint color in the middle half, with noise; gold and silver get a shine.
"""

import numpy as np
import pytest
from PIL import Image

from ohmsight.color import CLASSES
from ohmsight.color.baseline import (
    FEATURES,
    BaselineClassifier,
    K,
    KnnBaseline,
    band_features,
    central_strip,
    features_of,
)
from ohmsight.color.whitebalance import NO_GAINS, apply_gains
from ohmsight.decode.colors import Color

PAINT = {
    Color.BLACK: (25, 25, 25),
    Color.BROWN: (110, 60, 30),
    Color.RED: (200, 30, 30),
    Color.ORANGE: (230, 120, 20),
    Color.YELLOW: (230, 210, 30),
    Color.GREEN: (30, 140, 60),
    Color.BLUE: (30, 60, 190),
    Color.VIOLET: (130, 50, 160),
    Color.GREY: (128, 128, 128),
    Color.WHITE: (240, 240, 240),
    Color.GOLD: (190, 150, 60),
    Color.SILVER: (175, 175, 180),
}
METALLIC = {Color.GOLD, Color.SILVER}
BODY = (210, 180, 140)


def band_crop(color, rng, size=64):
    """A drawn band crop: body, band in the middle half, noise."""
    image = np.empty((size, size, 3), dtype=np.float64)
    image[:] = BODY
    quarter = size // 4
    image[:, quarter : size - quarter] = PAINT[color]
    if color in METALLIC:  # a bright stripe of shine across the band
        image[size // 2 - 6 : size // 2 + 2, quarter : size - quarter] += 50
    image += rng.normal(0, 4, image.shape)
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def dataset(per_color, seed):
    rng = np.random.default_rng(seed)
    images, labels = [], []
    for index, color in enumerate(CLASSES):
        for _ in range(per_color):
            images.append(band_crop(color, rng))
            labels.append(index)
    return images, np.array(labels)


def test_the_strip_is_the_middle_of_the_band():
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    strip = central_strip(image)
    assert strip.shape == (38, 16, 3)  # 60% of the height, 25% of the width
    rng = np.random.default_rng(0)
    crop = band_crop(Color.RED, rng)
    # The strip holds only paint, never the body around the band.
    assert np.abs(central_strip(crop).astype(int) - PAINT[Color.RED]).max() < 25


def test_a_tiny_crop_still_has_a_strip():
    assert central_strip(np.zeros((1, 2, 3), dtype=np.uint8)).shape == (1, 1, 3)


def test_features_describe_color_and_shine():
    rng = np.random.default_rng(0)
    yellow = band_features(band_crop(Color.YELLOW, rng))
    gold = band_features(band_crop(Color.GOLD, rng))
    white = band_features(band_crop(Color.WHITE, rng))
    assert yellow.shape == (len(FEATURES),)
    assert white[0] > 90 and abs(white[1]) < 2 and abs(white[2]) < 2  # light, neutral
    assert yellow[2] > 60  # yellow is strongly b+
    assert gold[3] > yellow[3] + 10  # the shine spreads gold's lightness


def test_the_baseline_fits_on_fixtures_and_predicts():
    train_images, train_labels = dataset(per_color=10, seed=1)
    test_images, test_labels = dataset(per_color=3, seed=2)
    model = KnnBaseline().fit(features_of(train_images), train_labels)
    probabilities = model.probabilities(features_of(test_images))
    assert probabilities.shape == (len(test_labels), len(CLASSES))
    assert probabilities.sum(axis=1) == pytest.approx(np.ones(len(test_labels)))
    assert np.array_equal(probabilities.argmax(axis=1), test_labels)
    # Every color keeps some probability, so log probabilities are finite.
    assert np.all(probabilities > 0)
    assert np.all(np.isfinite(model.logits(features_of(test_images))))


def test_smoothing_sets_the_floor_and_the_top():
    images, labels = dataset(per_color=10, seed=1)
    model = KnnBaseline(k=K, smoothing=0.1).fit(features_of(images), labels)
    [row] = model.probabilities(features_of(images[:1]))
    # All 7 neighbors agree: (7 + 0.1) / (7 + 1.2) on top, 0.1 / 8.2 elsewhere.
    assert row.max() == pytest.approx(7.1 / 8.2)
    assert row.min() == pytest.approx(0.1 / 8.2)


def test_k_is_capped_by_the_training_set():
    rng = np.random.default_rng(0)
    model = KnnBaseline(k=50).fit(
        features_of([band_crop(Color.RED, rng), band_crop(Color.BLUE, rng)]),
        np.array([CLASSES.index(Color.RED), CLASSES.index(Color.BLUE)]),
    )
    [row] = model.probabilities(features_of([band_crop(Color.RED, rng)]))
    assert CLASSES[row.argmax()] == Color.RED


def test_a_constant_feature_does_not_divide_by_zero():
    features = np.array([[50.0, 0.0, 0.0, 1.0], [60.0, 0.0, 0.0, 1.0]])
    model = KnnBaseline(k=1).fit(features, np.array([0, 1]))
    assert np.all(np.isfinite(model.probabilities(features)))


def test_many_queries_are_answered_in_chunks():
    images, labels = dataset(per_color=2, seed=1)
    model = KnnBaseline().fit(features_of(images), labels)
    queries = np.repeat(features_of(images[:1]), 1500, axis=0)
    probabilities = model.probabilities(queries)
    assert probabilities.shape == (1500, len(CLASSES))
    assert np.allclose(probabilities, probabilities[0])


def test_predicting_before_fitting_is_refused():
    with pytest.raises(RuntimeError, match="fit the baseline"):
        KnnBaseline().probabilities(np.zeros((1, 4)))


@pytest.mark.parametrize(
    ("features", "labels", "message"),
    [
        (np.zeros((0, 4)), np.zeros(0, int), "features must have shape"),
        (np.zeros((2, 3)), np.zeros(2, int), "features must have shape"),
        (np.zeros((2, 4)), np.zeros(3, int), "one class number per row"),
        (np.zeros((2, 4)), np.zeros(2), "one class number per row"),
        (np.zeros((2, 4)), np.array([0, 12]), "labels must be from 0 to 11"),
    ],
)
def test_bad_training_data_is_refused(features, labels, message):
    with pytest.raises(ValueError, match=message):
        KnnBaseline().fit(features, labels)


def test_bad_settings_and_queries_are_refused():
    with pytest.raises(ValueError, match="k must be at least 1"):
        KnnBaseline(k=0)
    with pytest.raises(ValueError, match="smoothing must be above 0"):
        KnnBaseline(smoothing=0)
    model = KnnBaseline().fit(np.zeros((2, 4)), np.array([0, 1]))
    with pytest.raises(ValueError, match="features must have shape"):
        model.probabilities(np.zeros((2, 3)))
    with pytest.raises(ValueError, match="RGB uint8"):
        central_strip(np.zeros((4, 4), dtype=np.uint8))


# --- In the pipeline -------------------------------------------------------------


def fitted(per_color=6, seed=0):
    images, labels = dataset(per_color, seed)
    return KnnBaseline().fit(features_of(images), labels)


def test_the_classifier_reads_pipeline_crops_like_the_baseline():
    model = fitted()
    rng = np.random.default_rng(9)
    crops = [band_crop(color, rng) for color in CLASSES]
    classifier = BaselineClassifier(model)

    rows = classifier.probabilities([Image.fromarray(c) for c in crops], NO_GAINS)

    assert rows.shape == (len(CLASSES), len(CLASSES))
    np.testing.assert_allclose(rows, model.probabilities(features_of(crops)))
    assert [CLASSES[i] for i in rows.argmax(axis=1)] == list(CLASSES)


def test_the_temperature_softens_without_changing_the_top_color():
    model = fitted()
    crop = Image.fromarray(band_crop(Color.RED, np.random.default_rng(1)))
    sharp = BaselineClassifier(model).probabilities([crop])[0]
    soft = BaselineClassifier(model, temperature=4.0).probabilities([crop])[0]
    assert soft.argmax() == sharp.argmax() == CLASSES.index(Color.RED)
    assert soft.max() < sharp.max()
    assert soft.sum() == pytest.approx(1.0)


def test_gray_world_balances_crops_with_the_photo_gains():
    model = fitted()
    crop = Image.fromarray(band_crop(Color.RED, np.random.default_rng(2)))
    gains = (0.5, 1.0, 2.0)
    plain = BaselineClassifier(model, white_balance="none")
    balanced = BaselineClassifier(model, white_balance="gray_world")

    np.testing.assert_allclose(
        plain.probabilities([crop], gains), plain.probabilities([crop])
    )
    expected = model.probabilities(features_of([apply_gains(np.asarray(crop), gains)]))
    np.testing.assert_allclose(balanced.probabilities([crop], gains), expected)


def test_other_sizes_and_modes_are_resized_to_the_crop_size():
    model = fitted()
    big = Image.fromarray(band_crop(Color.BLUE, np.random.default_rng(3), size=96))
    rows = BaselineClassifier(model).probabilities([big.convert("RGBA")])
    assert CLASSES[int(rows[0].argmax())] == Color.BLUE


def test_no_crops_give_no_rows():
    rows = BaselineClassifier(fitted()).probabilities([])
    assert rows.shape == (0, len(CLASSES))


def test_logits_are_the_uncalibrated_log_probabilities():
    model = fitted()
    crop = band_crop(Color.GREEN, np.random.default_rng(4))
    logits = BaselineClassifier(model, temperature=3.0).logits([Image.fromarray(crop)])
    np.testing.assert_allclose(logits, np.log(model.probabilities(features_of([crop]))))
