"""Tests for scripts/evaluate.py on drawn photos with stand-in models.

The photos are drawn: a tan resistor body with four bands on a dark green
ground. The stand-ins find what was drawn. The detector returns the box of
everything that is not ground, the band localizer the drawn bands' places on
the level crop, and the color classifier the paint nearest each band crop's
middle. So the pipeline runs for real and every metric has a known answer:

- test split: ``t-4k7`` and ``t-220`` are read right; ``t-unlab`` has no
  band colors labelled; ``t-empty`` has no resistor; ``t-tiny`` is too small
  to read, so it fails;
- real-world set: two photos, both read right.
"""

import csv
import io
import json
import shutil

import numpy as np
import pytest
from PIL import Image, ImageColor, ImageDraw

import evaluate as ev
import evaluation_report as er
from ohmsight.color import CLASSES
from ohmsight.decode.colors import Color
from ohmsight.eval.endtoend import truth_from_colors
from ohmsight.pipeline import PipelineSettings
from ohmsight.runtime.onnx_models import ModelError
from ohmsight.splits import frozen_line
from ohmsight.vision.crop import MARGIN, level_crop

GROUND = (60, 90, 70)
BODY = (215, 185, 140)
PAINT = {
    Color.BLACK: (20, 20, 20),
    Color.BROWN: (110, 60, 20),
    Color.RED: (200, 30, 30),
    Color.ORANGE: (240, 130, 20),
    Color.YELLOW: (235, 210, 40),
    Color.GREEN: (40, 150, 60),
    Color.BLUE: (40, 80, 200),
    Color.VIOLET: (140, 60, 170),
    Color.GREY: (128, 128, 128),
    Color.WHITE: (245, 245, 245),
    Color.GOLD: (200, 160, 60),
    Color.SILVER: (190, 190, 200),
}
SPANS = ((0.15, 0.23), (0.30, 0.38), (0.45, 0.53), (0.75, 0.83))
YVRG = "yellow violet red gold"  # 4.7 kΩ ±5%
RRBG = "red red brown gold"  # 220 Ω ±5%
BKOG = "brown black orange gold"  # 10 kΩ ±5%
FAR_HASH = "a5a5a5a5a5a5a5a5"
CARD = (
    f"# Card\n\nHand-written text.\n\n{er.CARD_START}\nSTALE-NUMBERS\n"
    f"{er.CARD_END}\n\nMore.\n"
)


def colors(names):
    return tuple(Color(name) for name in names.split())


def drawn(names=YVRG, length=200, size=(400, 240)):
    """A level resistor, a quarter as thick as long, in the middle of the photo.

    Returns the photo and the body's box.
    """
    image = Image.new("RGB", size, GROUND)
    draw = ImageDraw.Draw(image)
    thick = length // 4
    left, top = (size[0] - length) // 2, (size[1] - thick) // 2
    draw.rectangle([left, top, left + length - 1, top + thick - 1], fill=BODY)
    for color, (start, end) in zip(colors(names), SPANS, strict=True):
        draw.rectangle(
            [
                left + round(start * length),
                top,
                left + round(end * length) - 1,
                top + thick - 1,
            ],
            fill=PAINT[color],
        )
    return image, (left, top, left + length, top + thick)


# --- Stand-in models ------------------------------------------------------------------


class DrawnDetector:
    """Finds the box of everything that is not ground."""

    def predict(self, image):
        pixels = np.asarray(image, dtype=int)
        mask = np.abs(pixels - GROUND).sum(axis=2) > 40
        if not mask.any():
            return np.zeros((0, 4)), np.zeros(0)
        ys, xs = np.nonzero(mask)
        box = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
        return np.array([box], dtype=float), np.array([0.9])


class SpanBands:
    """Boxes where the drawn bands lie on the level crop."""

    def predict(self, image):
        width, height = image.size
        length = width / (1 + 2 * MARGIN[0])
        boxes = [
            (
                width / 2 + (a - 0.5) * length,
                0.3 * height,
                width / 2 + (b - 0.5) * length,
                0.7 * height,
            )
            for a, b in SPANS
        ]
        return np.array(boxes, dtype=float), np.full(len(boxes), 0.9)


class PaletteColor:
    """Names the paint nearest each crop's middle pixel, with probability 0.9."""

    def __init__(self, white_balance="none"):
        self.white_balance = white_balance
        self.temperature = 1.0

    def probabilities(self, crops, gains):
        rows = []
        for crop in crops:
            middle = np.asarray(crop.convert("RGB"), dtype=float)[
                crop.height // 2, crop.width // 2
            ]
            nearest = min(
                CLASSES, key=lambda c: float(((middle - PAINT[c]) ** 2).sum())
            )
            row = np.full(len(CLASSES), 0.1 / (len(CLASSES) - 1))
            row[CLASSES.index(nearest)] = 0.9
            rows.append(row)
        return np.array(rows).reshape(-1, len(CLASSES))

    def logits(self, crops, gains):
        return np.log(self.probabilities(crops, gains))


def stand_ins(folder, color=None, detector=None):
    return ev.Models(
        folder=folder,
        detector=detector or DrawnDetector(),
        detector_all=detector or DrawnDetector(),
        bands=SpanBands(),
        bands_all=SpanBands(),
        color=color or PaletteColor(),
        info={},
    )


# --- The workspace --------------------------------------------------------------------


def yolo_line(box, size):
    left, top, right, bottom = box
    width, height = size
    return (
        f"0 {(left + right) / 2 / width} {(top + bottom) / 2 / height}"
        f" {(right - left) / width} {(bottom - top) / height}\n"
    )


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


TEST_PHOTOS = {
    # id: (colors drawn or None for no resistor, body length, colors labelled)
    "t-4k7": (YVRG, 200, True),
    "t-220": (RRBG, 200, True),
    "t-unlab": (BKOG, 200, False),
    "t-empty": (None, 0, False),
    "t-tiny": (YVRG, 24, True),  # shorter than PipelineSettings.min_body_px
}
REAL_PHOTOS = {
    "rw_4K7_5_day_phone_01.jpg": (YVRG, "4700", "day", "phone", "white-paper"),
    "rw_220R_5_warm_webcam_01.jpg": (RRBG, "220", "warm", "webcam", "wood"),
}
COLOR_HEADER = (
    "band_id",
    "path",
    "source",
    "split",
    "color",
    "crop_id",
    "image_id",
    "position",
    "bands",
    "box",
    "gains",
)


def write_band_crops(colors_dir, sets):
    """Solid band crops of every color; ``sets`` is (source, split, per color)."""
    rows = []
    for source, split, count in sets:
        for color in CLASSES:
            for n in range(count):
                name = f"{source}-{split}-{color}-{n}"
                path = colors_dir / source / split / f"{name}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (64, 64), PAINT[color]).save(path)
                rows.append(
                    [
                        f"{name}-b0",
                        path.relative_to(colors_dir).as_posix(),
                        source,
                        split,
                        str(color),
                        name,
                        f"{source}-{split}-photo-{n}",
                        0,
                        4,
                        "0 0 1 1",
                        "1 1 1",
                    ]
                )
    write_csv(colors_dir / "manifest.csv", COLOR_HEADER, rows)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """Data, labels and a model card on disk; stand-in models in place."""
    images = tmp_path / "canonical" / "detection" / "images"
    labels = tmp_path / "canonical" / "detection" / "labels"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    color_rows = []
    for image_id, (names, length, labelled) in TEST_PHOTOS.items():
        if names is None:
            image, line = Image.new("RGB", (400, 240), GROUND), ""
        else:
            image, box = drawn(names, length)
            line = yolo_line(box, image.size)
        image.save(images / f"{image_id}.png")
        (labels / f"{image_id}.txt").write_text(line, encoding="utf-8")
        if labelled:
            color_rows.append([f"{image_id}-r0", names])
    band_labels = tmp_path / "band_labels"
    band_labels.mkdir()
    write_csv(band_labels / "colors.csv", ("crop_id", "colors"), color_rows)

    splits = tmp_path / "splits"
    splits.mkdir()
    test_list = "".join(f"{i}\n" for i in sorted(TEST_PHOTOS)).encode()
    (splits / "test.txt").write_bytes(test_list)
    (splits / "test.sha256").write_text(frozen_line(test_list), encoding="utf-8")
    (splits / "train.txt").write_text("tr-1\n", encoding="utf-8")
    (splits / "val.txt").write_text("va-1\n", encoding="utf-8")
    write_csv(
        tmp_path / "manifest.csv",
        ("image_id", "source", "phash", "original_path", "sha256"),
        [
            [i, "Drawn", FAR_HASH, f"drawn/{i}.png", f"{n:064x}"]
            for n, i in enumerate([*TEST_PHOTOS, "tr-1", "va-1"])
        ],
    )

    real = tmp_path / "real_world"
    real.mkdir()
    rows = []
    for name, (names, ohms, light, camera, background) in REAL_PHOTOS.items():
        drawn(names)[0].save(real / name, quality=95)
        rows.append([name, ohms, "5", "4", light, camera, background])
    write_csv(
        real / "labels.csv",
        (
            "filename",
            "value_ohms",
            "tolerance_percent",
            "band_count",
            "lighting",
            "camera",
            "background",
        ),
        rows,
    )
    write_band_crops(
        tmp_path / "colors", (("synthetic", "train", 2), ("synthetic", "holdout", 1))
    )
    (tmp_path / "MODEL_CARD.md").write_text(CARD, encoding="utf-8")
    (tmp_path / "models").mkdir()
    monkeypatch.setattr(ev, "load_models", lambda folder, settings: stand_ins(folder))
    return tmp_path


def arguments(root, *extra):
    return [
        "--models",
        str(root / "models"),
        "--canonical",
        str(root / "canonical"),
        "--splits",
        str(root / "splits"),
        "--manifest",
        str(root / "manifest.csv"),
        "--real-world",
        str(root / "real_world"),
        "--band-labels",
        str(root / "band_labels"),
        "--colors",
        str(root / "colors"),
        "--reports",
        str(root / "reports"),
        "--model-card",
        str(root / "MODEL_CARD.md"),
        "--warmup",
        "1",
        "--runs",
        "3",
        *extra,
    ]


def metrics(root):
    return json.loads((root / "reports" / "metrics.json").read_text(encoding="utf-8"))


# --- A whole run ----------------------------------------------------------------------


def test_the_evaluation_writes_every_report(workspace):
    assert ev.main(arguments(workspace)) == 0
    for name in (
        "metrics.json",
        "evaluation.md",
        "failures.md",
        "failures.png",
        "model_metrics_for_web.json",
    ):
        assert (workspace / "reports" / name).is_file()
    with Image.open(workspace / "reports" / "failures.png") as figure:
        assert figure.format == "PNG"
    card = (workspace / "MODEL_CARD.md").read_text(encoding="utf-8")
    assert card.startswith("# Card\n\nHand-written text.\n\n")
    assert card.endswith(f"{er.CARD_END}\n\nMore.\n")
    assert "STALE-NUMBERS" not in card
    assert "From `reports/metrics.json`" in card


def test_the_end_to_end_numbers_by_hand(workspace):
    ev.main(arguments(workspace))
    record = metrics(workspace)
    end = record["end_to_end"]["all"]
    # Verifiable: t-4k7, t-220, t-tiny and the two real-world photos.
    assert (end["photos"], end["with_resistor"], end["verifiable"]) == (7, 6, 5)
    assert (end["exact"], end["within_one_step"]) == (4, 4)
    assert end["exact_rate"] == pytest.approx(0.8)
    assert end["confidently_wrong"] == 0
    assert end["answered"] == 5  # t-unlab is answered, not verifiable
    assert (end["false_alarms"], end["false_alarm_rate"]) == (0, 0.0)
    by_set = record["end_to_end"]["by"]["set"]
    assert by_set["real-world"]["exact"] == 2
    assert by_set["test split"]["outcomes"]["value not labelled"] == 1
    lighting = record["end_to_end"]["by"]["lighting"]
    assert set(lighting) == {"day", "warm", "unknown"}
    assert record["end_to_end"]["by"]["band_count"]["4"]["exact"] == 4


def test_detection_bands_and_colors_by_hand(workspace):
    ev.main(arguments(workspace))
    record = metrics(workspace)
    detection = record["detection"]["test"]
    assert detection["map50"] == 1.0
    assert (detection["precision"], detection["recall"]) == (1.0, 1.0)
    assert detection["images_without_resistor_with_a_box"] == 0
    assert detection["by_source"]["Drawn"]["labelled_boxes"] == 4
    assert record["detection"]["real_world"] == {"photos": 2, "found": 2, "rate": 1.0}
    bands = record["bands"]["pipeline"]
    # t-tiny stops before the band stage; the other 4 are counted.
    assert (bands["resistors"], bands["right"]) == (4, 4)
    colors_read = record["colors"]["pipeline"]
    assert (colors_read["bands"], colors_read["accuracy"]) == (16, 1.0)
    assert colors_read["per_color"]["gold"] == {"bands": 4, "recall": 1.0}
    assert record["colors"]["by"]["set"]["real-world"]["bands"] == 8
    assert not record["bands"]["labelled_test_crops"]["measured"]
    assert not record["colors"]["labelled_test_crops"]["measured"]


def test_failures_and_their_diagnosis(workspace):
    ev.main(arguments(workspace))
    record = metrics(workspace)
    failures = record["failures"]
    assert (failures["total"], failures["shown"]) == (1, 1)
    (item,) = failures["items"]
    assert (item["photo"], item["outcome"], item["stopped_at"]) == (
        "t-tiny",
        "no value",
        "resistor too small",
    )
    assert item["true"] == "4.7 kΩ ±5%"
    steps = failures["funnel"]["test split"]["steps"]
    assert [s["photos"] for s in steps] == [4, 4, 3, 3, 3, 3]
    text = (workspace / "reports" / "failures.md").read_text(encoding="utf-8")
    assert "resistor too small" in text
    assert "## Diagnosis" in text


def test_ablations_run_or_say_how(workspace):
    ev.main(arguments(workspace))
    variants = metrics(workspace)["variants"]
    for key in ("cnn", "classical", "classical_gray_world", "no_prior"):
        assert variants[key]["measured"], key
    assert variants["no_prior"]["end_to_end"]["exact"] == 4
    for key in ("cnn_gray_world", "detector_synthetic"):
        assert variants[key]["missing"] == "not trained yet"
        assert "export_onnx.py" in variants[key]["how"]
    report = (workspace / "reports" / "evaluation.md").read_text(encoding="utf-8")
    assert "### E-series prior on or off in the decoder?" in report
    assert "4-band resistors" in report


def test_trained_ablations_are_run(workspace, monkeypatch):
    ablations = workspace / "models" / "ablations"
    for name in ("color-gray-world", "detector-synthetic"):
        (ablations / name).mkdir(parents=True)
        (ablations / name / "model_manifest.json").write_text("{}", encoding="utf-8")

    def load(folder, settings):
        if folder.name == "color-gray-world":
            return stand_ins(folder, color=PaletteColor("gray_world"))
        return stand_ins(folder)

    monkeypatch.setattr(ev, "load_models", load)
    ev.main(arguments(workspace))
    variants = metrics(workspace)["variants"]
    assert variants["cnn_gray_world"]["measured"]
    synthetic = variants["detector_synthetic"]
    assert synthetic["measured"]
    assert synthetic["detection"]["map50"] == 1.0
    report = (workspace / "reports" / "evaluation.md").read_text(encoding="utf-8")
    assert "mAP@50 1.000, recall 1.000" in report


def test_an_ablation_that_cannot_be_used_says_why(workspace, monkeypatch):
    ablations = workspace / "models" / "ablations"
    for name in ("color-gray-world", "detector-synthetic"):
        (ablations / name).mkdir(parents=True)
        (ablations / name / "model_manifest.json").write_text("{}", encoding="utf-8")

    def load(folder, settings):
        if folder.name == "detector-synthetic":
            raise ModelError("broken export")
        return stand_ins(folder)  # the gray-world folder holds a "none" model

    monkeypatch.setattr(ev, "load_models", load)
    ev.main(arguments(workspace))
    variants = metrics(workspace)["variants"]
    assert variants["detector_synthetic"]["missing"] == "cannot load: broken export"
    assert "same white balance" in variants["cnn_gray_world"]["missing"]


def test_latency_and_the_machine(workspace):
    ev.main(arguments(workspace))
    latency = metrics(workspace)["latency"]
    cpu = latency["cpu"]
    assert (cpu["warmup"], cpu["runs"], cpu["photos"]) == (1, 3, 6)
    assert cpu["stages"]["total"]["runs"] == 3
    assert set(cpu["stages"]) <= {*ev.STAGES, "total"}
    assert cpu["onnxruntime_threading"] == {"threads": 0, "spinning": False}
    machine = latency["machine"]
    assert machine["cpu"]
    assert machine["logical_cores"] >= 1
    assert not latency["gpu"]["measured"]
    report = (workspace / "reports" / "evaluation.md").read_text(encoding="utf-8")
    assert "Each model runs with ONNX Runtime's thread count, spinning off" in report


def test_the_web_metrics_say_what_was_measured(workspace):
    ev.main(arguments(workspace))
    web = json.loads(
        (workspace / "reports" / "model_metrics_for_web.json").read_text("utf-8")
    )
    assert web["format"] == er.WEB_FORMAT
    headline = {item["key"]: item for item in web["headline"]}
    assert headline["exact_match"]["measured"]
    assert headline["exact_match"]["value"] == pytest.approx(0.8)
    assert headline["detection_map50"]["value"] == 1.0
    assert headline["latency_median"]["unit"] == "ms"
    assert web["per_color_recall"]["gold"] == 1.0
    assert web["limitations"] == list(er.LIMITATIONS)


# --- Nothing labelled yet (the project today) -----------------------------------------


def test_without_labels_the_numbers_say_not_measurable(workspace):
    (workspace / "band_labels" / "colors.csv").unlink()
    shutil.rmtree(workspace / "real_world")
    assert ev.main(arguments(workspace)) == 0
    record = metrics(workspace)
    end = record["end_to_end"]["all"]
    assert end["verifiable"] == 0
    assert end["exact_rate"] is None
    assert end["answered"] == 3  # t-4k7, t-220, t-unlab
    assert not record["detection"]["real_world"]["measured"]
    web = json.loads(
        (workspace / "reports" / "model_metrics_for_web.json").read_text("utf-8")
    )
    headline = {item["key"]: item for item in web["headline"]}
    assert not headline["exact_match"]["measured"]
    assert headline["exact_match"]["value"] is None
    assert headline["exact_match"]["missing"]
    report = (workspace / "reports" / "evaluation.md").read_text(encoding="utf-8")
    assert "not measurable: no photo with a labelled value" in report
    assert "Take and label the real-world photos" in report
    assert "Whether the values read are right cannot be said yet" in report


# --- Labelled test crops --------------------------------------------------------------


def test_labelled_test_crops_measure_each_stage(workspace):
    """Band boxes and colors of the test crops, labelled by hand (here: drawn)."""
    images = workspace / "band_labels" / "images"
    labels = workspace / "band_labels" / "labels"
    images.mkdir()
    labels.mkdir()
    for image_id in ("t-4k7", "t-220"):
        photo, box = drawn(TEST_PHOTOS[image_id][0])
        crop = level_crop(photo, box).image
        crop.save(images / f"{image_id}-r0.png")
        found, _ = SpanBands().predict(crop)
        (labels / f"{image_id}-r0.txt").write_text(
            "".join(yolo_line(b, crop.size) for b in found), encoding="utf-8"
        )
    write_band_crops(
        workspace / "colors",
        (("synthetic", "train", 2), ("synthetic", "holdout", 1), ("real", "test", 1)),
    )
    ev.main(arguments(workspace))
    record = metrics(workspace)
    bands = record["bands"]["labelled_test_crops"]
    assert (bands["crops"], bands["count_accuracy"], bands["order_accuracy"]) == (
        2,
        1.0,
        1.0,
    )
    classifiers = record["colors"]["labelled_test_crops"]["classifiers"]
    assert set(classifiers) == {"cnn", "classical", "classical_gray_world"}
    assert classifiers["cnn"]["bands"] == 12
    assert classifiers["cnn"]["accuracy"] == 1.0
    report = (workspace / "reports" / "evaluation.md").read_text(encoding="utf-8")
    assert "Confusion matrix (cnn)" in report
    assert "labelled crops: 100.0%" in report


# --- Labels that cannot be used, and runs that cannot start ---------------------------


def test_bad_color_labels_are_left_out_and_listed(workspace):
    write_csv(
        workspace / "band_labels" / "colors.csv",
        ("crop_id", "colors"),
        [["t-4k7-r0", "yellow purple red gold"], ["t-220-r0", "gold red red gold"]],
    )
    ev.main(arguments(workspace))
    problems = metrics(workspace)["data"]["test"]["label_problems"]
    assert len(problems) == 2
    assert "line 2" in problems[0]
    assert "from either end" in problems[1]


def test_a_card_without_markers_stops_before_writing(workspace, capsys):
    (workspace / "MODEL_CARD.md").write_text("# Card\n", encoding="utf-8")
    assert ev.main(arguments(workspace)) == 1
    assert "markers" in capsys.readouterr().err
    assert not (workspace / "reports").exists()


def test_a_missing_card_stops(workspace, capsys):
    (workspace / "MODEL_CARD.md").unlink()
    assert ev.main(arguments(workspace)) == 1
    assert "not found" in capsys.readouterr().err


def test_a_changed_test_split_stops(workspace, capsys):
    (workspace / "splits" / "test.txt").write_text("t-4k7\n", encoding="utf-8")
    assert ev.main(arguments(workspace)) == 1
    assert "ERROR" in capsys.readouterr().err


def test_a_missing_test_photo_stops(workspace, capsys):
    (workspace / "canonical" / "detection" / "images" / "t-220.png").unlink()
    assert ev.main(arguments(workspace)) == 1
    assert "t-220" in capsys.readouterr().err


def test_bad_run_counts_are_usage_errors(workspace):
    with pytest.raises(SystemExit) as stop:
        ev.main(arguments(workspace, "--runs", "0"))
    assert stop.value.code == 2


def test_without_band_crops_the_baseline_says_how(workspace):
    shutil.rmtree(workspace / "colors")
    ev.main(arguments(workspace))
    classical = metrics(workspace)["variants"]["classical"]
    assert not classical["measured"]
    assert "make color-crops" in classical["missing"]


# --- Pieces ---------------------------------------------------------------------------


def test_to_case_matches_the_box_read_to_a_labelled_box():
    truth = truth_from_colors(colors(YVRG))
    photo = ev.Photo(
        "p",
        ev.Path("p.png"),
        ev.TEST,
        np.array([[0, 0, 10, 10], [100, 100, 150, 120]], dtype=float),
        (None, truth),
        {"set": ev.TEST},
    )
    assert not photo.labelled

    class Result:
        box = (101.0, 99.0, 151.0, 121.0)
        decoded = None
        failure = None
        ok = False
        confidence = None

    case = ev.to_case(photo, Result())
    assert case.on_resistor is True
    assert case.truth == truth
    Result.box = (300.0, 300.0, 320.0, 310.0)
    assert ev.to_case(photo, Result()).on_resistor is False


def test_a_photo_without_boxes_reads_nothing_as_on_a_resistor():
    photo = ev.Photo("n", ev.Path("n.png"), ev.TEST, np.zeros((0, 4)), (), {})

    class Result:
        box = (1.0, 1.0, 5.0, 5.0)
        decoded = None
        failure = None
        ok = False
        confidence = None

    case = ev.to_case(photo, Result())
    assert (case.has_resistor, case.found, case.on_resistor) == (False, True, False)


def test_the_gpu_record_says_why_it_was_not_timed():
    assert "no NVIDIA GPU" in ev.gpu_record(None, [])["missing"]
    text = ev.gpu_record("GPU X", ["CPUExecutionProvider"])["missing"]
    assert "GPU X is present" in text
    assert "CPUExecutionProvider" in text


def test_gpu_name_without_nvidia_smi(monkeypatch):
    monkeypatch.setattr(ev.shutil, "which", lambda name: None)
    assert ev.gpu_name() is None


def test_gpu_name_when_nvidia_smi_fails(monkeypatch):
    monkeypatch.setattr(ev.shutil, "which", lambda name: "nvidia-smi")

    def fail(*args, **kwargs):
        raise ev.subprocess.CalledProcessError(1, "nvidia-smi")

    monkeypatch.setattr(ev.subprocess, "run", fail)
    assert ev.gpu_name() is None


def test_gpu_name_reads_the_first_gpu(monkeypatch):
    monkeypatch.setattr(ev.shutil, "which", lambda name: "nvidia-smi")

    class Done:
        stdout = "GPU A\nGPU B\n"

    monkeypatch.setattr(ev.subprocess, "run", lambda *a, **k: Done())
    assert ev.gpu_name() == "GPU A"


def test_truth_text():
    assert ev.truth_text(None) == "not labelled"
    both = truth_from_colors(colors("brown black black red brown"))
    assert ev.truth_text(both) == "10 kΩ ±1% or 120 Ω ±1%"


def test_reading_color_labels_tolerates_a_missing_file(tmp_path):
    assert ev.read_color_labels(tmp_path / "colors.csv") == ({}, [])


def test_reading_sources_tolerates_a_missing_manifest(tmp_path):
    assert ev.read_sources(tmp_path / "manifest.csv") == {}


def test_settings_are_the_defaults_in_the_record(workspace):
    ev.main(arguments(workspace))
    settings = metrics(workspace)["settings"]
    assert settings["detector_confidence"] == PipelineSettings().detector_confidence
    assert settings["e_series_prior"] is True


# --- The report's helpers -------------------------------------------------------------


def test_card_markers_are_checked():
    er.check_card(CARD)
    for bad in ("# Card\n", CARD + er.CARD_START, f"{er.CARD_END}\n{er.CARD_START}\n"):
        with pytest.raises(ValueError, match="markers"):
            er.check_card(bad)


def test_tables_align_numbers_right_and_text_left():
    lines = er.table(["Name", "Count", "Note"], [["a", 1, "x"], ["b", "2.5%", ""]])
    assert lines[1] == "| --- | --: | --- |"


@pytest.mark.parametrize(
    ("count", "word", "text"),
    [(1, "band", "1 band"), (2, "band", "2 bands"), (3, "box", "3 boxes")],
)
def test_plural(count, word, text):
    assert er.plural(count, word) == text


def test_formatting_helpers():
    assert er.pct(None) == "n/a"
    assert er.pct(0.4567) == "45.7%"
    assert er.of(0, 0, None) == "n/a"
    assert er.of(2, 5, 0.4) == "2 of 5 (40.0%)"
    assert not er.measured(None)
    assert not er.measured({"measured": False, "missing": "x"})
    assert er.why({"measured": False, "missing": "x"}) == "not measurable: x"
    assert er.threading_text(0, True) == "ONNX Runtime's thread count, spinning on"
    assert er.threading_text(1, False) == "1 thread, spinning off"
    assert er.threading_text(4, False) == "4 threads, spinning off"


def failure_item(**changes):
    item = {
        "rank": 1,
        "set": ev.TEST,
        "photo": "p",
        "outcome": "no value",
        "stopped_at": "too few bands",
        "predicted": None,
        "true": "not labelled",
        "box": [10.0, 10.0, 60.0, 40.0],
        "labelled_boxes": [[10.0, 10.0, 60.0, 40.0]],
        "bands": [],
    }
    return {**item, **changes}


def test_a_box_outside_the_area_shown_stays_in_its_tile(tmp_path):
    path = tmp_path / "p.png"
    Image.new("RGB", (600, 400), GROUND).save(path)
    # The second labelled box is far from the box read, so outside the area
    # shown; drawn on the sheet, it would land in the empty columns.
    item = failure_item(labelled_boxes=[[10.0, 10.0, 60.0, 40.0], [200, 20, 260, 50]])
    record = {"failures": {"items": [item], "total": 1}}
    with Image.open(io.BytesIO(er.failures_png(record, {"p": path}))) as figure:
        pixels = np.asarray(figure.convert("RGB"))
    empty = pixels[er.HEADER :, er.GAP + er.TILE[0] + er.GAP :]
    assert (empty == ImageColor.getrgb(er.GROUND)).all()


def test_a_missing_photo_leaves_an_empty_tile(tmp_path):
    record = {"failures": {"items": [failure_item()], "total": 1}}
    with Image.open(io.BytesIO(er.failures_png(record, {}))) as figure:
        assert figure.width == er.GAP + er.COLUMNS * (er.TILE[0] + er.GAP)


@pytest.mark.parametrize(
    ("bands", "text"),
    [
        ([], "none found"),
        (
            [{"score": 0.91, "top": []}, {"score": 0.5, "top": []}],
            "2 found (scores 0.91 0.50), colors not classified",
        ),
        (
            [{"score": 0.9, "top": [["red", 0.8], ["brown", 0.1]]}],
            "red 0.80",
        ),
    ],
)
def test_band_captions_say_when_colors_were_not_classified(bands, text):
    assert er._bands_caption(bands) == text
