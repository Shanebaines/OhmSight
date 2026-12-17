"""Tests for ohmsight.runtime.onnx_models with stub sessions and hand-worked numbers.

Stub sessions stand in for ONNX Runtime, so these run without it. Where
OpenCV, Ultralytics, torchvision or ONNX are installed (the train group), the
letterbox, the box mapping and NMS are also compared with theirs, and a tiny
ONNX file is opened for real.
"""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from ohmsight.color import CLASSES
from ohmsight.color.calibration import softmax
from ohmsight.color.whitebalance import NO_GAINS
from ohmsight.runtime import onnx_models as om

COLOR_NAMES = [str(color) for color in CLASSES]


class StubSession:
    """Returns ``output(feed)`` and records every run."""

    def __init__(self, output):
        self.output = output
        self.calls = []

    def run(self, names, feed):
        self.calls.append((names, feed))
        (inputs,) = feed.values()
        return [self.output(inputs)]


def yolo_entry(**changes):
    entry = {
        "file": "detector.onnx",
        "kind": "yolo",
        "version": "20261213T220621Z",
        "precision": "float32",
        "input": {"name": "images", "shape": [1, 3, 64, 96]},
        "output": {"name": "output0", "shape": [1, 5, 252]},
        "classes": ["resistor"],
        "sha256": "0" * 64,
        "training": {"run": "runs/detector/20261213T220621Z"},
    }
    entry.update(changes)
    return entry


def color_entry(**changes):
    entry = {
        "file": "color.onnx",
        "kind": "color",
        "version": "20261215T170905Z",
        "precision": "float32",
        "input": {"name": "images", "shape": ["batch", 3, 8, 8]},
        "output": {"name": "logits", "shape": ["batch", 12]},
        "classes": COLOR_NAMES,
        "temperature": 2.0,
        "white_balance": "none",
        "normalize": {"mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25]},
        "sha256": "0" * 64,
    }
    entry.update(changes)
    return entry


def write_manifest(folder, models, files=True):
    """Write a manifest; with ``files``, each model's file and its real hash."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, entry in models.items():
        if files:
            path = folder / entry["file"]
            path.write_bytes(f"model {name}".encode())
            entry["sha256"] = om.sha256(path)
    record = {"format": om.MANIFEST_FORMAT, "models": models}
    (folder / om.MANIFEST_FILE).write_text(json.dumps(record), encoding="utf-8")
    return folder


# --- The manifest --------------------------------------------------------------------


def test_the_manifest_describes_each_model(tmp_path):
    write_manifest(tmp_path, {"detector": yolo_entry(), "color": color_entry()})
    models = om.read_manifest(tmp_path)
    detector, color = models["detector"], models["color"]
    assert detector.path == tmp_path / "detector.onnx"
    assert detector.input_shape == (1, 3, 64, 96)
    assert detector.size == (96, 64)
    assert detector.classes == ("resistor",)
    assert detector.temperature is None
    assert detector.training["run"] == "runs/detector/20261213T220621Z"
    with pytest.raises(TypeError):
        detector.training["run"] = "elsewhere"
    assert color.input_shape == (None, 3, 8, 8)
    assert color.temperature == 2.0
    assert color.white_balance == "none"
    assert color.mean == (0.5, 0.5, 0.5)
    assert color.training == {}


def test_a_file_name_cannot_leave_the_models_folder(tmp_path):
    write_manifest(tmp_path, {"detector": yolo_entry(file="../../x.onnx")}, False)
    assert om.read_manifest(tmp_path)["detector"].path == tmp_path / "x.onnx"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (None, "make export-onnx"),
        ("{not json", "not valid JSON"),
        ('{"format": "other"}', "is not a ohmsight-models-1 manifest"),
        ('{"format": "ohmsight-models-1", "models": {}}', "lists no models"),
    ],
)
def test_a_missing_or_malformed_manifest_says_what_to_do(tmp_path, text, message):
    if text is not None:
        (tmp_path / om.MANIFEST_FILE).write_text(text, encoding="utf-8")
    with pytest.raises(om.ModelError, match=message):
        om.read_manifest(tmp_path)


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        (yolo_entry(kind=None) | {"kind": "seg"}, "kind must be one of yolo, color"),
        ({k: v for k, v in yolo_entry().items() if k != "file"}, "missing 'file'"),
        (yolo_entry(input={"name": "images", "shape": [1, 3, 64]}), "input shape"),
        (yolo_entry(input={"name": "x", "shape": [1, 1, 64, 64]}), "input shape"),
        (yolo_entry(input={"name": "x", "shape": [1, 3, "batch", 64]}), "shape"),
        (yolo_entry(input={"name": "x", "shape": [0, 3, 64, 64]}), "input shape"),
        (yolo_entry(input={"name": "x", "shape": [1, 3, 64, 0]}), "input shape"),
        (yolo_entry(classes=[]), "classes must not be empty"),
        (yolo_entry(white_balance="auto"), "unknown white_balance 'auto'"),
        (yolo_entry(input=None), "'NoneType' object is not subscriptable"),
        (color_entry(classes=["red"]), "the 12 colors in order"),
        (color_entry(temperature=None), "temperature must be a positive number"),
        (color_entry(temperature=-1), "temperature must be a positive number"),
        (color_entry(white_balance=None), "white_balance must be one of"),
        (color_entry(normalize=None), "normalize must give a mean"),
        (color_entry(normalize={"mean": [0.5] * 3, "std": [1, 0, 1]}), "positive"),
        (color_entry(normalize={"mean": [0.5] * 2, "std": [1] * 3}), "three numbers"),
        (color_entry(normalize={"mean": ["nan"] * 3, "std": [1] * 3}), "three"),
    ],
)
def test_a_bad_entry_names_the_model_and_the_problem(tmp_path, entry, message):
    write_manifest(tmp_path, {"m": entry}, files=False)
    with pytest.raises(om.ModelError, match="model 'm'") as raised:
        om.read_manifest(tmp_path)
    assert message in str(raised.value)


def test_the_file_must_be_the_one_the_manifest_describes(tmp_path):
    write_manifest(tmp_path, {"detector": yolo_entry()})
    info = om.read_manifest(tmp_path)["detector"]
    assert om.checked_file(info) == info.path
    info.path.write_bytes(b"retrained")
    with pytest.raises(om.ModelError, match="SHA-256 differs"):
        om.checked_file(info)
    info.path.unlink()
    with pytest.raises(om.ModelError, match="not found"):
        om.checked_file(info)


def test_load_opens_a_named_model_after_checking_it(tmp_path, monkeypatch):
    write_manifest(tmp_path, {"detector": yolo_entry(), "color": color_entry()})
    opened = []
    monkeypatch.setattr(om, "open_session", lambda path: opened.append(path) or "s")
    session, info = om.load(tmp_path, "color")
    assert (session, info.name, opened) == ("s", "color", [tmp_path / "color.onnx"])
    with pytest.raises(om.ModelError, match="no model 'bands'; it has color, detector"):
        om.load(tmp_path, "bands")


def test_without_onnxruntime_the_install_command_is_named(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(om.ModelError, match="make setup-train"):
        om.open_session(tmp_path / "model.onnx")


class FakeOptions:
    """Records what ``onnxruntime.SessionOptions`` is given."""

    def __init__(self):
        self.config = {}
        self.intra_op_num_threads = None
        self.log_severity_level = None

    def add_session_config_entry(self, key, value):
        self.config[key] = value


@pytest.fixture
def fake_runtime(monkeypatch):
    """A stand-in onnxruntime module; its ``opened`` lists each session's arguments."""
    opened = []

    def session(path, sess_options, providers):
        opened.append((path, sess_options, providers))
        return "session"

    runtime = SimpleNamespace(
        SessionOptions=FakeOptions, InferenceSession=session, opened=opened
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", runtime)
    return runtime


def test_models_open_on_the_cpu_with_idle_threads_sleeping(fake_runtime, tmp_path):
    assert (om.THREADING.threads, om.THREADING.spinning) == (0, False)
    assert om.open_session(tmp_path / "m.onnx") == "session"
    ((path, options, providers),) = fake_runtime.opened
    assert (path, providers) == (str(tmp_path / "m.onnx"), ["CPUExecutionProvider"])
    assert options.config == {"session.intra_op.allow_spinning": "0"}
    assert (options.intra_op_num_threads, options.log_severity_level) == (0, 3)


@pytest.mark.parametrize(
    ("threading", "threads", "spinning"),
    [(om.Threading(), 0, "0"), (om.Threading(threads=4, spinning=True), 4, "1")],
)
def test_the_options_follow_the_threading(fake_runtime, threading, threads, spinning):
    options = om.session_options(threading)
    assert options.intra_op_num_threads == threads
    assert options.config == {om.ALLOW_SPINNING: spinning}


def test_a_real_onnx_file_opens_and_runs(tmp_path):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [helper.make_node("Neg", ["images"], ["output0"])],
        "neg",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 2])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, tmp_path / "neg.onnx")
    session = om.open_session(tmp_path / "neg.onnx")
    (output,) = session.run(None, {"images": np.array([[1.0, -2.0]], np.float32)})
    assert output.tolist() == [[-1.0, 2.0]]
    options = session.get_session_options()
    assert options.get_session_config_entry(om.ALLOW_SPINNING) == "0"
    assert options.intra_op_num_threads == 0
    spinning = om.open_session(tmp_path / "neg.onnx", om.Threading(2, spinning=True))
    options = spinning.get_session_options()
    assert options.get_session_config_entry(om.ALLOW_SPINNING) == "1"
    assert options.intra_op_num_threads == 2


# --- Images --------------------------------------------------------------------------


def test_images_become_rgb_arrays():
    gray = Image.new("L", (3, 2), 7)
    assert om.rgb_array(gray).shape == (2, 3, 3)
    pixels = np.zeros((2, 3, 3), np.uint8)
    assert om.rgb_array(pixels) is pixels
    for bad in (np.zeros((2, 3), np.uint8), np.zeros((2, 3, 3), np.float32)):
        with pytest.raises(ValueError, match="RGB uint8"):
            om.rgb_array(bad)


def test_linear_resize_matches_hand_worked_values():
    row = np.array([[[0] * 3, [100] * 3]], dtype=np.uint8)  # 1 x 2
    # Doubling: centers at -0.25, 0.25, 0.75, 1.25 of the source.
    assert om.resize_linear(row, (4, 1))[0, :, 0].tolist() == [0, 25, 75, 100]
    four = np.array([[[0] * 3, [100] * 3, [200] * 3, [50] * 3]], dtype=np.uint8)
    # Halving: each output pixel is the mean of two source pixels.
    assert om.resize_linear(four, (2, 1))[0, :, 0].tolist() == [50, 125]
    same = om.resize_linear(four, (4, 1))
    assert np.array_equal(same, four)
    assert same is not four


def test_linear_resize_is_within_one_level_of_opencv():
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(0)
    for (height, width), size in [
        ((480, 640), (320, 240)),
        ((300, 400), (640, 480)),
        ((53, 117), (320, 145)),
        ((101, 77), (33, 51)),
    ]:
        image = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
        ours = om.resize_linear(image, size).astype(int)
        theirs = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR).astype(int)
        assert np.abs(ours - theirs).max() <= 1


def test_letterbox_geometry_matches_hand_worked_values():
    # 200 x 100 into 64 x 64: scale 0.32, 64 x 32, 16 rows of padding each side.
    box = om.letterbox_geometry((200, 100), (64, 64))
    assert (box.resized, box.left, box.top) == ((64, 32), 0, 16)
    # 100 x 33: scale 0.64, 64 x 21, 43 rows of padding: 21 above, 22 below.
    box = om.letterbox_geometry((100, 33), (64, 64))
    assert (box.resized, box.left, box.top) == ((64, 21), 0, 21)
    # A thin image keeps at least one pixel.
    assert om.letterbox_geometry((1000, 1), (64, 64)).resized == (64, 1)


def test_letterbox_pads_with_gray_and_scales_to_0_1():
    image = Image.new("RGB", (200, 100), (255, 0, 51))
    tensor, box = om.letterbox(image, (64, 64))
    assert tensor.shape == (3, 64, 64)
    assert tensor.dtype == np.float32
    assert tensor.flags["C_CONTIGUOUS"]
    gray = np.float32(114) / np.float32(255)
    assert np.all(tensor[:, :16] == gray)
    assert np.all(tensor[:, 48:] == gray)
    assert tensor[:, 16:48].reshape(3, -1).mean(axis=1).tolist() == pytest.approx(
        [1.0, 0.0, 0.2]
    )
    assert box.top == 16


def test_boxes_map_back_to_the_image_and_are_clipped():
    box = om.letterbox_geometry((200, 100), (64, 64))
    mapped = box.to_source([[0, 16, 64, 48], [32, 32, 40, 40], [-5, 0, 70, 60]])
    expected = [[0, 0, 200, 100], [100, 50, 125, 75], [0, 0, 200, 100]]
    assert np.allclose(mapped, expected)
    assert box.to_source(np.zeros((0, 4))).shape == (0, 4)


def test_letterbox_matches_ultralytics():
    augment = pytest.importorskip("ultralytics.data.augment")
    ops = pytest.importorskip("ultralytics.utils.ops")
    rng = np.random.default_rng(1)
    for (height, width), size in [
        ((480, 640), 640),
        ((106, 190), 320),
        ((83, 33), 320),
    ]:
        image = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
        ours, box = om.letterbox(image, (size, size))
        bgr = np.ascontiguousarray(image[..., ::-1])
        theirs = augment.LetterBox((size, size), auto=False)(image=bgr)
        theirs = theirs[..., ::-1].transpose(2, 0, 1).astype(np.float32) / 255
        assert ours.shape == theirs.shape
        assert np.abs(ours - theirs).max() <= 1 / 255 + 1e-6
        boxes = rng.uniform(-10, size + 10, (20, 4))
        boxes[:, 2:] = boxes[:, :2] + rng.uniform(1, 80, (20, 2))
        expected = ops.scale_boxes((size, size), boxes.copy(), (height, width))
        assert np.allclose(box.to_source(boxes), expected)


# --- NMS and YOLO decoding -----------------------------------------------------------


def test_nms_drops_boxes_that_overlap_a_better_one():
    boxes = [[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30]]
    scores = [0.9, 0.8, 0.7]  # the first two overlap with IoU 81/119 = 0.68
    assert om.nms(boxes, scores, 0.5).tolist() == [0, 2]
    assert om.nms(boxes, scores, 0.7).tolist() == [0, 1, 2]
    assert om.nms([[5, 5, 5, 5], [5, 5, 5, 5]], [0.5, 0.6], 0.5).tolist() == [1, 0]
    assert om.nms(np.zeros((0, 4)), [], 0.5).tolist() == []


def test_nms_matches_torchvision():
    torch = pytest.importorskip("torch")
    ops = pytest.importorskip("torchvision.ops")
    rng = np.random.default_rng(2)
    corner = rng.uniform(0, 100, (300, 2))
    boxes = np.concatenate([corner, corner + rng.uniform(5, 40, (300, 2))], axis=1)
    scores = rng.uniform(0, 1, 300)
    for iou in (0.3, 0.5, 0.7):
        expected = ops.nms(torch.tensor(boxes), torch.tensor(scores), iou).numpy()
        assert om.nms(boxes, scores, iou).tolist() == expected.tolist()


def raw_output(boxes, scores):
    """A YOLO output (4 + classes, anchors) from xywh boxes and class scores."""
    return np.concatenate([np.array(boxes, float).T, np.array(scores, float).T])


def test_decoding_keeps_confident_boxes_per_class():
    raw = raw_output(
        [[50, 50, 20, 10], [51, 50, 20, 10], [50, 50, 20, 10], [10, 10, 4, 4]],
        [[0.9, 0.1], [0.8, 0.0], [0.0, 0.7], [0.25, 0.2]],
    )
    boxes, scores, classes = om.decode_yolo(raw, confidence=0.25, iou=0.5)
    # Box 1 overlaps box 0 of the same class; box 2 is another class;
    # box 3 is not above 0.25.
    assert boxes.tolist() == [[40, 45, 60, 55], [40, 45, 60, 55]]
    assert scores.tolist() == [0.9, 0.7]
    assert classes.tolist() == [0, 1]
    assert classes.dtype == np.int64
    _, scores, _ = om.decode_yolo(raw, confidence=0.25, iou=0.5, max_detections=1)
    assert scores.tolist() == [0.9]
    empty = om.decode_yolo(raw, confidence=0.95)
    assert [part.shape for part in empty] == [(0, 4), (0,), (0,)]


def test_decoding_caps_the_boxes_going_into_nms(monkeypatch):
    monkeypatch.setattr(om, "MAX_NMS", 2)
    raw = raw_output(
        [[i * 20, 0, 5, 5] for i in range(4)], [[0.5], [0.9], [0.6], [0.8]]
    )
    _, scores, _ = om.decode_yolo(raw)
    assert scores.tolist() == [0.9, 0.8]


def test_decoding_rejects_other_shapes():
    with pytest.raises(ValueError, match="4 \\+ classes, anchors"):
        om.decode_yolo(np.zeros((4, 10)))


def test_decoding_matches_ultralytics():
    torch = pytest.importorskip("torch")
    nms_module = pytest.importorskip("ultralytics.utils.nms")
    rng = np.random.default_rng(3)
    xy = rng.uniform(0, 320, (2, 2100))
    wh = rng.uniform(2, 60, (2, 2100))
    scores = rng.uniform(0, 1, (2, 2100)) ** 4
    raw = np.concatenate([xy, wh, scores]).astype(np.float32)
    expected = nms_module.non_max_suppression(
        torch.from_numpy(raw[None]), conf_thres=0.25, iou_thres=0.7, max_det=300
    )[0].numpy()
    boxes, kept, classes = om.decode_yolo(raw, confidence=0.25, iou=0.7)
    assert np.allclose(boxes, expected[:, :4], atol=1e-3)
    assert np.allclose(kept, expected[:, 4], atol=1e-6)
    assert classes.tolist() == expected[:, 5].astype(int).tolist()


def yolo_info(tmp_path, **changes):
    write_manifest(tmp_path, {"detector": yolo_entry(**changes)}, files=False)
    return om.read_manifest(tmp_path)["detector"]


def test_yolo_predicts_boxes_in_image_pixels(tmp_path):
    # 192 x 128 into 96 x 64: scale 0.5, no padding.
    raw = raw_output([[48, 32, 20, 10], [10, 10, 4, 4]], [[0.9], [0.1]])[None]
    session = StubSession(lambda inputs: raw.astype(np.float32))
    model = om.YoloModel(session, yolo_info(tmp_path))
    boxes, scores = model.predict(Image.new("RGB", (192, 128), "white"))
    assert boxes.tolist() == [[76, 54, 116, 74]]
    assert scores.tolist() == pytest.approx([0.9])
    ((names, feed),) = session.calls
    assert names == ["output0"]
    assert feed["images"].shape == (1, 3, 64, 96)
    assert model.size == (96, 64)


def test_yolo_settings_are_checked(tmp_path):
    info = yolo_info(tmp_path)
    for settings in ({"confidence": 1.5}, {"iou": -0.1}, {"max_detections": 0}):
        with pytest.raises(ValueError):
            om.YoloModel(StubSession(None), info, **settings)
    with pytest.raises(om.ModelError, match="not a YOLO model"):
        om.YoloModel(StubSession(None), color_info(tmp_path / "c"))


def test_yolo_load_opens_the_named_model(tmp_path, monkeypatch):
    write_manifest(tmp_path, {"bands": yolo_entry(file="bands.onnx")})
    monkeypatch.setattr(om, "open_session", lambda path: StubSession(None))
    model = om.YoloModel.load(tmp_path, "bands", confidence=0.4, iou=0.6)
    assert (model.info.name, model.confidence, model.iou) == ("bands", 0.4, 0.6)
    assert model.max_detections == om.MAX_DETECTIONS


# --- Color ---------------------------------------------------------------------------


def color_info(tmp_path, **changes):
    write_manifest(tmp_path, {"color": color_entry(**changes)}, files=False)
    return om.read_manifest(tmp_path)["color"]


def mean_logits(inputs):
    """Logits that encode each crop's mean input value, to check order."""
    rows = np.zeros((len(inputs), 12), np.float32)
    rows[:, 0] = inputs.reshape(len(inputs), -1).mean(axis=1)
    return rows


def test_color_inputs_are_normalized_like_training(tmp_path):
    model = om.ColorModel(StubSession(mean_logits), color_info(tmp_path))
    crop = np.full((8, 8, 3), 128, np.uint8)
    inputs = model.inputs([crop, Image.fromarray(crop)], gains=(2.0, 1.0, 0.5))
    assert inputs.shape == (2, 3, 8, 8)
    assert inputs.dtype == np.float32
    # White balance none: the gains are ignored.
    expected = (np.float32(128) / np.float32(255) - np.float32(0.5)) / np.float32(0.25)
    assert np.all(inputs == expected)
    assert model.inputs([]).shape == (0, 3, 8, 8)


def test_gray_world_models_scale_crops_by_the_photo_gains(tmp_path):
    info = color_info(
        tmp_path,
        white_balance="gray_world",
        normalize={"mean": [0] * 3, "std": [1] * 3},
    )
    model = om.ColorModel(StubSession(mean_logits), info)
    crop = np.full((8, 8, 3), 100, np.uint8)
    inputs = model.inputs([crop], gains=(2.0, 1.0, 0.5))
    assert (inputs[0, :, 0, 0] * 255).round().tolist() == [200, 100, 50]
    assert np.all(model.inputs([crop], NO_GAINS) == np.float32(100) / 255)


def test_crops_of_another_size_are_resized_bicubic(tmp_path):
    model = om.ColorModel(StubSession(mean_logits), color_info(tmp_path))
    rng = np.random.default_rng(4)
    crop = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
    resized = np.asarray(Image.fromarray(crop).resize((8, 8), Image.Resampling.BICUBIC))
    assert np.array_equal(model.inputs([crop]), model.inputs([resized]))


def test_color_inputs_equal_the_training_inputs(tmp_path):
    from ohmsight.train.color import (
        IMAGENET_MEAN,
        IMAGENET_STD,
        BandRecord,
        load_band,
        to_input,
    )

    rng = np.random.default_rng(5)
    path = tmp_path / "band.png"
    Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)).save(path)
    record = BandRecord("b", path, "synthetic", "train", CLASSES[0], "i", (1.2, 1, 0.8))
    for white_balance in ("none", "gray_world"):
        info = color_info(
            tmp_path / white_balance,
            input={"name": "images", "shape": ["batch", 3, 64, 64]},
            white_balance=white_balance,
            normalize={"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
        )
        model = om.ColorModel(StubSession(mean_logits), info)
        expected = to_input(load_band(record, white_balance))
        assert np.array_equal(
            model.inputs([Image.open(path)], record.gains)[0], expected
        )


def test_probabilities_are_the_tempered_softmax_in_batches(tmp_path, monkeypatch):
    monkeypatch.setattr(om, "COLOR_BATCH", 2)
    session = StubSession(mean_logits)
    model = om.ColorModel(session, color_info(tmp_path))
    crops = [np.full((8, 8, 3), value, np.uint8) for value in (0, 50, 100, 150, 200)]
    logits = model.logits(crops)
    assert len(session.calls) == 3
    assert [len(feed["images"]) for _, feed in session.calls] == [2, 2, 1]
    assert np.all(np.diff(logits[:, 0]) > 0)  # crops kept their order
    probabilities = model.probabilities(crops)
    assert np.allclose(probabilities, softmax(logits, 2.0))
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert model.logits([]).shape == (0, 12)
    assert (model.temperature, model.white_balance, model.imgsz) == (2.0, "none", 8)


def test_a_color_model_needs_its_settings(tmp_path):
    info = color_info(tmp_path)
    with pytest.raises(om.ModelError, match="not a color model"):
        om.ColorModel(StubSession(None), yolo_info(tmp_path / "y"))
    incomplete = om.ModelInfo(**{**info.__dict__, "temperature": None})
    with pytest.raises(om.ModelError, match="temperature must be a positive number"):
        om.ColorModel(StubSession(None), incomplete)


def test_color_load_opens_the_named_model(tmp_path, monkeypatch):
    write_manifest(tmp_path, {"color_int8": color_entry(file="color_int8.onnx")})
    monkeypatch.setattr(om, "open_session", lambda path: StubSession(None))
    assert om.ColorModel.load(tmp_path, "color_int8").info.name == "color_int8"
    with pytest.raises(om.ModelError, match="no model 'color'"):
        om.ColorModel.load(tmp_path)
