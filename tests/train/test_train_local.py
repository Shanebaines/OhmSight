"""Tests for ohmsight.train.local: profiles, data, benchmark and train-local.

The profile tests read the real files in configs/local/. The benchmark and
the stages are tested with stand-in trainers and launchers; the launcher and
the log tee are tested with tiny Python processes. The real runs are
`make benchmark-local` and `make train-local`.
"""

import csv
import dataclasses
import io
import json
import os
import shutil
import subprocess
import sys
import time
import types
from contextlib import contextmanager
from pathlib import Path

import pytest
import yaml

from ohmsight.train import local
from ohmsight.train.bands import BandsConfig
from ohmsight.train.color import ColorConfig
from ohmsight.train.common import (
    CONFIG_DIR,
    ConfigError,
    Device,
    config_dict,
    load_config,
)
from ohmsight.train.detector import DetectorConfig
from ohmsight.train.local import (
    HARDWARE_SETTINGS,
    MODELS,
    STAGES,
    DataState,
    GpuMemory,
    LocalTrainingError,
    Timing,
    benchmark,
    benchmark_config,
    check_profile_config,
    data_state,
    last_epoch_seconds,
    load_profile,
    prepare_data,
    profile_path,
    report,
    write_benchmark,
)

GPU = Device("cuda:0", "Test GPU, 4.0 GiB")
CPU = Device("cpu", "CPU", "no CUDA GPU was found")


# --- The shipped profiles ------------------------------------------------------------


@pytest.mark.parametrize("name", ["gpu", "cpu"])
def test_the_shipped_profiles_load_and_follow_the_rules(name):
    profile = load_profile(name, platform="win32")
    for model in MODELS:
        config = profile.config(model)
        assert config.device == ("cuda" if name == "gpu" else "cpu")
        assert config.amp is (name == "gpu")  # mixed precision on the GPU only
        assert config.workers == 0  # Windows
        assert config.seed == 0
    assert profile.detector.imgsz == (640 if name == "gpu" else 416)
    assert profile.detector.model == "yolo11n"


@pytest.mark.parametrize("name", ["gpu", "cpu"])
def test_the_profiles_keep_the_color_safe_settings_of_the_base_configs(name):
    profile = load_profile(name)
    base = {
        "detector": load_config("detector", DetectorConfig),
        "bands": load_config("bands", BandsConfig),
        "color": load_config("color", ColorConfig),
    }
    for model in MODELS:
        mine = dataclasses.asdict(profile.config(model))
        theirs = dataclasses.asdict(base[model])
        for key in set(mine) - HARDWARE_SETTINGS:
            assert mine[key] == theirs[key], (model, key)
    assert profile.detector.augment.hsv_h <= 1 / 180
    assert profile.color.augment == "augment"
    assert profile.detector.exclude == base["detector"].exclude


def test_the_gpu_profile_is_larger_than_the_cpu_profile():
    gpu, cpu = load_profile("gpu"), load_profile("cpu")
    assert gpu.detector.imgsz > cpu.detector.imgsz
    assert gpu.bands.imgsz > cpu.bands.imgsz
    assert gpu.color.batch > cpu.color.batch


def test_an_unknown_profile_is_refused():
    with pytest.raises(ConfigError, match="profile must be one of gpu, cpu"):
        load_profile("tpu")


def copy_profiles(tmp_path):
    folder = tmp_path / "local"
    shutil.copytree(CONFIG_DIR / "local", folder)
    return folder


def edit(path, old, new):
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


@pytest.mark.parametrize(
    ("profile", "model", "old", "new", "message"),
    [
        ("gpu", "detector", "device: cuda", "device: cpu", "device must be cuda"),
        ("cpu", "color", "device: cpu", "device: cuda", "device must be cpu"),
        ("cpu", "bands", "amp: false", "amp: true", "mixed precision on the GPU"),
        ("gpu", "color", "amp: true", "amp: false", "amp must be true"),
        ("gpu", "bands", "workers: 0", "workers: 2", "workers must be 0 on Windows"),
        ("gpu", "detector", "hsv_h: 0.005", "hsv_h: 0.004", "augment differs"),
        ("cpu", "color", "white_balance: none", "white_balance: gray_world", "differs"),
        ("cpu", "detector", "  - datasets-62a244f20a87\n", "", "exclude differs"),
        ("gpu", "color", "lr: 0.001", "lr: 0.01", "lr differs"),
    ],
)
def test_a_profile_that_breaks_a_rule_is_refused(
    tmp_path, profile, model, old, new, message
):
    folder = copy_profiles(tmp_path)
    edit(profile_path(profile, model, folder), old, new)
    with pytest.raises(ConfigError, match=message):
        load_profile(profile, folder=folder, platform="win32")


def test_workers_may_be_above_zero_off_windows(tmp_path):
    folder = copy_profiles(tmp_path)
    edit(profile_path("gpu", "bands", folder), "workers: 0", "workers: 2")
    assert load_profile("gpu", folder=folder, platform="linux").bands.workers == 2


def test_a_missing_profile_file_is_reported(tmp_path):
    folder = copy_profiles(tmp_path)
    profile_path("cpu", "color", folder).unlink()
    with pytest.raises(ConfigError, match="not found"):
        load_profile("cpu", folder=folder)


def test_check_profile_config_names_the_settings_a_profile_may_change():
    base = ColorConfig()
    changed = dataclasses.replace(base, device="cpu", label_smoothing=0.2)
    with pytest.raises(ConfigError, match="may change only amp, batch, device"):
        check_profile_config("cpu", "color", changed, base, platform="linux")


# --- Device --------------------------------------------------------------------------


def test_the_machine_profile_follows_the_gpu(monkeypatch):
    monkeypatch.setattr(local, "select_device", lambda preference: GPU)
    assert local.machine_profile() == "gpu"
    local.check_device("gpu")
    monkeypatch.setattr(local, "select_device", lambda preference: CPU)
    assert local.machine_profile() == "cpu"
    local.check_device("cpu")
    with pytest.raises(LocalTrainingError, match="needs a CUDA GPU, but no CUDA GPU"):
        local.check_device("gpu")


# --- Data ----------------------------------------------------------------------------


def synth_config(tmp_path, count=3, seed=0):
    path = tmp_path / "synth.yaml"
    path.write_text(f"count: {count}\nseed: {seed}\n", encoding="utf-8")
    return path


def write(path, text=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def make_data(root, rows=3, seed=0):
    lines = ["image_id,seed"] + [f"synthetic-{i},{seed}" for i in range(rows)]
    synthetic = write(root / "synthetic" / "manifest.csv", "\n".join(lines) + "\n")
    bands = write(root / "derived" / "bands" / "synthetic" / "manifest.csv")
    colors = write(root / "derived" / "colors" / "manifest.csv")
    for number, path in enumerate((synthetic, bands, colors)):
        os.utime(path, (1_000_000 + number, 1_000_000 + number))
    return synthetic, bands, colors


def test_ready_data_needs_no_step(tmp_path):
    make_data(tmp_path / "data")
    state = data_state(tmp_path / "data", synth_config(tmp_path))
    assert state == DataState(3, 0, 3, True, True)
    assert state.steps() == []
    assert state.summary().endswith("ready")


def test_missing_data_makes_everything(tmp_path):
    state = data_state(tmp_path / "data", synth_config(tmp_path))
    assert state.synthetic == 0
    assert state.steps() == [
        "make_synthetic.py",
        "make_band_crops.py",
        "make_color_crops.py",
    ]
    assert "to make: make_synthetic.py" in state.summary()


@pytest.mark.parametrize(("rows", "seed"), [(2, 0), (3, 7)])
def test_fewer_images_or_another_seed_remake_everything(tmp_path, rows, seed):
    make_data(tmp_path / "data", rows=rows, seed=seed)
    state = data_state(tmp_path / "data", synth_config(tmp_path))
    assert state.steps()[0] == "make_synthetic.py"


def test_stale_crops_are_remade_from_the_first_stale_step(tmp_path):
    synthetic, bands, _ = make_data(tmp_path / "data")
    os.utime(synthetic, (2_000_000, 2_000_000))
    state = data_state(tmp_path / "data", synth_config(tmp_path))
    assert state.steps() == ["make_band_crops.py", "make_color_crops.py"]
    os.utime(bands, (3_000_000, 3_000_000))
    state = data_state(tmp_path / "data", synth_config(tmp_path))
    assert state.steps() == ["make_color_crops.py"]


def test_a_bad_synth_config_is_reported(tmp_path):
    with pytest.raises(ConfigError, match=r"synth\.yaml"):
        data_state(tmp_path / "data", synth_config(tmp_path, count=0))
    with pytest.raises(ConfigError, match=r"absent\.yaml"):
        data_state(tmp_path / "data", tmp_path / "absent.yaml")


def test_prepare_data_runs_each_script_in_order(tmp_path):
    commands, lines = [], []
    state = DataState(3, 0, 3, False, False)
    seconds = prepare_data(
        state,
        runner=lambda command: commands.append(command) or 0,
        scripts=tmp_path,
        log=lines.append,
    )
    assert seconds >= 0
    assert commands == [
        [sys.executable, str(tmp_path / "make_band_crops.py")],
        [sys.executable, str(tmp_path / "make_color_crops.py")],
    ]
    assert lines == [
        "Running scripts/make_band_crops.py ...",
        "Running scripts/make_color_crops.py ...",
    ]


def test_prepare_data_stops_at_a_failing_script(tmp_path):
    state = DataState(3, 0, 0, False, False)
    with pytest.raises(LocalTrainingError, match=r"make_synthetic\.py failed"):
        prepare_data(state, runner=lambda command: 2, log=lambda line: None)


def test_run_command_passes_the_exit_code():
    assert local.run_command([sys.executable, "-c", "raise SystemExit(3)"]) == 3


# --- Benchmark -----------------------------------------------------------------------


def test_last_epoch_seconds_reads_the_time_column(tmp_path):
    results = write(tmp_path / "results.csv", "epoch, time,x\n1, 10.5,0\n2, 21.25,0\n")
    assert last_epoch_seconds(results) == 21.25


@pytest.mark.parametrize("text", [None, "epoch,x\n1,2\n", "epoch,time\n"])
def test_last_epoch_seconds_without_a_time_is_an_error(tmp_path, text):
    results = tmp_path / "results.csv"
    if text is not None:
        write(results, text)
    with pytest.raises(LocalTrainingError, match="no epoch time"):
        last_epoch_seconds(results)


def test_the_benchmark_trains_one_epoch_with_mosaic_kept_on():
    profile = load_profile("gpu")
    detector = benchmark_config("detector", profile.detector)
    assert (detector.epochs, detector.augment.close_mosaic) == (1, 0)
    assert detector.augment.mosaic == profile.detector.augment.mosaic
    color = benchmark_config("color", profile.color)
    assert (color.epochs, color.batch) == (1, profile.color.batch)


class FakeMemory:
    def __init__(self, peak):
        self.peak, self.resets = peak, 0

    def reset(self):
        self.resets += 1

    def peak_gib(self):
        return self.peak


def fake_trainer(seconds):
    calls = []

    def train(model, config, runs, mlruns):
        calls.append((model, config, runs, mlruns))
        run_dir = runs / model / "20261216T000000Z"
        write(run_dir / "weights" / "best.pt", "w")
        write(run_dir / "results.csv", f"epoch,time\n1,{seconds[model]}\n")
        hardware = {"device_description": "Test GPU, 4.0 GiB"}
        write(run_dir / "run.json", json.dumps({"hardware": hardware}))
        return run_dir / "weights" / "best.pt"

    return train, calls


def test_benchmark_times_each_model_and_extrapolates(tmp_path):
    profile = load_profile("gpu")
    trainer, calls = fake_trainer({"detector": 20.0, "bands": 10.0, "color": 5.0})
    memory = FakeMemory(1.5)
    timings = benchmark(
        profile, runs=tmp_path, trainer=trainer, memory=memory, log=lambda line: None
    )
    assert [t.model for t in timings] == list(MODELS)
    assert memory.resets == 3
    assert [call[1].epochs for call in calls] == [1, 1, 1]
    assert calls[0][2:] == (tmp_path / "gpu", tmp_path / "gpu" / "mlruns")
    detector = timings[0]
    assert detector.epoch_seconds == 20.0
    assert detector.config.epochs == profile.detector.epochs  # the real cap
    assert detector.device == "Test GPU, 4.0 GiB"
    assert detector.peak_gpu_memory_gib == 1.5
    expected = detector.setup_seconds + profile.detector.epochs * 20.0
    assert detector.estimated_seconds == pytest.approx(expected)


def test_a_run_without_hardware_says_unknown(tmp_path):
    assert local._run_record(tmp_path) == "unknown"


def timing(model="detector", epochs=100, epoch=36.0, total=100.0, peak=None):
    config = dataclasses.replace(load_profile("gpu").config(model), epochs=epochs)
    return Timing(model, config, "Test GPU", total, epoch, peak, Path("b/detector/t1"))


def test_setup_time_never_goes_below_zero():
    assert timing(epoch=50.0, total=40.0).setup_seconds == 0.0


def test_the_benchmark_csv_has_one_row_per_model(tmp_path):
    out = tmp_path / "csv" / "benchmark_gpu.csv"
    write_benchmark(out, "gpu", [timing(peak=2.345), timing("color", epochs=60)])
    text = out.read_text(encoding="utf-8")
    assert text.startswith(",".join(local.BENCHMARK_COLUMNS) + "\n")
    rows = list(csv.DictReader(text.splitlines()))
    assert rows[0]["peak_gpu_memory_gib"] == "2.35"
    assert rows[0]["estimated_hours"] == "1.02"  # (64 + 100 * 36) / 3600
    assert rows[0]["amp"] == "true"
    assert rows[0]["run_id"] == "detector/t1"
    assert rows[1]["peak_gpu_memory_gib"] == ""


def test_timing_some_models_keeps_the_rows_of_the_others(tmp_path):
    out = tmp_path / "benchmark_gpu.csv"
    write_benchmark(out, "gpu", [timing("detector"), timing("color", epoch=5.0)])
    write_benchmark(out, "gpu", [timing("color", epoch=7.0)])
    rows = list(csv.DictReader(out.read_text(encoding="utf-8").splitlines()))
    assert [row["model"] for row in rows] == ["detector", "color"]
    assert rows[1]["epoch_seconds"] == "7.0"


def test_the_report_says_whether_it_fits_in_12_hours():
    within = report("gpu", [timing(peak=1.0)], data_seconds=120.0)
    assert "Data preparation took 2 min (done now)." in within
    assert within[-1] == "That is within 12 hours."
    over = report("cpu", [timing(epochs=1000, epoch=60.0)], data_seconds=None)
    assert "at most 16.7 hours" in over[-2]
    assert over[-1].startswith("That is over 12 hours")


def test_durations_read_naturally():
    assert local._duration(30) == "30 s"
    assert local._duration(600) == "10 min"
    assert local._duration(7200) == "2.0 h"


def test_gpu_memory_is_not_watched_when_disabled():
    memory = GpuMemory(enabled=False)
    memory.reset()
    assert memory.peak_gib() is None


def test_gpu_memory_reads_pytorch(monkeypatch):
    calls = []

    class Cuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def empty_cache():
            calls.append("empty")

        @staticmethod
        def reset_peak_memory_stats():
            calls.append("reset")

        @staticmethod
        def max_memory_reserved():
            return 2**30

    fake = type(sys)("torch")
    fake.cuda = Cuda
    monkeypatch.setitem(sys.modules, "torch", fake)
    memory = GpuMemory(enabled=True)
    memory.reset()
    assert calls == ["empty", "reset"]
    assert memory.peak_gib() == 1.0


def test_gpu_memory_is_not_watched_without_a_gpu(monkeypatch):
    fake = type(sys)("torch")
    fake.cuda = type("Cuda", (), {"is_available": staticmethod(lambda: False)})
    monkeypatch.setitem(sys.modules, "torch", fake)
    memory = GpuMemory(enabled=True)
    memory.reset()
    assert memory.peak_gib() is None


def test_train_model_calls_each_trainer(monkeypatch, tmp_path):
    from ohmsight.train import bands, color, detector

    seen = []
    for module in (detector, bands, color):
        monkeypatch.setattr(
            module,
            "train",
            lambda config, *, runs, mlruns, resume, on_start, name=module.__name__: (
                seen.append((name, resume, on_start)) or runs
            ),
        )
    for model in MODELS:
        local.train_model(model, None, tmp_path, tmp_path)
    local.train_model(
        "color", None, tmp_path, tmp_path, resume=tmp_path, on_start=print
    )
    assert seen == [
        ("ohmsight.train.detector", None, None),
        ("ohmsight.train.bands", None, None),
        ("ohmsight.train.color", None, None),
        ("ohmsight.train.color", tmp_path, print),
    ]


# --- make train-local: state, logs, stages -------------------------------------------


def test_the_state_starts_with_every_stage_pending(tmp_path):
    state = local.read_state(tmp_path / "state.json")
    assert state == {"stages": {stage: {"status": "pending"} for stage in STAGES}}


def test_update_stage_keeps_the_other_fields_and_stages(tmp_path):
    path = tmp_path / "state.json"
    local.update_stage(path, "detector", status="running", run_dir="runs/x")
    record = local.update_stage(path, "detector", best="best.pt")
    assert record == {"status": "running", "run_dir": "runs/x", "best": "best.pt"}
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["stages"]["detector"] == record
    assert saved["stages"]["data"] == {"status": "pending"}
    assert not list(tmp_path.glob("*.partial"))


@pytest.mark.parametrize(
    "text", ["{", "[]", '{"other": 1}', '{"stages": []}', '{"stages": {"data": 5}}']
)
def test_a_damaged_state_says_how_to_start_over(tmp_path, text):
    path = write(tmp_path / "state.json", text)
    with pytest.raises(LocalTrainingError, match="delete it to start over"):
        local.read_state(path)


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("plain", "plain"),
        ("\x1b[34m\x1b[1mtrain:\x1b[0m ok", "train: ok"),
        ("  1/9  10%\r  1/9  50%\r  1/9 100%", "  1/9 100%"),
        ("a Windows line\r", "a Windows line"),
    ],
)
def test_a_log_keeps_lines_without_colors_or_redrawn_progress(raw, clean):
    assert local.clean_line(raw) == clean


def test_the_tee_passes_output_on_and_logs_clean_lines():
    console, log = io.StringIO(), io.StringIO()
    tee = local.LogTee(console, log)
    data = "\x1b[32mEpoch 1\x1b[0m\r\nloading 10%\rloading 100%\nµm done".encode()
    for start in range(len(data)):  # byte by byte: split lines and characters
        tee.write(data[start : start + 1])
    tee.note("a note")
    tee.write(b"tail")
    tee.close()
    assert console.getvalue() == data.decode() + "\na note\ntail"
    assert log.getvalue() == "Epoch 1\nloading 100%\nµm done\na note\ntail\n"


def test_the_console_gets_what_its_encoding_can_show():
    raw = io.BytesIO()
    tee = local.LogTee(io.TextIOWrapper(raw, encoding="ascii"), io.StringIO())
    tee.write("µm ✓".encode())
    assert raw.getvalue() == b"?m ?"


class BrokenLog(io.StringIO):
    def write(self, text):
        raise OSError("the disk is full")


def test_the_tee_reads_to_the_end_even_when_the_log_fails():
    read, write_end = os.pipe()
    os.write(write_end, b"one\ntwo\n")
    os.close(write_end)
    console = io.StringIO()
    local.LogTee(console, BrokenLog()).copy(read)  # returns: never blocks the stage
    os.close(read)
    assert console.getvalue() == "one\ntwo\n"


def test_wait_for_returns_the_exit_code():
    process = subprocess.Popen([sys.executable, "-c", "raise SystemExit(4)"])
    assert local.wait_for(process, interval=0.05) == 4


def test_wait_for_gives_up_after_its_timeout():
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        with pytest.raises(TimeoutError, match="still running"):
            local.wait_for(process, timeout=0.2, interval=0.05)
    finally:
        process.kill()
        process.wait()


CHILD = "import sys; print('hello'); print('loading 50%\\rloading 100%'); sys.exit(3)"


def test_launch_tees_the_output_and_passes_the_exit_code(tmp_path):
    console = io.StringIO()
    log = tmp_path / "logs" / "stage.log"
    command = [sys.executable, "-c", CHILD]
    code = local.launch(command, log, console=console, env=local.child_environment())
    assert code == 3
    assert "hello" in console.getvalue()
    assert log.read_text(encoding="utf-8") == "hello\nloading 100%\n"


def test_launch_lets_a_stage_stop_after_ctrl_c(tmp_path):
    calls = []

    def wait(process, timeout=None):
        calls.append(timeout)
        if timeout is None:
            raise KeyboardInterrupt  # Ctrl+C while the stage runs
        return local.wait_for(process, timeout, interval=0.05)

    log = tmp_path / "stage.log"
    command = [sys.executable, "-c", "print('saved')"]
    code = local.launch(command, log, console=io.StringIO(), wait=wait, grace=30)
    assert code == local.INTERRUPTED
    assert calls == [None, 30]
    text = log.read_text(encoding="utf-8")
    assert "Ctrl+C: the stage is stopping" in text
    assert "saved" in text


@pytest.mark.parametrize("second", [KeyboardInterrupt, TimeoutError])
def test_launch_kills_a_stage_that_does_not_stop(tmp_path, second):
    def wait(process, timeout=None):
        if timeout is None:
            raise KeyboardInterrupt
        raise second

    command = [sys.executable, "-c", "import time; time.sleep(60)"]
    started = time.monotonic()
    code = local.launch(
        command, tmp_path / "stage.log", console=io.StringIO(), wait=wait
    )
    assert code == local.INTERRUPTED
    assert time.monotonic() - started < 30  # killed, not waited for


def test_a_stage_runs_as_its_own_process_with_unbuffered_utf8_output():
    command = local.stage_command("bands", "gpu")
    assert command[0] == sys.executable
    assert command[1:] == [
        "-m",
        "ohmsight.train.local",
        "stage",
        "bands",
        "--profile",
        "gpu",
    ]
    assert local.child_environment({"PATH": "bin"}) == {
        "PATH": "bin",
        "PYTHONUNBUFFERED": "1",
        "PYTHONIOENCODING": "utf-8",
        "YOLO_AUTOINSTALL": "false",
    }
    assert (
        local.child_environment({"YOLO_AUTOINSTALL": "true"})["YOLO_AUTOINSTALL"]
        == "true"
    )
    assert local.child_environment()["PYTHONUNBUFFERED"] == "1"


class FakeLauncher:
    """Runs no process: records the stages and returns their exit codes."""

    def __init__(self, codes=None):
        self.codes = codes or {}
        self.calls = []

    def __call__(self, stage, log):
        self.calls.append(stage)
        assert log.read_text(encoding="utf-8").startswith(f"=== {stage}, profile")
        return self.codes.get(stage, 0)


def ticking(step=30.0):
    ticks = iter(range(10_000))
    return lambda: next(ticks) * step


def test_run_trains_every_stage_in_order_and_records_it(tmp_path):
    launcher, lines = FakeLauncher(), []
    code = local.run_stages(
        "gpu", folder=tmp_path, launcher=launcher, log=lines.append, clock=ticking()
    )
    assert code == 0
    assert launcher.calls == list(STAGES)
    stages = local.read_state(tmp_path / "state.json")["stages"]
    for stage in STAGES:
        record = stages[stage]
        assert (record["status"], record["attempts"], record["seconds"]) == (
            "done",
            1,
            30.0,
        )
        assert record["started"] <= record["finished"]
    assert lines[0] == "Stages: " + ", ".join(f"{s} (pending)" for s in STAGES)
    assert "=== [2/4] detector, profile gpu, attempt 1 ===" in lines
    assert f"Log: {tmp_path / 'logs' / 'detector.log'}" in lines
    assert "[4/4] color: done in 30 s" in lines
    assert "All stages are done:" in lines
    assert lines[-4:-1] == [
        "  make csv",
        "  make export-onnx DETECTOR=... BANDS=... COLOR=... (each a run's"
        " weights/best.pt)",
        "  make parity",
    ]
    assert (
        lines[-1] == f"To train again from the start, delete {tmp_path / 'state.json'}."
    )


def test_a_stopped_run_goes_on_where_it_stopped(tmp_path):
    first = FakeLauncher({"bands": local.INTERRUPTED})
    lines = []
    code = local.run_stages(
        "gpu", folder=tmp_path, launcher=first, log=lines.append, clock=ticking()
    )
    assert code == local.INTERRUPTED
    assert first.calls == ["data", "detector", "bands"]
    assert "Run the same command again" in lines[-1]
    path = tmp_path / "state.json"
    stages = local.read_state(path)["stages"]
    assert [stages[s]["status"] for s in STAGES] == [
        "done",
        "done",
        "interrupted",
        "pending",
    ]
    run_dir = tmp_path / "runs" / "bands" / "20261216T000000Z"
    local.update_stage(path, "bands", run_dir=str(run_dir))
    local.update_stage(path, "detector", best=str(tmp_path / "best.pt"))

    second, lines = FakeLauncher(), []
    code = local.run_stages(
        "gpu", folder=tmp_path, launcher=second, log=lines.append, clock=ticking()
    )
    assert code == 0
    assert second.calls == ["bands", "color"]  # finished stages are skipped
    assert "bands (interrupted, continues " in lines[0]
    assert "[1/4] data: done already, skipped" in lines
    assert "=== [3/4] bands, profile gpu, attempt 2 ===" in lines
    bands = local.read_state(path)["stages"]["bands"]
    assert (bands["status"], bands["attempts"], bands["seconds"]) == ("done", 2, 60.0)
    assert any(line.startswith("  detector") and "best.pt" in line for line in lines)
    log = (tmp_path / "logs" / "bands.log").read_text(encoding="utf-8")
    assert "attempt 1" in log
    assert "attempt 2" in log  # one log per stage, over every attempt


def test_the_summary_gives_the_export_command_with_the_best_weights(tmp_path):
    stages = {stage: {"status": "done", "seconds": 60.0} for stage in STAGES}
    for model in MODELS:
        stages[model]["best"] = str(tmp_path / model / "weights" / "best.pt")
    lines = local.summary({"stages": stages}, tmp_path / "state.json")
    assert lines[2] == "  data         60 s"
    assert lines[3].endswith((tmp_path / "detector" / "weights" / "best.pt").as_posix())
    command = next(line for line in lines if "make export-onnx" in line)
    weights = {
        model: (tmp_path / model / "weights" / "best.pt").as_posix() for model in MODELS
    }
    assert command == (
        f'  make export-onnx DETECTOR="{weights["detector"]}"'
        f' BANDS="{weights["bands"]}" COLOR="{weights["color"]}"'
    )


def test_a_failed_stage_stops_the_run_and_names_its_log(tmp_path):
    launcher, lines = FakeLauncher({"detector": 1}), []
    code = local.run_stages("cpu", folder=tmp_path, launcher=launcher, log=lines.append)
    assert code == 1
    assert launcher.calls == ["data", "detector"]
    stages = local.read_state(tmp_path / "state.json")["stages"]
    assert stages["detector"]["status"] == "failed"
    assert "detector failed (exit code 1)" in lines[-1]
    assert str(tmp_path / "logs" / "detector.log") in lines[-1]


@contextmanager
def awake(value):
    yield value


def test_keep_awake_does_nothing_off_windows():
    with local.keep_awake("linux") as blocked:
        assert blocked is False


def test_keep_awake_blocks_sleep_on_windows_until_the_end(monkeypatch):
    import ctypes

    calls = []
    kernel = types.SimpleNamespace(
        SetThreadExecutionState=lambda flags: calls.append(flags) or 1
    )
    monkeypatch.setattr(
        ctypes, "windll", types.SimpleNamespace(kernel32=kernel), raising=False
    )
    with local.keep_awake("win32") as blocked:
        assert blocked is True
        assert calls == [0x80000001]  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    assert calls == [0x80000001, 0x80000000]  # back to normal


def test_a_run_is_resumable_once_it_saved_a_checkpoint(tmp_path):
    assert not local.resumable("detector", tmp_path)
    write(tmp_path / "weights" / "last.pt")
    assert local.resumable("detector", tmp_path)
    assert local.resumable("bands", tmp_path)
    assert not local.resumable("color", tmp_path)
    write(tmp_path / "weights" / "resume.pt")
    assert local.resumable("color", tmp_path)


def test_the_data_stage_makes_only_what_is_missing(monkeypatch):
    lines = []
    monkeypatch.setattr(local, "data_state", lambda: DataState(3, 0, 0, True, True))
    monkeypatch.setattr(local, "prepare_data", lambda state, log: 12.0)
    local.run_data_stage(lines.append)
    assert lines[0].startswith("Data: 0 of 3 synthetic images")
    assert lines[1] == "Data made in 12 s."
    monkeypatch.setattr(local, "data_state", lambda: DataState(3, 0, 3, True, True))
    lines.clear()
    local.run_data_stage(lines.append)
    assert lines[-1] == "Nothing to make."


class FakeTrainer:
    """Trains nothing: makes the run folder and reports it, like train_model."""

    def __init__(self):
        self.calls = []

    def __call__(self, model, config, runs, mlruns, *, resume=None, on_start=None):
        self.calls.append((model, config, resume))
        run_dir = resume or runs / model / "20261216T000000Z"
        run_dir.mkdir(parents=True, exist_ok=True)
        on_start(run_dir)
        return run_dir / "weights" / "best.pt"


def stage(model, folder, trainer, tmp_path, lines=None):
    return local.run_model_stage(
        model,
        load_profile("cpu", platform="win32"),
        folder=folder,
        trainer=trainer,
        runs=tmp_path / "runs",
        mlruns=tmp_path / "mlruns",
        log=(lines if lines is not None else []).append,
    )


def test_a_model_stage_trains_a_new_run_and_records_its_folder(tmp_path):
    folder, trainer, lines = tmp_path / "local", FakeTrainer(), []
    best = stage("bands", folder, trainer, tmp_path, lines)
    profile = load_profile("cpu", platform="win32")
    assert trainer.calls == [("bands", profile.bands, None)]
    record = local.read_state(folder / "state.json")["stages"]["bands"]
    assert record["run_dir"] == str(best.parent.parent)
    assert record["best"] == str(best)
    assert lines[0].startswith("Settings: ")
    assert "imgsz 256, batch 32, up to 60 epochs (patience 15)" in lines[0]
    assert lines[0].endswith("device cpu, mixed precision off")


def test_a_model_stage_continues_its_run_with_the_runs_own_config(tmp_path):
    folder = tmp_path / "local"
    run_dir = tmp_path / "runs" / "color" / "20261216T000000Z"
    config = dataclasses.replace(load_profile("cpu", platform="win32").color, epochs=7)
    write(run_dir / "config.yaml", yaml.safe_dump(config_dict(config)))
    write(run_dir / "weights" / "resume.pt")
    local.update_stage(
        folder / "state.json", "color", status="interrupted", run_dir=str(run_dir)
    )
    trainer = FakeTrainer()
    best = stage("color", folder, trainer, tmp_path)
    assert trainer.calls == [("color", config, run_dir)]
    assert best == run_dir / "weights" / "best.pt"


def test_a_run_stopped_before_its_first_epoch_starts_again(tmp_path):
    folder, trainer, lines = tmp_path / "local", FakeTrainer(), []
    stopped = tmp_path / "runs" / "detector" / "20261215T000000Z"
    local.update_stage(folder / "state.json", "detector", run_dir=str(stopped))
    stage("detector", folder, trainer, tmp_path, lines)
    [(_, _, resume)] = trainer.calls
    assert resume is None
    assert lines[0].endswith(
        "stopped before its first epoch ended: starting a new run."
    )
    record = local.read_state(folder / "state.json")["stages"]["detector"]
    assert record["run_dir"] != str(stopped)


# --- Command line --------------------------------------------------------------------


def test_main_benchmarks_and_saves_the_csv(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(local, "select_device", lambda preference: GPU)
    monkeypatch.setattr(local, "data_state", lambda: DataState(3, 0, 0, True, True))
    monkeypatch.setattr(local, "prepare_data", lambda state: 42.0)
    monkeypatch.setattr(local, "CSV_DIR", tmp_path)
    monkeypatch.setattr(
        local,
        "benchmark",
        lambda profile, models: [timing()],
    )
    assert local.main(["benchmark", "--models", "detector"]) == 0
    out = capsys.readouterr().out
    assert "Working folder:" in out
    assert "Data: 0 of 3 synthetic images" in out
    assert "Data preparation took 42 s" in out
    assert (tmp_path / "benchmark_gpu.csv").is_file()


def test_main_reports_a_missing_gpu(monkeypatch, capsys):
    monkeypatch.setattr(local, "select_device", lambda preference: CPU)
    assert local.main(["benchmark", "--profile", "gpu"]) == 1
    assert "the gpu profile needs a CUDA GPU" in capsys.readouterr().err


def test_main_skips_ready_data(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(local, "data_state", lambda: DataState(3, 0, 3, True, True))
    monkeypatch.setattr(local, "CSV_DIR", tmp_path)
    monkeypatch.setattr(local, "benchmark", lambda profile, models: [timing()])
    assert local.main(["benchmark", "--profile", "cpu"]) == 0
    assert "Data preparation" not in capsys.readouterr().out


def test_main_run_trains_every_stage_with_the_profile(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(local, "LOCAL_DIR", tmp_path)
    monkeypatch.setattr(local, "keep_awake", lambda: awake(True))
    launched = []
    monkeypatch.setattr(
        local, "launch", lambda command, log, *, env: launched.append(command) or 0
    )
    assert local.main(["run", "--profile", "cpu"]) == 0
    assert [command[4] for command in launched] == list(STAGES)
    assert {command[-1] for command in launched} == {"cpu"}
    out = capsys.readouterr().out
    assert "Working folder:" in out
    assert "The test split is never used" in out
    assert "Sleep is blocked while training runs" in out
    assert (tmp_path / "cpu" / "state.json").is_file()


def test_main_run_stops_cleanly_on_ctrl_c(monkeypatch, tmp_path, capsys):
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(local, "LOCAL_DIR", tmp_path)
    monkeypatch.setattr(local, "keep_awake", lambda: awake(False))
    monkeypatch.setattr(local, "run_stages", interrupted)
    assert local.main(["run", "--profile", "cpu"]) == local.INTERRUPTED
    out = capsys.readouterr().out
    assert "Sleep is not blocked" in out
    assert "Stopped. Run the same command again" in out


def test_main_run_reports_a_damaged_state(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(local, "LOCAL_DIR", tmp_path)
    monkeypatch.setattr(local, "keep_awake", lambda: awake(True))
    write(tmp_path / "cpu" / "state.json", "{")
    assert local.main(["run", "--profile", "cpu"]) == 1
    assert "delete it to start over" in capsys.readouterr().err


def test_main_run_needs_a_gpu_for_the_gpu_profile(monkeypatch, capsys):
    monkeypatch.setattr(local, "select_device", lambda preference: CPU)
    assert local.main(["run", "--profile", "gpu"]) == 1
    assert "the gpu profile needs a CUDA GPU" in capsys.readouterr().err


def test_main_stage_runs_one_stage(monkeypatch, tmp_path):
    monkeypatch.setattr(local, "LOCAL_DIR", tmp_path)
    seen = []
    monkeypatch.setattr(local, "run_data_stage", lambda: seen.append("data"))
    monkeypatch.setattr(
        local,
        "run_model_stage",
        lambda model, profile, *, folder: seen.append((model, profile.name, folder)),
    )
    assert local.main(["stage", "data", "--profile", "cpu"]) == 0
    assert local.main(["stage", "color", "--profile", "cpu"]) == 0
    assert seen == ["data", ("color", "cpu", tmp_path / "cpu")]


@pytest.mark.parametrize(
    ("error", "code", "message"),
    [
        (KeyboardInterrupt, 130, "Interrupted: the last finished epoch is saved."),
        (LocalTrainingError("boom"), 1, "ERROR: boom"),
    ],
)
def test_main_stage_reports_a_stop_or_a_failure(
    monkeypatch, capsys, error, code, message
):
    def fail():
        raise error

    monkeypatch.setattr(local, "run_data_stage", fail)
    assert local.main(["stage", "data", "--profile", "cpu"]) == code
    assert message in capsys.readouterr().err
