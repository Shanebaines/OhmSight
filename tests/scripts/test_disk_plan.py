import subprocess
from pathlib import Path

import pytest

import disk_plan
from disk_plan import (
    ALLOWANCES,
    GB,
    MB,
    RUN_FACTOR,
    Need,
    data_need,
    drive_of,
    folder_size,
    judge,
    onnx_need,
    plan,
    pytorch_needs,
    run_need,
    uv_cache_dir,
    wanted_images,
)
from ohmsight.paths import Workdir


def write(path, size):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    return path


def test_folder_size_counts_every_file(tmp_path):
    write(tmp_path / "a" / "one.bin", 10)
    write(tmp_path / "a" / "b" / "two.bin", 5)
    assert folder_size(tmp_path / "a") == 15
    assert folder_size(tmp_path / "missing") == 0


def test_the_synth_config_gives_the_image_count(tmp_path):
    config = tmp_path / "synth.yaml"
    config.write_text("count: 120\n", encoding="utf-8")
    assert wanted_images(config) == 120
    config.write_text("", encoding="utf-8")
    assert wanted_images(config) == 2000


def make_synthetic(data, rows, size_each):
    lines = ["image_id"] + [f"s{i}" for i in range(rows)]
    manifest = data / "synthetic" / "manifest.csv"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    write(data / "synthetic" / "detection" / "a.png", rows * size_each)
    return manifest.stat().st_size


def test_the_data_need_is_measured_per_image(tmp_path):
    data = tmp_path / "data"
    manifest_bytes = make_synthetic(data, rows=10, size_each=1000)
    now = 10 * 1000 + manifest_bytes
    need = data_need(data, wanted=40)
    assert need.bytes == pytest.approx(40 * now / 10 - now)
    assert need.stage == "data"
    assert "measured" in need.basis


def test_without_images_the_data_need_is_an_allowance(tmp_path):
    need = data_need(tmp_path / "data", wanted=100)
    assert need.bytes == 100 * ALLOWANCES["synthetic_image"]
    assert need.basis.startswith("100 synthetic images; allowance")


def test_enough_images_need_no_more_room(tmp_path):
    data = tmp_path / "data"
    make_synthetic(data, rows=10, size_each=1000)
    assert data_need(data, wanted=5).bytes == 0


def test_a_run_need_is_the_largest_earlier_run_times_the_factor(tmp_path):
    runs = tmp_path / "runs"
    for name, size in (("t1", 100), ("t2", 300)):
        write(runs / "bands" / name / "weights" / "best.pt", size)
        (runs / "bands" / name / "run.json").write_text("{}", encoding="utf-8")
    write(runs / "bands" / "not-a-run" / "big.bin", 10_000)
    need = run_need("bands", runs)
    assert need.bytes == (300 + 2) * RUN_FACTOR
    assert need.basis.startswith("measured")


def test_without_runs_the_need_is_an_allowance(tmp_path):
    need = run_need("color", tmp_path / "runs")
    assert need.bytes == ALLOWANCES["color"] * RUN_FACTOR
    assert need.basis.startswith("allowance")


def test_onnx_files_already_there_need_no_more_room(tmp_path):
    assert onnx_need(tmp_path).bytes == ALLOWANCES["onnx"]
    write(tmp_path / "detector.onnx", 10)
    assert onnx_need(tmp_path).bytes == 0
    assert onnx_need(tmp_path / "missing").bytes == ALLOWANCES["onnx"]


def test_uv_cache_dir_asks_uv_first(monkeypatch):
    assert uv_cache_dir(lambda command: "D:\\uv-cache\n") == Path("D:\\uv-cache")


def test_uv_cache_dir_falls_back_to_the_environment(monkeypatch):
    def missing(command):
        raise OSError("no uv")

    monkeypatch.setenv("UV_CACHE_DIR", "E:/cache")
    assert uv_cache_dir(missing) == Path("E:/cache")
    monkeypatch.delenv("UV_CACHE_DIR")
    monkeypatch.setenv("LOCALAPPDATA", "C:/Users/me/AppData/Local")
    assert uv_cache_dir(missing) == Path("C:/Users/me/AppData/Local/uv/cache")
    monkeypatch.delenv("LOCALAPPDATA")
    assert uv_cache_dir(missing) == Path.home() / ".cache" / "uv"


def test_uv_cache_dir_runs_uv(monkeypatch):
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="/tmp/uv\n")

    monkeypatch.setattr(disk_plan.subprocess, "run", run)
    assert uv_cache_dir() == Path("/tmp/uv")
    assert calls == [["uv", "cache", "dir"]]


def test_an_installed_pytorch_needs_nothing(tmp_path):
    [need] = pytorch_needs(tmp_path / "cache", tmp_path / ".venv", installed=True)
    assert need.bytes == 0


def test_pytorch_needs_room_on_both_drives_when_they_differ(monkeypatch, tmp_path):
    cache, venv = tmp_path / "cache", tmp_path / ".venv"
    [one] = pytorch_needs(cache, venv, installed=False)
    assert (one.folder, one.bytes) == (cache, ALLOWANCES["pytorch"])
    monkeypatch.setattr(disk_plan, "drive_of", lambda path: path.name)
    two = pytorch_needs(cache, venv, installed=False)
    assert [need.folder for need in two] == [cache, venv]


def test_the_plan_lists_every_stage_in_order(tmp_path):
    config = tmp_path / "synth.yaml"
    config.write_text("count: 10\n", encoding="utf-8")
    needs = plan(
        Workdir(tmp_path / "work", "test"),
        cache=tmp_path / "cache",
        venv=tmp_path / ".venv",
        temp=tmp_path / "temp",
        torch_installed=True,
        synth_config=config,
    )
    stages = [need.stage for need in needs]
    assert stages == [
        "data",
        "detector",
        "bands",
        "color",
        "logs",
        "onnx",
        "pytorch",
        "temp",
    ]
    assert needs[0].folder == tmp_path / "work" / "data"
    assert needs[1].folder == tmp_path / "work" / "runs"


def needs_on(folder, gb):
    return [Need("data", folder, gb * GB, "test")]


def test_drive_of_names_the_drive(tmp_path):
    assert drive_of(tmp_path) == (tmp_path.resolve().drive.upper() or "/")


def fake_drives(monkeypatch, free_gb):
    """Pretend each folder name (one letter) is a drive with that free space."""
    monkeypatch.setattr(disk_plan, "drive_of", lambda path: Path(path).name)
    drives = [Path(name) for name in free_gb]
    return drives, (lambda path: free_gb[Path(path).name] * GB)


def judged(monkeypatch, free_gb, need_on, need_gb, workdir, listed=None):
    drives, free = fake_drives(monkeypatch, free_gb)
    return judge(
        needs_on(Path(need_on), need_gb),
        drives if listed is None else drives[:listed],
        Workdir(Path(workdir), "t"),
        free=free,
        system="C",
    )


def test_enough_room_passes(monkeypatch):
    verdict = judged(monkeypatch, {"D": 40}, "D", 1, "D")
    assert verdict.short == {}
    assert verdict.lines[-1].startswith("Enough room: nothing large")
    assert any("D       40.0 GB free" in line for line in verdict.lines)


def test_room_elsewhere_is_suggested_when_the_workdir_is_on_the_system_drive(
    monkeypatch,
):
    verdict = judged(monkeypatch, {"C": 5, "D": 40}, "C", 1, "C")
    assert verdict.short == {}
    assert "on the system drive C. D has more free space" in verdict.lines[-1]


def test_a_roomy_non_system_drive_is_left_alone(monkeypatch):
    # The working folder on D, with room: a larger drive F (say a USB disk)
    # is no reason to move.
    verdict = judged(monkeypatch, {"C": 5, "D": 40, "F": 900}, "D", 1, "D")
    assert verdict.lines[-1].startswith("Enough room: nothing large")


def test_the_system_drive_is_known_only_on_windows(monkeypatch):
    monkeypatch.setattr(disk_plan.sys, "platform", "linux")
    assert disk_plan.system_drive() is None
    monkeypatch.setattr(disk_plan.sys, "platform", "win32")
    monkeypatch.setenv("SYSTEMDRIVE", "c:")
    assert disk_plan.system_drive() == "C:"


def test_a_short_drive_stops_and_names_the_drive_with_room(monkeypatch):
    verdict = judged(monkeypatch, {"C": 2, "D": 40}, "C", 1, "C")
    assert verdict.short == {"C": pytest.approx(1 * GB)}
    assert "short by 1.0 GB" in "\n".join(verdict.lines)
    assert verdict.lines[-1].startswith("STOP: not enough room. D has room")


def test_no_drive_with_room_stops_and_says_what_to_free(monkeypatch):
    verdict = judged(monkeypatch, {"C": 2, "D": 2}, "C", 3, "C")
    assert verdict.lines[-1] == (
        "STOP: no drive has enough room. Free 3.0 GB on C, then run again."
    )


def test_a_need_on_an_unlisted_drive_is_measured_there(monkeypatch):
    verdict = judged(monkeypatch, {"D": 40, "E": 9}, "E", 1, "D", listed=1)
    assert verdict.short == {}


def test_free_space_climbs_to_a_folder_that_exists(tmp_path):
    assert disk_plan.free_space(tmp_path / "not" / "yet") > 0


def test_all_drives_lists_at_least_one():
    drives = disk_plan.all_drives()
    assert drives and all(drive.exists() for drive in drives)


def test_main_prints_the_plan_and_exits_1_when_short(monkeypatch, capsys):
    monkeypatch.setattr(disk_plan, "uv_cache_dir", lambda: Path("cache"))
    monkeypatch.setattr(disk_plan, "all_drives", lambda: [Path("D:")])
    short = disk_plan.Verdict({"D:": 1.0}, ["STOP: x"])
    monkeypatch.setattr(
        disk_plan, "judge", lambda needs, drives, workdir, system: short
    )
    assert disk_plan.main([]) == 1
    assert capsys.readouterr().out == "STOP: x\n"
    fine = disk_plan.Verdict({}, ["Enough room"])
    monkeypatch.setattr(disk_plan, "judge", lambda needs, drives, workdir, system: fine)
    assert disk_plan.main([]) == 0


def test_the_allowances_are_in_megabytes():
    assert ALLOWANCES["onnx"] == 40 * MB
