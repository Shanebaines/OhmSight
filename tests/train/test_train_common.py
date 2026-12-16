"""Tests for ohmsight.train.common: seeds, device, configs, run folders, MLflow.

PyTorch and MLflow are optional (the train group), so most tests put a small
stand-in module in ``sys.modules``. The tests marked with ``importorskip``
use the real libraries when they are installed.
"""

import json
import random
import re
import subprocess
import sys
import types
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import numpy as np
import pytest
import yaml

from ohmsight.train import common
from ohmsight.train.common import (
    ConfigError,
    Device,
    GitState,
    config_dict,
    config_path,
    flatten,
    from_mapping,
    git_state,
    load_config,
    make_run_dir,
    mlflow_run,
    seed_everything,
    select_device,
    tracking_uri,
)

NOON = datetime(2026, 12, 14, 2, 13, 0, tzinfo=UTC)


@dataclass(frozen=True)
class Inner:
    rate: float = 0.1
    layers: tuple[int, ...] = (1, 2)


@dataclass(frozen=True)
class Example:
    name: str
    epochs: int = 10
    rate: float = 0.5
    flag: bool = False
    mode: Literal["fast", "slow"] = "fast"
    pair: tuple[float, float] = (0.0, 1.0)
    tags: list[str] = field(default_factory=list)
    limit: int | None = None
    inner: Inner = field(default_factory=Inner)

    def __post_init__(self):
        if self.epochs < 1:
            raise ValueError("epochs must be at least 1")


@dataclass(frozen=True)
class Unreadable:
    table: dict[str, int] = field(default_factory=dict)


# --- Seeds ----------------------------------------------------------------------------


def draws(rng):
    return random.random(), float(np.random.rand()), float(rng.random())


def test_seed_everything_repeats_python_and_numpy(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # as without the train group
    first = draws(seed_everything(7))
    second = draws(seed_everything(7))
    assert first == second
    assert draws(seed_everything(8)) != first


def fake_torch(cuda=False, cuda_build="12.8", mps=False):
    calls = []
    torch = SimpleNamespace(
        manual_seed=lambda seed: calls.append(("seed", seed)),
        use_deterministic_algorithms=lambda on, warn_only: calls.append(
            ("deterministic", on, warn_only)
        ),
        backends=SimpleNamespace(
            cudnn=SimpleNamespace(deterministic=False, benchmark=True),
            mps=SimpleNamespace(is_available=lambda: mps),
        ),
        cuda=SimpleNamespace(
            is_available=lambda: cuda,
            get_device_name=lambda index: "Fake RTX",
            get_device_properties=lambda index: SimpleNamespace(total_memory=4 * 2**30),
        ),
        version=SimpleNamespace(cuda=cuda_build),
    )
    return torch, calls


def test_seed_everything_seeds_torch_and_makes_it_deterministic(monkeypatch):
    torch, calls = fake_torch()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    seed_everything(3)
    assert calls == [("seed", 3), ("deterministic", True, True)]
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False
    assert common.os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"


def test_seed_everything_can_leave_torch_fast(monkeypatch):
    torch, calls = fake_torch()
    monkeypatch.setitem(sys.modules, "torch", torch)
    seed_everything(3, deterministic=False)
    assert calls == [("seed", 3)]
    assert torch.backends.cudnn.benchmark is True


def test_seed_everything_repeats_real_torch():
    torch = pytest.importorskip("torch")
    try:
        seed_everything(11)
        first = torch.rand(3)
        seed_everything(11)
        assert torch.equal(torch.rand(3), first)
    finally:
        torch.use_deterministic_algorithms(False)


# --- Device ---------------------------------------------------------------------------


def test_cpu_is_chosen_when_asked_for():
    assert select_device("cpu") == Device("cpu", "CPU")


def test_without_torch_the_cpu_is_chosen_with_a_reason(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    device = select_device()
    assert device.name == "cpu"
    assert "make setup-train" in device.fallback_reason
    assert "no GPU used: PyTorch is not installed" in device.summary()


def test_a_cuda_gpu_is_chosen_when_there_is_one(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(cuda=True, mps=True)[0])
    for preference in ("auto", "cuda"):
        device = select_device(preference)
        assert device == Device("cuda:0", "Fake RTX, 4.0 GiB")
        assert device.summary() == "Device: cuda:0 (Fake RTX, 4.0 GiB)"


def test_apples_gpu_is_chosen_without_cuda(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(mps=True)[0])
    assert select_device("auto").name == "mps"
    assert select_device("mps").name == "mps"
    assert select_device("cuda").name == "cpu"  # asked for CUDA, not any GPU


@pytest.mark.parametrize(
    ("build", "preference", "reason"),
    [
        (None, "auto", "this PyTorch build has no CUDA support"),
        (None, "cuda", "this PyTorch build has no CUDA support"),
        ("12.8", "auto", "no CUDA GPU was found"),
        ("12.8", "mps", "Apple's MPS is not available"),
    ],
)
def test_no_usable_gpu_falls_back_to_the_cpu(monkeypatch, build, preference, reason):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(cuda_build=build)[0])
    device = select_device(preference)
    assert device.name == "cpu"
    assert reason in device.fallback_reason


def test_an_unknown_device_is_refused():
    with pytest.raises(ValueError, match="device must be one of auto, cpu, cuda, mps"):
        select_device("gpu")


def test_the_real_device_choice_never_fails():
    device = select_device()
    assert device.name in ("cpu", "cuda:0", "mps")
    assert (device.name == "cpu") == (device.fallback_reason is not None)


# --- Configs --------------------------------------------------------------------------


def test_from_mapping_reads_every_supported_type():
    config = from_mapping(
        Example,
        {
            "name": "run",
            "epochs": 3,
            "rate": 1,
            "flag": True,
            "mode": "slow",
            "pair": [0.2, 3],
            "tags": ["a", "b"],
            "limit": 5,
            "inner": {"rate": 0.3, "layers": [4, 5, 6]},
        },
    )
    assert config == Example(
        "run", 3, 1.0, True, "slow", (0.2, 3.0), ["a", "b"], 5, Inner(0.3, (4, 5, 6))
    )
    assert isinstance(config.rate, float)
    assert from_mapping(Example, {"name": "x", "limit": None}).limit is None


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({}, "missing setting name"),
        ({"name": "x", "epoch": 3}, "unknown setting epoch; the settings are: name,"),
        ({"name": "x", "epochs": 2.5}, "epochs must be a whole number"),
        ({"name": "x", "epochs": True}, "epochs must be a whole number"),
        ({"name": "x", "rate": "fast"}, "rate must be a number"),
        ({"name": "x", "flag": 1}, "flag must be true or false"),
        ({"name": 5}, "name must be text"),
        ({"name": "x", "mode": "medium"}, "mode must be one of fast, slow"),
        ({"name": "x", "pair": [1, 2, 3]}, r"pair must be a list of 2"),
        ({"name": "x", "pair": 1}, "pair must be a list"),
        ({"name": "x", "tags": ["a", 1]}, r"tags\[1\] must be text"),
        ({"name": "x", "limit": "none"}, "limit must be a whole number"),
        ({"name": "x", "inner": 3}, "inner must hold settings"),
        ({"name": "x", "inner": {"rat": 1}}, "unknown setting inner.rat"),
        ({"name": "x", "inner": {"layers": [1, "2"]}}, r"inner.layers\[1\]"),
        ({"name": "x", "epochs": 0}, "epochs must be at least 1"),
    ],
)
def test_from_mapping_names_the_bad_setting(data, message):
    with pytest.raises(ConfigError, match=message):
        from_mapping(Example, data)


def test_a_type_the_loader_cannot_read_is_a_programming_error():
    with pytest.raises(TypeError, match="cannot read the type"):
        from_mapping(Unreadable, {"table": {"a": 1}})


def test_config_path_finds_named_configs():
    assert config_path("augment") == common.CONFIG_DIR / "augment.yaml"
    assert config_path("other.yaml") == Path("other.yaml")
    assert config_path(Path("x/y.yaml")) == Path("x/y.yaml")


def test_load_config_reads_a_named_config(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "CONFIG_DIR", tmp_path)
    (tmp_path / "example.yaml").write_text("name: run\nepochs: 4\n", encoding="utf-8")
    assert load_config("example", Example) == Example("run", 4)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("name: [unclosed", "is not valid YAML"),
        ("- a\n- b\n", "must hold settings"),
        ("", "missing setting name"),
        ("name: x\nepochs: -1\n", "epochs must be at least 1"),
    ],
)
def test_load_config_errors_start_with_the_path(tmp_path, text, message):
    path = tmp_path / "bad.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match=message) as error:
        load_config(path, Example)
    assert str(error.value).startswith(str(path))


def test_load_config_reports_a_missing_file(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "none.yaml", Example)


def test_config_dict_round_trips_through_yaml():
    config = Example("run", pair=(0.5, 2.0), tags=["x"], inner=Inner(0.2, (3,)))
    data = config_dict(config)
    assert data["inner"] == {"rate": 0.2, "layers": [3]}
    assert data["pair"] == [0.5, 2.0]
    assert from_mapping(Example, yaml.safe_load(yaml.safe_dump(data))) == config
    assert config_dict({"a": (1, 2)}) == {"a": [1, 2]}


def test_flatten_joins_nested_keys():
    assert flatten({"a": 1, "b": {"c": 2, "d": {"e": 3}}}) == {
        "a": 1,
        "b.c": 2,
        "b.d.e": 3,
    }


# --- Run folders ----------------------------------------------------------------------


def git(repo, *args):
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


def test_git_state_reads_the_commit_and_changes(tmp_path):
    git(tmp_path, "init", "-q")
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    git(tmp_path, "add", "a.txt")
    git(tmp_path, "commit", "-q", "-m", "first")
    state = git_state(tmp_path)
    assert re.fullmatch(r"[0-9a-f]{40}", state.commit)
    assert state.dirty is False
    (tmp_path / "a.txt").write_text("b", encoding="utf-8")
    assert git_state(tmp_path) == GitState(state.commit, True)


def test_git_state_is_unknown_outside_a_repository(tmp_path):
    assert git_state(tmp_path) == GitState("unknown", None)


def test_git_state_is_unknown_without_git(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(common.subprocess, "run", missing)
    assert git_state() == GitState("unknown", None)


def test_make_run_dir_records_the_config_and_commit(tmp_path):
    config = Example("run", epochs=3)
    run_dir = make_run_dir("detector", config, root=tmp_path, now=NOON)
    assert run_dir == tmp_path / "detector" / "20261214T021300Z"
    assert load_config(run_dir / "config.yaml", Example) == config
    assert yaml.safe_load((run_dir / "config.yaml").read_text())["inner"] == {
        "rate": 0.1,
        "layers": [1, 2],
    }
    record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    state = git_state()
    assert record == {
        "name": "detector",
        "created": "2026-12-14T02:13:00+00:00",
        "git_commit": state.commit,
        "git_dirty": state.dirty,
    }


def test_make_run_dir_records_the_hardware_with_a_device(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "cpu_name", lambda: "Test CPU")
    device = Device("cuda:0", "Test GPU, 4.0 GiB")
    run_dir = make_run_dir("color", Example("run"), root=tmp_path, device=device)
    record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert record["hardware"]["device"] == "cuda:0"
    assert record["hardware"]["device_description"] == "Test GPU, 4.0 GiB"
    assert record["hardware"]["cpu"] == "Test CPU"
    assert record["hardware"]["os"]


def test_the_cpu_name_comes_from_the_windows_registry(monkeypatch):
    class Key:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    registry = types.SimpleNamespace(
        HKEY_LOCAL_MACHINE="HKLM",
        OpenKey=lambda root, path: Key(),
        QueryValueEx=lambda key, name: ("  Test Core i5  ", 1),
    )
    monkeypatch.setattr(common.sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "winreg", registry)
    assert common._windows_cpu_name() == "Test Core i5"
    assert common.cpu_name() == "Test Core i5"

    def missing(root, path):
        raise OSError("no key")

    monkeypatch.setattr(registry, "OpenKey", missing)
    assert common._windows_cpu_name() is None


def test_the_cpu_name_comes_from_proc_cpuinfo(tmp_path, monkeypatch):
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text("processor\t: 0\nmodel name\t: Test Ryzen\n", "utf-8")
    assert common._linux_cpu_name(cpuinfo) == "Test Ryzen"
    cpuinfo.write_text("processor\t: 0\n", "utf-8")
    assert common._linux_cpu_name(cpuinfo) is None
    assert common._linux_cpu_name(tmp_path / "missing") is None


def test_the_cpu_name_falls_back_to_the_platform(monkeypatch):
    monkeypatch.setattr(common, "_windows_cpu_name", lambda: None)
    monkeypatch.setattr(common, "_linux_cpu_name", lambda: None)
    monkeypatch.setattr(common.sys, "platform", "linux")
    monkeypatch.setattr(common.platform, "processor", lambda: "")
    monkeypatch.setattr(common.platform, "machine", lambda: "x86_64")
    assert common.cpu_name() == "x86_64"
    monkeypatch.setattr(common.platform, "machine", lambda: "")
    assert common.cpu_name() == "unknown CPU"


def test_the_windows_registry_is_read_only_on_windows(monkeypatch):
    monkeypatch.setattr(common.sys, "platform", "linux")
    assert common._windows_cpu_name() is None


def test_make_run_dir_names_folders_by_utc_time(tmp_path):
    local = datetime(
        2026, 12, 14, 7, 43, 0, tzinfo=timezone(timedelta(hours=5, minutes=30))
    )
    assert make_run_dir("a", {}, root=tmp_path, now=local).name == "20261214T021300Z"
    assert re.fullmatch(r"\d{8}T\d{6}Z", make_run_dir("b", {}, root=tmp_path).name)


def test_runs_in_the_same_second_get_their_own_folders(tmp_path):
    names = [
        make_run_dir("a", {"x": 1}, root=tmp_path, now=NOON).name for _ in range(3)
    ]
    assert names == ["20261214T021300Z", "20261214T021300Z-1", "20261214T021300Z-2"]


@pytest.mark.parametrize("name", ["", "../up", "a/b", "-dash", "has space"])
def test_make_run_dir_refuses_bad_names(tmp_path, name):
    with pytest.raises(ValueError, match="a run name may hold"):
        make_run_dir(name, {}, root=tmp_path, now=NOON)


# --- MLflow ---------------------------------------------------------------------------


class FakeMlflow(types.ModuleType):
    """Records what mlflow_run and log_metrics send to MLflow."""

    def __init__(self):
        super().__init__("mlflow")
        self.experiments = {}
        self.runs = []

    def set_tracking_uri(self, uri):
        self.uri = uri

    def MlflowClient(self):  # noqa: N802 - MLflow's name
        fake = self

        class Client:
            def get_experiment_by_name(self, name):
                found = fake.experiments.get(name)
                return (
                    None if found is None else SimpleNamespace(experiment_id=found[0])
                )

            def create_experiment(self, name, artifact_location):
                fake.experiments[name] = (str(len(fake.experiments)), artifact_location)
                return fake.experiments[name][0]

        return Client()

    @contextmanager
    def start_run(self, experiment_id, run_name, tags):
        run = {"experiment": experiment_id, "name": run_name, "tags": tags}
        run.update(params={}, artifacts=[], metrics=[])
        self.runs.append(run)
        yield SimpleNamespace(info=SimpleNamespace(run_name=run_name))

    def log_params(self, params):
        self.runs[-1]["params"].update(params)

    def log_artifact(self, path):
        self.runs[-1]["artifacts"].append(Path(path).name)

    def log_metrics(self, metrics, step=None):
        self.runs[-1]["metrics"].append((metrics, step))


def test_mlflow_run_logs_config_commit_and_metrics(tmp_path, monkeypatch):
    fake = FakeMlflow()
    monkeypatch.setitem(sys.modules, "mlflow", fake)
    config = Example("run")
    run_dir = make_run_dir("color", config, root=tmp_path / "runs", now=NOON)
    store = tmp_path / "mlruns"
    for _ in range(2):
        with mlflow_run("color", run_dir, config, root=store) as run:
            common.log_metrics({"val_loss": 1}, step=2)
    assert run.info.run_name == "20261214T021300Z"
    assert fake.uri == tracking_uri(store)
    assert fake.experiments == {"color": ("0", (store / "artifacts").as_uri())}
    first = fake.runs[0]
    assert first["experiment"] == "0"
    recorded = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert first["tags"]["git_commit"] == recorded["git_commit"]
    assert first["tags"]["git_dirty"] == str(recorded["git_dirty"])
    assert first["tags"]["run_dir"] == str(run_dir)
    assert first["params"]["config.inner.layers"] == [1, 2]
    assert first["params"]["config.name"] == "run"
    assert first["artifacts"] == ["config.yaml", "run.json"]
    assert first["metrics"] == [({"val_loss": 1.0}, 2)]
    assert fake.runs[1]["experiment"] == "0"  # the experiment is reused


def test_mlflow_run_without_mlflow_says_how_to_install_it(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "mlflow", None)
    with (
        pytest.raises(RuntimeError, match="make setup-train"),
        mlflow_run("x", tmp_path, {}, root=tmp_path),
    ):
        pass  # pragma: no cover - never reached


def test_tracking_uri_is_a_local_sqlite_file(tmp_path):
    uri = tracking_uri(tmp_path)
    assert uri.startswith("sqlite:///")
    assert uri.endswith("/mlflow.db")


# MLflow 3.18 itself uses a deprecated SQLAlchemy option; not ours to fix.
@pytest.mark.filterwarnings("ignore::DeprecationWarning:mlflow")
def test_mlflow_run_with_real_mlflow(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    previous = mlflow.get_tracking_uri()
    config = Example("run", epochs=2)
    run_dir = make_run_dir("color", config, root=tmp_path / "runs", now=NOON)
    try:
        with mlflow_run("color", run_dir, config, root=tmp_path / "mlruns") as run:
            common.log_metrics({"accuracy": 0.5}, step=1)
        client = mlflow.MlflowClient(tracking_uri(tmp_path / "mlruns"))
        logged = client.get_run(run.info.run_id)
    finally:
        mlflow.set_tracking_uri(previous)
    assert logged.data.params["config.epochs"] == "2"
    assert logged.data.params["config.inner.rate"] == "0.1"
    assert logged.data.metrics["accuracy"] == 0.5
    assert logged.data.tags["git_commit"] == git_state().commit
    artifacts = {item.path for item in client.list_artifacts(run.info.run_id)}
    assert artifacts == {"config.yaml", "run.json"}
    assert (tmp_path / "mlruns" / "mlflow.db").is_file()
    assert (tmp_path / "mlruns" / "artifacts").is_dir()
