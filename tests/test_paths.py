import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ohmsight import paths
from ohmsight.paths import (
    DEFAULT_SOURCE,
    ENV_VAR,
    PathsError,
    Workdir,
    configured_workdir,
    display_path,
    resolve_workdir,
)

REPO = Path(__file__).resolve().parents[1]


def config_file(tmp_path, text):
    path = tmp_path / "paths.yaml"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def repo(tmp_path):
    folder = tmp_path / "repo"
    folder.mkdir()
    return folder


# --- configs/paths.yaml --------------------------------------------------------------


def test_the_committed_config_leaves_the_workdir_unset():
    assert configured_workdir(paths.PATHS_CONFIG) is None


@pytest.mark.parametrize("text", ["", "workdir:\n", "workdir: ''\n", "# nothing\n"])
def test_an_empty_config_sets_nothing(tmp_path, text):
    assert configured_workdir(config_file(tmp_path, text)) is None


def test_a_missing_config_sets_nothing(tmp_path):
    assert configured_workdir(tmp_path / "absent.yaml") is None


def test_the_config_key_gives_the_folder(tmp_path):
    assert configured_workdir(config_file(tmp_path, "workdir: E:/work\n")) == "E:/work"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("workdir: [1\n", "not valid YAML"),
        ("- a list\n", "must hold settings"),
        ("workdir: x\nrundir: y\n", "unknown setting rundir"),
        ("workdir: 3\n", "must be a folder path"),
    ],
)
def test_a_bad_config_is_refused(tmp_path, text, message):
    with pytest.raises(PathsError, match=message):
        configured_workdir(config_file(tmp_path, text))


# --- Resolving -----------------------------------------------------------------------


def test_without_a_setting_the_workdir_is_the_repository(tmp_path, repo):
    found = resolve_workdir({}, tmp_path / "absent.yaml", repo)
    assert found == Workdir(repo.resolve(), DEFAULT_SOURCE)
    assert "from the repository" in found.describe()


def test_the_environment_variable_wins_over_the_config(tmp_path, repo):
    config = config_file(tmp_path, f"workdir: {(tmp_path / 'b').as_posix()}\n")
    found = resolve_workdir({ENV_VAR: str(tmp_path / "a")}, config, repo)
    assert found == Workdir((tmp_path / "a").resolve(), ENV_VAR)


def test_the_config_is_used_when_the_variable_is_blank(tmp_path, repo):
    config = config_file(tmp_path, f"workdir: {(tmp_path / 'b').as_posix()}\n")
    found = resolve_workdir({ENV_VAR: "  "}, config, repo)
    assert found == Workdir((tmp_path / "b").resolve(), "configs/paths.yaml")


def test_a_relative_folder_is_taken_from_the_repository(tmp_path, repo):
    found = resolve_workdir({ENV_VAR: "../work"}, tmp_path / "absent.yaml", repo)
    assert found.path == (tmp_path / "work").resolve()


def test_the_repository_itself_may_be_named(tmp_path, repo):
    found = resolve_workdir({ENV_VAR: str(repo)}, tmp_path / "absent.yaml", repo)
    assert found.path == repo.resolve()


def test_a_folder_inside_the_repository_is_refused(tmp_path, repo):
    with pytest.raises(PathsError, match="inside the repository"):
        resolve_workdir({ENV_VAR: "work"}, tmp_path / "absent.yaml", repo)


def test_a_missing_drive_is_refused(tmp_path, repo):
    with pytest.raises(PathsError, match="does not exist"):
        resolve_workdir(
            {ENV_VAR: str(tmp_path / "work")},
            tmp_path / "absent.yaml",
            repo,
            exists=lambda path: False,
        )


def test_the_folders_follow_the_workdir_and_the_committed_ones_stay():
    root = paths.WORKDIR.path
    assert root / "data" == paths.DATA_DIR
    assert root / "runs" == paths.RUNS_DIR
    assert root / "mlruns" == paths.MLRUNS_DIR
    assert root / "models" == paths.MODELS_DIR
    assert root / "models" / "pretrained" == paths.PRETRAINED_DIR
    assert paths.SPLITS_DIR == REPO / "data" / "splits"
    assert paths.REAL_WORLD_DIR == REPO / "data" / "real_world"
    assert paths.REPORTS_DIR == REPO / "reports"


def test_display_path_is_relative_inside_the_repository(tmp_path):
    assert display_path(REPO / "runs" / "x") == "runs/x"
    assert display_path(tmp_path) == tmp_path.resolve().as_posix()


def test_every_module_writes_into_the_workdir_from_the_environment(tmp_path):
    # A fresh process, as `make` starts one: the variable moves the large
    # folders of the package and the scripts; splits and reports stay.
    probe = """
import json
from ohmsight import paths
from ohmsight.train import bands, color, common, yolo
import convert_data, export_onnx, make_color_crops, make_synthetic
print(json.dumps({
    "runs": str(common.RUNS_DIR), "mlruns": str(common.MLRUNS_DIR),
    "pretrained": str(yolo.PRETRAINED_DIR), "derived": str(color.DERIVED_DIR),
    "labelled": str(bands.LABELLED_DIR), "splits": str(bands.SPLITS_DIR),
    "canonical": str(convert_data.DEFAULT_OUT), "models": str(export_onnx.DEFAULT_OUT),
    "colors": str(make_color_crops.DEFAULT_OUT),
    "synthetic": str(make_synthetic.DEFAULT_OUT),
    "preview": str(make_synthetic.DEFAULT_PREVIEW),
}))
"""
    work = tmp_path / "work"
    env = {**os.environ, ENV_VAR: str(work), "PYTHONPATH": str(REPO / "scripts")}
    done = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env=env,
        cwd=REPO,
        check=True,
    )
    found = {key: Path(value) for key, value in json.loads(done.stdout).items()}
    root = work.resolve()
    assert found["runs"] == root / "runs"
    assert found["mlruns"] == root / "mlruns"
    assert found["pretrained"] == root / "models" / "pretrained"
    assert found["derived"] == root / "data" / "derived" / "colors"
    assert found["labelled"] == root / "data" / "band_labels"
    assert found["canonical"] == root / "data" / "canonical"
    assert found["models"] == root / "models"
    assert found["colors"] == root / "data" / "derived" / "colors"
    assert found["synthetic"] == root / "data" / "synthetic"
    assert found["splits"] == REPO / "data" / "splits"
    assert found["preview"] == REPO / "reports" / "synthetic_samples.png"


def test_a_bad_environment_variable_stops_the_import_with_its_reason(tmp_path):
    env = {**os.environ, ENV_VAR: str(REPO / "inside")}
    done = subprocess.run(
        [sys.executable, "-c", "import ohmsight.paths"],
        capture_output=True,
        text=True,
        env=env,
        cwd=REPO,
        check=False,
    )
    assert done.returncode != 0
    assert "inside the repository" in done.stderr
