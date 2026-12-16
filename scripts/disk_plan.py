"""Plan the disk space of training: where each stage writes and how much it needs.

``make disk`` prints the working folder (``data/``, ``runs/``, ``mlruns/``,
``models/``; see ``ohmsight.paths``), the free space of every drive, and an
estimate per stage:

- **data**: the synthetic images ``configs/synth.yaml`` asks for, with their
  band and color crops;
- **detector**, **bands**, **color**: one training run each: checkpoints
  (``last.pt`` holds the optimizer while training), plots, logs, and the copy
  MLflow keeps of them;
- **logs**: the per-stage logs of ``make train-local``;
- **onnx**: the exported models (``make export-onnx``);
- **pytorch**: the train dependency group, if it is not installed yet: it
  goes into uv's cache (``UV_CACHE_DIR``) and the project's ``.venv``.

Estimates are measured from what is on disk when there is something to
measure (bytes per synthetic image now, the largest earlier run of each
model, the ONNX files); otherwise they are the fixed allowances in
``ALLOWANCES``, and the output says which. A drive also keeps ``MARGIN``
free. If a folder's drive lacks room, the exit code is 1: the output says
what to move where, or how much to free when no drive has room.
"""

import argparse
import importlib.util
import os
import shutil
import string
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import yaml

from ohmsight.paths import WORKDIR, Workdir

MB: Final = 1024**2
GB: Final = 1024**3
MARGIN: Final = 2 * GB
"""Room every drive keeps free beyond the plan: the system needs some too."""
ALLOWANCES: Final = {
    "synthetic_image": 0.25 * MB,  # one synthetic image with its band and color crops
    "detector": 40 * MB,  # one run, before multiplying by RUN_FACTOR
    "bands": 40 * MB,
    "color": 25 * MB,
    "logs": 20 * MB,
    "onnx": 40 * MB,
    "pytorch": 3.5 * GB,  # measured: the CUDA build of torch and torchvision, 3.0 GB
    "temp": 0.5 * GB,
}
RUN_FACTOR: Final = 3
"""A run's finished folder times this: the optimizer in ``last.pt`` while it
trains, and MLflow's copy of the run's files."""
REPO_ROOT: Final = Path(__file__).resolve().parents[1]
SYNTH_CONFIG: Final = REPO_ROOT / "configs" / "synth.yaml"


@dataclass(frozen=True)
class Need:
    """The room one stage needs on one folder's drive.

    Attributes:
        stage: ``data``, ``detector``, ``bands``, ``color``, ``logs``,
            ``onnx`` or ``pytorch``.
        folder: Where it writes.
        bytes: How much more it needs.
        basis: How the estimate was made, for the output.
    """

    stage: str
    folder: Path
    bytes: float
    basis: str


def folder_size(folder: Path) -> int:
    """Return the bytes of all files under ``folder`` (0 if it is missing)."""
    if not folder.is_dir():
        return 0
    return sum(path.stat().st_size for path in folder.rglob("*") if path.is_file())


def drive_of(path: Path) -> str:
    """Return the drive (Windows) or the top folder a path is on, for grouping."""
    resolved = path.resolve()
    return resolved.drive.upper() or resolved.anchor


def wanted_images(config: Path = SYNTH_CONFIG) -> int:
    """Return how many synthetic images ``configs/synth.yaml`` asks for."""
    data = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
    return int(data.get("count", 2000))


def made_images(synthetic: Path) -> int:
    """Return the synthetic images made so far (rows of their manifest)."""
    manifest = synthetic / "manifest.csv"
    if not manifest.is_file():
        return 0
    lines = manifest.read_text(encoding="utf-8").splitlines()
    return max(len(lines) - 1, 0)


def data_need(data: Path, wanted: int) -> Need:
    """Estimate the room the synthetic images and their crops still need."""
    made = made_images(data / "synthetic")
    now = sum(
        folder_size(folder)
        for folder in (
            data / "synthetic",
            data / "derived" / "bands" / "synthetic",
            data / "derived" / "colors" / "synthetic",
        )
    )
    if made and now:
        per_image, basis = now / made, f"measured: {now / made / MB:.2f} MB per image"
    else:
        per_image = ALLOWANCES["synthetic_image"]
        basis = f"allowance: {per_image / MB:.2f} MB per image"
    extra = max(wanted * per_image - now, 0.0)
    return Need("data", data, extra, f"{wanted} synthetic images; {basis}")


def run_need(model: str, runs: Path) -> Need:
    """Estimate the room one training run of ``model`` needs."""
    sizes = [
        folder_size(run)
        for run in (runs / model).glob("*")
        if run.is_dir() and (run / "run.json").is_file()
    ]
    if sizes:
        largest, basis = max(sizes), "measured: the largest earlier run"
    else:
        largest, basis = int(ALLOWANCES[model]), "allowance"
    return Need(
        model,
        runs,
        largest * RUN_FACTOR,
        f"{basis} ({largest / MB:.0f} MB) x {RUN_FACTOR}: checkpoints while"
        " training, and MLflow's copy",
    )


def onnx_need(models: Path) -> Need:
    """Estimate the room of the exported models (rewritten by each export)."""
    files = list(models.glob("*.onnx")) if models.is_dir() else []
    if files:
        return Need("onnx", models, 0, "measured: already exported, rewritten in place")
    return Need("onnx", models, ALLOWANCES["onnx"], "allowance")


def uv_cache_dir(runner: Callable[[Sequence[str]], str] | None = None) -> Path:
    """Return uv's cache folder: ``uv cache dir``, else UV_CACHE_DIR or uv's default."""

    def run(command: Sequence[str]) -> str:
        return subprocess.run(
            list(command), capture_output=True, text=True, check=True
        ).stdout

    try:
        found = (runner or run)(["uv", "cache", "dir"]).strip()
    except (OSError, subprocess.CalledProcessError):
        found = ""
    if found:
        return Path(found)
    if os.environ.get("UV_CACHE_DIR"):
        return Path(os.environ["UV_CACHE_DIR"])
    local = os.environ.get("LOCALAPPDATA")
    if local:
        return Path(local) / "uv" / "cache"
    return Path.home() / ".cache" / "uv"


def pytorch_needs(cache: Path, venv: Path, installed: bool) -> list[Need]:
    """Return the room the train group needs, if it is not installed yet.

    uv downloads into its cache and links into ``.venv``; across two drives
    it copies, so both drives need the room.
    """
    if installed:
        return [Need("pytorch", venv, 0, "installed already")]
    size = ALLOWANCES["pytorch"]
    needs = [Need("pytorch", cache, size, "allowance: download into uv's cache")]
    if drive_of(cache) != drive_of(venv):
        needs.append(Need("pytorch", venv, size, "allowance: copy into .venv"))
    return needs


def plan(
    workdir: Workdir,
    *,
    cache: Path,
    venv: Path,
    temp: Path,
    torch_installed: bool,
    synth_config: Path = SYNTH_CONFIG,
) -> list[Need]:
    """Return every stage's need, in the order the stages run."""
    root = workdir.path
    needs = [data_need(root / "data", wanted_images(synth_config))]
    needs += [
        run_need(model, root / "runs") for model in ("detector", "bands", "color")
    ]
    needs.append(Need("logs", root / "runs", ALLOWANCES["logs"], "allowance"))
    needs.append(onnx_need(root / "models"))
    needs += pytorch_needs(cache, venv, torch_installed)
    needs.append(Need("temp", temp, ALLOWANCES["temp"], "allowance: temporary files"))
    return needs


def all_drives() -> list[Path]:
    """Return the drives to report: every lettered drive on Windows, else ``/``."""
    if sys.platform != "win32":
        return [Path("/")]
    found = []
    for letter in string.ascii_uppercase:
        root = Path(f"{letter}:\\")
        try:
            if root.exists():
                shutil.disk_usage(root)
                found.append(root)
        except OSError:  # an empty card reader or DVD drive
            continue
    return found


FreeSpace = Callable[[Path], float]


def system_drive() -> str | None:
    """Return the drive Windows runs from (usually ``C:``); None elsewhere."""
    if sys.platform != "win32":
        return None
    return os.environ.get("SYSTEMDRIVE", "C:").upper()


def free_space(path: Path) -> float:
    """Return the free bytes of the drive holding ``path`` (or its parent)."""
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return float(shutil.disk_usage(probe).free)


@dataclass(frozen=True)
class Verdict:
    """Whether each drive has room for the plan.

    Attributes:
        short: Drive to the bytes it lacks (free minus margin is below need).
        lines: The report, for the console.
    """

    short: dict[str, float]
    lines: list[str]


def judge(
    needs: Iterable[Need],
    drives: Sequence[Path],
    workdir: Workdir,
    *,
    free: FreeSpace = free_space,
    system: str | None = None,
) -> Verdict:
    """Compare the plan with the free space of each drive.

    Besides a shortage (a STOP), it points out when the working folder is on
    the system drive (``system``) while another drive has more room.
    """
    needs = list(needs)
    lines = [workdir.describe(), "", "Free space:"]
    drive_free = {drive_of(drive): free(drive) for drive in drives}
    for drive, room in drive_free.items():
        lines.append(f"  {drive:<4} {room / GB:7.1f} GB free")
    lines += ["", "Estimated need per stage:"]
    for need in needs:
        lines.append(
            f"  {need.stage:<9} {need.bytes / MB:9.0f} MB on {drive_of(need.folder):<4}"
            f" {need.basis}"
        )
    per_drive: dict[str, float] = {}
    for need in needs:
        per_drive[drive_of(need.folder)] = per_drive.get(drive_of(need.folder), 0) + (
            need.bytes
        )
    short: dict[str, float] = {}
    lines += ["", "Per drive (need, plus a margin of 2 GB kept free):"]
    for drive, wanted in per_drive.items():
        known = drive_free.get(drive)
        available = (
            known
            if known is not None
            else free(next(n.folder for n in needs if drive_of(n.folder) == drive))
        )
        lack = wanted + MARGIN - available
        state = "enough room" if lack <= 0 else f"short by {lack / GB:.1f} GB"
        lines.append(f"  {drive:<4} needs {wanted / GB:5.2f} GB: {state}")
        if lack > 0:
            short[drive] = lack
    total = sum(need.bytes for need in needs if need.stage != "temp")
    work = drive_of(workdir.path)
    roomiest = max(drive_free, key=lambda d: drive_free[d]) if drive_free else work
    if short:
        lines.append("")
        movable = (
            total + MARGIN <= drive_free.get(roomiest, 0) and roomiest not in short
        )
        if movable and roomiest != work:
            lines.append(
                f"STOP: not enough room. {roomiest} has room: set OHMSIGHT_WORKDIR to a"
                f" folder there (such as {roomiest}/ohmsight-work), and UV_CACHE_DIR"
                f" too if uv's cache is short (docs/local_training.md)."
            )
        else:
            freed = ", ".join(f"{lack / GB:.1f} GB on {d}" for d, lack in short.items())
            lines.append(
                f"STOP: no drive has enough room. Free {freed}, then run again."
            )
    elif (
        work == system
        and work != roomiest
        and drive_free.get(roomiest, 0) > drive_free.get(work, 0)
    ):
        lines += [
            "",
            f"Enough room, but the working folder is on the system drive {work}."
            f" {roomiest} has more free space: set OHMSIGHT_WORKDIR to a folder"
            f" there to keep the large files off {work}.",
        ]
    else:
        lines += ["", "Enough room: nothing large goes to a drive without it."]
    return Verdict(short, lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Print the disk plan.

    Args:
        argv: Arguments without the program name; None means ``sys.argv``.

    Returns:
        0 if every drive has room; 1 (STOP) if one lacks it.
    """
    argparse.ArgumentParser(
        description="Plan the disk space of training: where, and how much."
    ).parse_args(argv)
    needs = plan(
        WORKDIR,
        cache=uv_cache_dir(),
        venv=REPO_ROOT / ".venv",
        temp=Path(tempfile.gettempdir()),
        torch_installed=importlib.util.find_spec("torch") is not None,
    )
    verdict = judge(needs, all_drives(), WORKDIR, system=system_drive())
    print("\n".join(verdict.lines))
    return 1 if verdict.short else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
