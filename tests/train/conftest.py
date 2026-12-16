"""Stand-ins for Ultralytics and MLflow, shared by the YOLO training tests.

Ultralytics is optional (the train group) and slow, so the training code is
tested against a stand-in ``ultralytics`` package put in ``sys.modules``; the
real training is the smoke run (``make train-detector EPOCHS=1 DEVICE=cpu``).
"""

import sys
import types
from contextlib import contextmanager
from pathlib import Path

import pytest

from ohmsight.train import yolo
from ohmsight.train.common import Device

CPU = Device("cpu", "test CPU")


class FakeUltralytics:
    """What the stand-in YOLO was built from and trained with.

    Attributes:
        built: The source of each model built.
        trained: The arguments of each ``train`` call.
        writes_weights: Whether ``train`` writes ``weights/best.pt``.
        events: Ultralytics' analytics switch (``enabled``).
        checkpoint: What a model built from a ``.pt`` file holds as ``ckpt``:
            by default a run stopped after epoch 3 (a finished run has epoch
            -1 and no optimizer).
    """

    def __init__(self):
        self.built = []
        self.trained = []
        self.writes_weights = True
        self.events = types.SimpleNamespace(enabled=True)
        self.checkpoint = {"epoch": 3, "optimizer": {"state": {}}}


@pytest.fixture
def ultralytics(monkeypatch):
    """Put a stand-in Ultralytics in sys.modules and pick the CPU."""
    fake = FakeUltralytics()

    class YOLO:
        def __init__(self, source):
            fake.built.append(source)
            self.source = Path(source)
            self.ckpt = fake.checkpoint if source.endswith(".pt") else {}

        def train(self, **kwargs):
            fake.trained.append(kwargs)
            if fake.writes_weights:
                weights = (
                    self.source.parent
                    if kwargs.get("resume")
                    else Path(kwargs["project"]) / kwargs["name"] / "weights"
                )
                weights.mkdir(parents=True, exist_ok=True)
                (weights / "best.pt").write_bytes(b"weights")

    package = types.ModuleType("ultralytics")
    models = types.ModuleType("ultralytics.models")
    models.YOLO = YOLO
    utils = types.ModuleType("ultralytics.utils")
    events = types.ModuleType("ultralytics.utils.events")
    events.events = fake.events
    utils.events = events
    for name, module in (
        ("ultralytics", package),
        ("ultralytics.models", models),
        ("ultralytics.utils", utils),
        ("ultralytics.utils.events", events),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(yolo, "select_device", lambda preference: CPU)
    return fake


@pytest.fixture
def mlflow_runs(monkeypatch):
    """Replace the MLflow run with a recorder; return the recorded calls."""
    calls = []

    @contextmanager
    def fake_run(experiment, run_dir, config, *, root):
        calls.append((experiment, run_dir, config, root))
        yield None

    monkeypatch.setattr(yolo, "mlflow_run", fake_run)
    return calls
