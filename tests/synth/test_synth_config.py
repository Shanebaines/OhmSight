"""Tests for ohmsight.synth.config: reading and checking the generator settings."""

import re
from dataclasses import fields
from pathlib import Path

import pytest
import yaml

from ohmsight.synth import ConfigError, SynthConfig
from ohmsight.synth.config import BACKGROUNDS

CONFIG_FILE = Path(__file__).resolve().parents[2] / "configs" / "synth.yaml"


def test_the_shipped_config_is_valid_and_sets_every_setting():
    data = yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8"))
    config = SynthConfig.from_mapping(data)
    assert set(data) == {field.name for field in fields(SynthConfig)}
    assert config.count >= 1
    assert len(config.photo_exclude) == 4


def test_an_empty_mapping_keeps_the_defaults():
    assert SynthConfig.from_mapping({}) == SynthConfig()


def test_settings_are_converted_to_the_types_the_config_holds():
    config = SynthConfig.from_mapping(
        {
            "seed": 7,
            "count": 3,
            "image_size": [200, 100],
            "backgrounds": {"wood": 2, "solid": 1},
            "decades": [0, 3],
            "rotation": [10, 20],
            "jpeg_quality": [60, 60],
            "e24_five_band": 1,
            "photo_exclude": ["datasets-000000000001"],
        }
    )
    assert config.seed == 7
    assert config.count == 3
    assert config.image_size == (200, 100)
    # Weights come in the fixed name order, whatever the YAML order.
    assert config.backgrounds == tuple(
        (name, {"wood": 2.0, "solid": 1.0}.get(name, 0.0)) for name in BACKGROUNDS
    )
    assert config.decades == (0, 3)
    assert config.rotation == (10.0, 20.0)
    assert config.jpeg_quality == (60, 60)
    assert config.e24_five_band == 1.0
    assert config.photo_exclude == ("datasets-000000000001",)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"colour": 1}, "unknown setting 'colour'; the settings are: seed, count"),
        ({"seed": -1}, "seed must be 0 to"),
        ({"seed": 1.5}, "seed must be a whole number, got 1.5"),
        ({"seed": True}, "seed must be a whole number, got True"),
        ({"count": 0}, "count must be 1 to 1000000, got 0"),
        ({"image_size": [640]}, "image_size must be a list of two values"),
        ({"image_size": "640x480"}, "image_size must be a list of two values"),
        ({"image_size": [640, 50]}, "image_size must be 96 to 4096, got 50"),
        ({"series": ["E24"]}, "series must map names to weights"),
        ({"series": {"E12": 1}}, "series has the unknown name 'E12'; the names are"),
        ({"series": {"E24": "high"}}, "series must be a number, got 'high'"),
        ({"series": {"E24": True}}, "series must be a number, got True"),
        ({"series": {"E24": -1, "E96": 2}}, "series weights must not be negative"),
        ({"backgrounds": {"solid": 0}}, "backgrounds must give some name a weight"),
        ({"e24_five_band": 1.5}, "e24_five_band must be 0 to 1, got 1.5"),
        ({"decades": [-2, 3]}, "decades must be -1 to 9, got -2"),
        ({"decades": [0.5, 3]}, "decades must be a whole number, got 0.5"),
        ({"decades": [4, 3]}, "decades must be [low, high], got [4, 3]"),
        ({"body_length": [0.1, 0.9]}, "body_length must lie within 0.05 to 0.6"),
        ({"blur_sigma": [2, 1]}, "blur_sigma must be [low, high], got [2, 1]"),
        ({"cast": ["a", 1]}, "cast must be a number, got 'a'"),
        ({"jpeg_quality": [5, 90]}, "jpeg_quality must be 10 to 100, got 5"),
        ({"photo_exclude": "datasets-1"}, "photo_exclude must be a list of image ids"),
        ({"photo_exclude": [1]}, "photo_exclude must be a list of image ids"),
    ],
)
def test_bad_settings_are_refused_with_the_reason(data, message):
    with pytest.raises(ConfigError, match="^" + re.escape(message)):
        SynthConfig.from_mapping(data)
