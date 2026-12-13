"""Settings of the synthetic image generator, as read from configs/synth.yaml.

Every setting has a default here, and the YAML file may override any of them.
A range is ``[low, high]``: each image draws its own value uniformly between
the two. Weights are relative and need not add up to 1: ``{tan: 2, beige: 1}``
draws tan twice as often as beige, and a name left out has weight 0.
"""

from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any, Final

SERIES: Final = ("E24", "E96")
BODY_COLORS: Final = ("tan", "beige", "light_blue")
LEAD_SHAPES: Final = ("straight", "bent", "curved")
LEAD_METALS: Final = ("bright", "dull", "warm")
BACKGROUNDS: Final = ("solid", "noise", "grid", "wood", "photo")

Weights = tuple[tuple[str, float], ...]
"""Each name with its weight, in the order of the names' tuple above."""

# The names each weight setting may use.
_WEIGHT_NAMES: Final[Mapping[str, tuple[str, ...]]] = {
    "series": SERIES,
    "body_colors": BODY_COLORS,
    "lead_shapes": LEAD_SHAPES,
    "lead_metals": LEAD_METALS,
    "backgrounds": BACKGROUNDS,
}
# Smallest and largest value of each range setting, and whether it is whole.
# The body length bound keeps a rotated body inside any image (see scene.py).
_RANGE_BOUNDS: Final[Mapping[str, tuple[float, float, bool]]] = {
    "decades": (-1, 9, True),
    "body_length": (0.05, 0.6, False),
    "rotation": (-360, 360, False),
    "perspective": (0, 0.2, False),
    "color_temperature": (2000, 10000, False),
    "cast": (0, 1, False),
    "exposure": (0.25, 4, False),
    "blur_sigma": (0, 5, False),
    "noise_sigma": (0, 50, False),
    "jpeg_quality": (10, 100, True),
}
_MIN_SIDE: Final = 96
_MAX_SIDE: Final = 4096
_MAX_COUNT: Final = 1_000_000


class ConfigError(ValueError):
    """A setting is unknown, of the wrong type or out of range."""


@dataclass(frozen=True)
class SynthConfig:
    """How many synthetic images to make, and how to vary them.

    Attributes:
        seed: Seed of the whole set. Image ``i`` depends only on the seed,
            ``i``, these settings and the photo backgrounds, so the same
            inputs give the same images.
        count: Number of images.
        image_size: Width and height of each image, in pixels.
        series: Weights of the E series the value is drawn from. E96 values
            have 3 significant digits, so they always get 5 bands.
        e24_five_band: Share of E24 values drawn with 5 bands instead of 4.
        decades: Powers of ten the value is drawn from: decade ``d`` holds
            10^d up to 10^(d+1) ohms. 5-band values start at decade 0.
        body_colors: Weights of the body paint colors.
        lead_shapes: Weights of the lead shapes.
        lead_metals: Weights of the lead metal tones.
        body_length: Body length as a share of the image's shorter side:
            small is a far shot, large a close one.
        backgrounds: Weights of the background kinds. ``photo`` is used only
            if there are photos to crop.
        photo_exclude: Image ids never used as photo backgrounds.
        rotation: Rotation of the resistor in the image, in degrees.
        perspective: How far each image corner may move inward, as a share of
            the image size: a slight camera tilt.
        color_temperature: Color of the light, in kelvin: 2700 is a warm
            lamp, 6500 daylight, 7500 a cool LED.
        cast: Share of the light's color cast left after the camera's white
            balance: 0 removes it, 1 keeps all of it.
        exposure: Brightness factor of the whole image.
        blur_sigma: Gaussian blur, standard deviation in pixels.
        noise_sigma: Sensor noise, standard deviation on the 0-255 scale.
        jpeg_quality: JPEG quality the image is saved with.
    """

    seed: int = 0
    count: int = 2000
    image_size: tuple[int, int] = (640, 480)
    series: Weights = (("E24", 0.6), ("E96", 0.4))
    e24_five_band: float = 0.3
    decades: tuple[int, int] = (-1, 6)
    body_colors: Weights = (("tan", 0.4), ("beige", 0.3), ("light_blue", 0.3))
    lead_shapes: Weights = (("straight", 0.5), ("bent", 0.3), ("curved", 0.2))
    lead_metals: Weights = (("bright", 0.5), ("dull", 0.3), ("warm", 0.2))
    body_length: tuple[float, float] = (0.15, 0.55)
    backgrounds: Weights = (
        ("solid", 0.15),
        ("noise", 0.2),
        ("grid", 0.2),
        ("wood", 0.2),
        ("photo", 0.25),
    )
    photo_exclude: tuple[str, ...] = ()
    rotation: tuple[float, float] = (0.0, 360.0)
    perspective: tuple[float, float] = (0.0, 0.08)
    color_temperature: tuple[float, float] = (2700.0, 7500.0)
    cast: tuple[float, float] = (0.0, 0.5)
    exposure: tuple[float, float] = (0.8, 1.15)
    blur_sigma: tuple[float, float] = (0.0, 1.2)
    noise_sigma: tuple[float, float] = (0.0, 6.0)
    jpeg_quality: tuple[int, int] = (50, 95)

    @classmethod
    def from_mapping(cls, data: Mapping[str, object]) -> "SynthConfig":
        """Build the settings from a mapping, such as the parsed YAML file.

        Args:
            data: Setting name to value. Settings left out keep their default.

        Returns:
            The checked settings.

        Raises:
            ConfigError: If a setting is unknown, of the wrong type or out of
                range, or a weight setting gives every name weight 0.
        """
        known = [field.name for field in fields(cls)]
        values: dict[str, Any] = {}
        for key, value in data.items():
            if key not in known:
                raise ConfigError(
                    f"unknown setting {key!r}; the settings are: {', '.join(known)}"
                )
            values[key] = _parse(key, value)
        return cls(**values)


def _number(key: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigError(f"{key} must be a number, got {value!r}")
    return float(value)


def _whole(key: str, value: object, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{key} must be a whole number, got {value!r}")
    if not low <= value <= high:
        raise ConfigError(f"{key} must be {low} to {high}, got {value}")
    return value


def _pair(key: str, value: object) -> tuple[object, object]:
    if not isinstance(value, list | tuple) or len(value) != 2:
        raise ConfigError(f"{key} must be a list of two values, got {value!r}")
    return value[0], value[1]


def _range(key: str, value: object) -> tuple[float, float] | tuple[int, int]:
    low, high, whole = _RANGE_BOUNDS[key]
    first, second = _pair(key, value)
    if whole:
        pair: tuple[float, float] = (
            _whole(key, first, int(low), int(high)),
            _whole(key, second, int(low), int(high)),
        )
    else:
        pair = (_number(key, first), _number(key, second))
        if not low <= pair[0] <= high or not low <= pair[1] <= high:
            raise ConfigError(f"{key} must lie within {low:g} to {high:g}, got {value}")
    if pair[0] > pair[1]:
        raise ConfigError(f"{key} must be [low, high], got {value}")
    return (int(pair[0]), int(pair[1])) if whole else pair


def _weights(key: str, value: object) -> Weights:
    names = _WEIGHT_NAMES[key]
    if not isinstance(value, Mapping):
        raise ConfigError(f"{key} must map names to weights, got {value!r}")
    unknown = [str(name) for name in value if name not in names]
    if unknown:
        raise ConfigError(
            f"{key} has the unknown name {unknown[0]!r}; the names are: "
            + ", ".join(names)
        )
    weights = tuple((name, _number(key, value.get(name, 0))) for name in names)
    if any(weight < 0 for _, weight in weights):
        raise ConfigError(f"{key} weights must not be negative, got {dict(value)}")
    if not sum(weight for _, weight in weights) > 0:
        raise ConfigError(f"{key} must give some name a weight above 0")
    return weights


def _parse(key: str, value: object) -> object:
    """Check one setting and return it in the type SynthConfig holds."""
    if key in _WEIGHT_NAMES:
        return _weights(key, value)
    if key in _RANGE_BOUNDS:
        return _range(key, value)
    if key == "seed":
        return _whole(key, value, 0, 2**63 - 1)
    if key == "count":
        return _whole(key, value, 1, _MAX_COUNT)
    if key == "image_size":
        width, height = _pair(key, value)
        return (
            _whole(key, width, _MIN_SIDE, _MAX_SIDE),
            _whole(key, height, _MIN_SIDE, _MAX_SIDE),
        )
    if key == "e24_five_band":
        share = _number(key, value)
        if not 0 <= share <= 1:
            raise ConfigError(f"{key} must be 0 to 1, got {value}")
        return share
    assert key == "photo_exclude", key  # a new setting needs a case above
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ConfigError(f"{key} must be a list of image ids, got {value!r}")
    return tuple(value)
