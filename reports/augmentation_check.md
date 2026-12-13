# Augmentation check

Made by `scripts/check_augmentation.py` (`make check-augmentation`) with
`configs/augment.yaml`, seed 0: 8 painted band crops per color, each
augmented 8 times with every augmentation applied at once (each
chance set to 1). A shift is the change of the mean CIELAB color of the
middle of a crop. Why these tolerances:
[docs/decisions/0013](../docs/decisions/0013-color-safe-augmentation.md).

- Hue tolerance (chromatic colors): 10.0°, half the red to
  orange paint hue gap of 20.8°.
- Chroma tolerance (black, grey, white, silver): a gain of at most
  10.0.

| Color | Kind | Crops | Mean ΔE | Mean ΔL | Mean \|Δh\| | Max \|Δh\| | Max chroma gain | Result |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| black | achromatic | 64 | 2.5 | -1.9 | n/a | n/a | +2.0 | pass |
| brown | chromatic | 64 | 4.8 | -3.0 | 2.5° | 7.2° | +3.9 | pass |
| red | chromatic | 64 | 8.6 | -4.6 | 1.0° | 2.8° | +6.7 | pass |
| orange | chromatic | 64 | 10.5 | -7.0 | 1.3° | 2.9° | +7.2 | pass |
| yellow | chromatic | 64 | 10.9 | -7.9 | 1.5° | 4.1° | +3.2 | pass |
| green | chromatic | 64 | 8.3 | -6.1 | 1.3° | 3.5° | +4.9 | pass |
| blue | chromatic | 64 | 6.9 | -3.7 | 1.3° | 4.5° | +4.9 | pass |
| violet | chromatic | 64 | 7.0 | -4.5 | 0.9° | 3.3° | +3.9 | pass |
| grey | achromatic | 64 | 7.0 | -6.3 | n/a | n/a | +2.5 | pass |
| white | achromatic | 64 | 8.9 | -8.4 | n/a | n/a | +1.9 | pass |
| gold | chromatic | 64 | 7.6 | -5.9 | 1.6° | 5.0° | +4.1 | pass |
| silver | achromatic | 64 | 8.0 | -7.2 | n/a | n/a | +1.4 | pass |

Chromatic colors are judged by hue, achromatic ones by chroma gain. The
hue of a near-gray color swings with any slight tint, so it is not shown.
ΔE is the CIELAB distance (1976) and ΔL the change of lightness.

## The band paints in CIELAB

The paints of `ohmsight/synth/resistor.py`, under neutral light, before
shading: lightness L, chroma C (distance from gray) and hue angle h.

| Color | L | C | h |
| --- | ---: | ---: | ---: |
| black | 10.0 | 2.3 | 303.4° |
| brown | 32.3 | 31.5 | 54.9° |
| red | 42.3 | 71.6 | 34.6° |
| orange | 60.7 | 74.3 | 55.4° |
| yellow | 81.5 | 74.6 | 91.3° |
| green | 49.3 | 52.0 | 146.7° |
| blue | 37.2 | 59.0 | 290.2° |
| violet | 37.8 | 57.2 | 317.7° |
| grey | 54.4 | 1.1 | 290.3° |
| white | 93.2 | 3.1 | 109.9° |
| gold | 59.9 | 46.0 | 81.4° |
| silver | 75.7 | 3.2 | 290.5° |
