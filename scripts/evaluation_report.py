"""The evaluation's reports, written from its metrics record (``evaluate.py``).

Every number here is read from the record that ``reports/metrics.json``
holds, never typed in: the Markdown reports, the failures figure, the web
app's metrics and the model card's metrics block. Sentences about the
failures are chosen by rules from the counts, and say which counts.
"""

import io
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from PIL import Image, ImageDraw, ImageFont, ImageOps

from crop_samples import COPPER, CORNER, GROUND, INK, NAVY, TILE_FILL

CARD_START: Final = "<!-- metrics:start (written by make eval; do not edit) -->"
CARD_END: Final = "<!-- metrics:end -->"
WEB_FORMAT: Final = "ohmsight-web-metrics-1"
NOT_MEASURED: Final = "not measurable"

SETS: Final = ("test split", "real-world")
GROUP_TITLES: Final = {
    "set": "Set",
    "source": "Source dataset",
    "band_count": "Band count",
    "lighting": "Lighting",
    "background": "Background",
    "camera": "Camera",
}
STAGE_NAMES: Final = {
    "prepare": "prepare (EXIF, RGB, shrink)",
    "detect": "detect resistor",
    "crop": "crop and level",
    "bands": "find bands",
    "color": "classify colors",
    "decode": "decode",
    "total": "full pipeline",
}
LIMITATIONS: Final = (
    "Through-hole resistors with color bands only: SMD resistors (printed codes)"
    " are out of scope.",
    "Colored lighting shifts band colors; the color classifier has not been"
    " measured under it.",
    "Worn, dirty or discolored bands, and body colors close to a band color,"
    " can be misread.",
    "3-band and 6-band resistors (tempco) were not in the training data: they"
    " can be decoded, but the models have not been checked on them.",
    "The detector was trained on one public dataset; other cameras and"
    " backgrounds are untested until the real-world set exists.",
)


# --- Formatting -----------------------------------------------------------------------


def pct(rate: float | None) -> str:
    """A rate as a percentage with one decimal, or n/a."""
    return "n/a" if rate is None else f"{100 * rate:.1f}%"


def num(value: float | None, digits: int = 3) -> str:
    """A number with ``digits`` decimals, or n/a."""
    return "n/a" if value is None else f"{value:.{digits}f}"


def plural(count: int, word: str) -> str:
    """``1 band``, ``2 bands``, ``2 boxes``."""
    if count == 1:
        return f"1 {word}"
    return f"{count} {word}{'es' if word.endswith(('s', 'x')) else 's'}"


def of(count: int, total: int, rate: float | None) -> str:
    """``3 of 8 (37.5%)``, or n/a when the total is 0."""
    return "n/a" if not total else f"{count} of {total} ({pct(rate)})"


def measured(entry: Mapping[str, Any] | None) -> bool:
    """True if a metric record holds numbers, not a missing reason."""
    return entry is not None and bool(entry) and entry.get("measured", True) is True


def why(entry: Mapping[str, Any] | None) -> str:
    """``not measurable: <reason>``."""
    reason = (entry or {}).get("missing", "no data")
    return f"{NOT_MEASURED}: {reason}"


def machine_text(machine: Mapping[str, Any]) -> str:
    """The machine latency was measured on, in one sentence (``evaluate.machine``)."""
    ram = machine["ram_gb"]
    return (
        f"{machine['cpu']}, {machine['logical_cores']} logical cores,"
        f" {'unknown' if ram is None else f'{ram} GB'} RAM; {machine['os']};"
        f" Python {machine['python']}, onnxruntime {machine['onnxruntime']}"
        f" ({', '.join(machine['onnxruntime_providers'])}); GPU:"
        f" {machine['gpu'] or 'none'}."
    )


def threading_text(threads: int, spinning: bool) -> str:
    """An ONNX Runtime threading setting: ``4 threads, spinning off``."""
    count = "ONNX Runtime's thread count" if threads == 0 else plural(threads, "thread")
    return f"{count}, spinning {'on' if spinning else 'off'}"


_NUMBER = re.compile(r"-?[\d.,]+%?")


def _numeric(column: Sequence[Any]) -> bool:
    cells = [str(cell) for cell in column if str(cell) != ""]
    return bool(cells) and all(_NUMBER.fullmatch(cell) for cell in cells)


def table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    """A Markdown table; columns of numbers right-aligned, the others left."""
    align = [
        "--:" if index and _numeric([row[index] for row in rows]) else "---"
        for index in range(len(header))
    ]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(align) + " |"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return lines


def _escape(text: str) -> str:
    return text.replace("|", "\\|")


# --- Shared pieces --------------------------------------------------------------------


def _sets(record: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """The end-to-end summaries of each set (missing if it has no photos)."""
    by_set = record["end_to_end"]["by"].get("set", {})
    return {name: by_set.get(name, {}) for name in SETS}


def _exact(summary: Mapping[str, Any]) -> str:
    if not summary or not summary.get("verifiable"):
        return NOT_MEASURED
    return of(summary["exact"], summary["verifiable"], summary["exact_rate"])


def _within(summary: Mapping[str, Any]) -> str:
    if not summary or not summary.get("verifiable"):
        return NOT_MEASURED
    return of(
        summary["within_one_step"],
        summary["verifiable"],
        summary["within_one_step_rate"],
    )


def _wrong(summary: Mapping[str, Any]) -> str:
    if not summary or not summary.get("verifiable"):
        return NOT_MEASURED
    return of(
        summary["confidently_wrong"],
        summary["verifiable"],
        summary["confidently_wrong_rate"],
    )


def _answered(summary: Mapping[str, Any]) -> str:
    if not summary or not summary.get("with_resistor"):
        return "n/a"
    return of(summary["answered"], summary["with_resistor"], summary["answered_rate"])


def _alarms(summary: Mapping[str, Any]) -> str:
    if not summary or not summary.get("without_resistor"):
        return "n/a"
    return of(
        summary["false_alarms"],
        summary["without_resistor"],
        summary["false_alarm_rate"],
    )


def _set_value(entry: Mapping[str, Any], keys: tuple[str, str, str], name: str) -> str:
    """``count of total (rate)`` of one set's group, by the three keys."""
    by = entry.get("by", {}).get("set", {})
    group = by.get(name)
    if not group or not group.get("measured"):
        return NOT_MEASURED
    return of(group[keys[0]], group[keys[1]], group[keys[2]])


def _total_latency(record: Mapping[str, Any]) -> str:
    cpu = record["latency"]["cpu"]
    if not measured(cpu):
        return why(cpu)
    total = cpu["stages"].get("total")
    if not total:
        return "n/a"
    return f"{total['median_ms']:.0f} ms median, {total['p95_ms']:.0f} ms p95 (CPU)"


def glance(record: Mapping[str, Any]) -> list[str]:
    """The headline table: each metric on the test split and the real-world set."""
    sets = _sets(record)
    test, real = sets["test split"], sets["real-world"]
    detection = record["detection"]["test"]
    found = record["detection"]["real_world"]
    if measured(detection):
        map50 = (
            f"mAP@50 {num(detection['map50'])}, mAP@50-95 {num(detection['map50_95'])}"
        )
        point = (
            f"precision {num(detection['precision'])}, recall"
            f" {num(detection['recall'])} at score >= {detection['score_threshold']}"
        )
    else:
        map50 = point = why(detection)
    real_found = (
        of(found["found"], found["photos"], found["rate"]) + " found"
        if measured(found) and found.get("photos")
        else why(found)
        if not measured(found)
        else "n/a"
    )
    bands = record["bands"]
    colors = record["colors"]
    rows = [
        ["Resistor detection", map50, "boxes not labelled"],
        ["Detection at the pipeline's threshold", point, real_found],
        [
            "Band count accuracy (pipeline)",
            _set_value(bands, ("right", "resistors", "accuracy"), "test split"),
            _set_value(bands, ("right", "resistors", "accuracy"), "real-world"),
        ],
        [
            "Color accuracy (pipeline bands)",
            _color_set(colors, "test split"),
            _color_set(colors, "real-world"),
        ],
        ["Exact match: value and tolerance", _exact(test), _exact(real)],
        ["Within one E-series step", _within(test), _within(real)],
        ["Confidently wrong", _wrong(test), _wrong(real)],
        ["Answered with a confident value", _answered(test), _answered(real)],
        ["False alarms (photos without a resistor)", _alarms(test), _alarms(real)],
    ]
    lines = table(["Metric", "Test split", "Real-world set"], rows)
    lines += ["", f"Latency on this machine: {_total_latency(record)}."]
    return lines


def _color_set(colors: Mapping[str, Any], name: str) -> str:
    group = colors.get("by", {}).get("set", {}).get(name)
    if not group or not group.get("measured"):
        return NOT_MEASURED
    return f"{group['bands']} bands, {pct(group['accuracy'])}"


def measurable(record: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    """What each metric needs, and whether it was measured."""
    data = record["data"]
    rows: list[tuple[str, str, str]] = []

    def add(what: str, where: str, entry: Mapping[str, Any] | None) -> None:
        rows.append((what, where, "measured" if measured(entry) else why(entry)))

    add("Detection (mAP, precision, recall)", "test split", record["detection"]["test"])
    add("Resistor found", "real-world", record["detection"]["real_world"])
    add(
        "Band localizer on labelled crops",
        "test split",
        record["bands"]["labelled_test_crops"],
    )
    add("Band count of the pipeline", "both", record["bands"]["pipeline"])
    add(
        "Color classifiers on labelled crops",
        "test split",
        record["colors"]["labelled_test_crops"],
    )
    add("Colors of the pipeline's bands", "both", record["colors"]["pipeline"])
    verifiable = record["end_to_end"]["all"]["verifiable"]
    rows.append(
        (
            "End to end: exact match, within one step, confidently wrong",
            "both",
            "measured"
            if verifiable
            else f"{NOT_MEASURED}: no photo with a labelled value"
            f" ({data['test']['photos_with_values']} in the test split,"
            f" {data['real_world']['photos']} real-world photos)",
        )
    )
    rows.append(("Answered, false alarms, where the cascade stops", "both", "measured"))
    add("Latency on the CPU", "this machine", record["latency"]["cpu"])
    add("Latency on a GPU", "this machine", record["latency"]["gpu"])
    return rows


# --- evaluation.md --------------------------------------------------------------------


def _header(record: Mapping[str, Any], title: str) -> list[str]:
    dirty = " with uncommitted changes" if record["git_dirty"] else ""
    commit = (record["git_commit"] or "unknown")[:7]
    return [
        f"# {title}",
        "",
        f"Generated by `{record['command']}` (`scripts/evaluate.py`) on"
        f" {record['created']}, from commit `{commit}`{dirty}. Every number is in"
        " `reports/metrics.json`; do not edit this file, run `make eval` again.",
        "",
    ]


def _summary_rows(groups: Mapping[str, Mapping[str, Any]]) -> list[list[Any]]:
    return [
        [
            _escape(name),
            summary["photos"],
            summary["with_resistor"],
            summary["verifiable"],
            _exact(summary),
            _within(summary),
            _wrong(summary),
            _answered(summary),
            _alarms(summary),
        ]
        for name, summary in groups.items()
    ]


SUMMARY_HEADER: Final = [
    "Group",
    "Photos",
    "With a resistor",
    "Value labelled",
    "Exact match",
    "Within one step",
    "Confidently wrong",
    "Answered",
    "False alarms",
]


def _detection_section(record: Mapping[str, Any]) -> list[str]:
    test = record["detection"]["test"]
    lines = ["## 1. Detection", ""]
    if not measured(test):
        return [*lines, why(test), ""]
    lines += [
        f"On the {test['images']} test photos ({test['images_without_resistor']}"
        f" without a resistor, {test['labelled_boxes']} labelled resistors). mAP is"
        " over every score (COCO-style, `ohmsight.eval.detection`). Precision and"
        " recall are at the pipeline's fixed threshold (score >="
        f" {test['score_threshold']}), not at the best F1 of the test labels, which"
        " would tune on the test split.",
        "",
    ]
    lines += table(
        ["Source", "Photos", "Resistors", "mAP@50", "mAP@50-95", "Precision", "Recall"],
        [
            [
                "all",
                test["images"],
                test["labelled_boxes"],
                num(test["map50"]),
                num(test["map50_95"]),
                num(test["precision"]),
                num(test["recall"]),
            ]
        ]
        + [
            [
                _escape(source),
                entry["images"],
                entry["labelled_boxes"],
                num(entry["map50"]),
                num(entry["map50_95"]),
                num(entry["precision"]),
                num(entry["recall"]),
            ]
            if measured(entry)
            else [_escape(source), "", "", why(entry), "", "", ""]
            for source, entry in test["by_source"].items()
        ],
    )
    lines += [
        "",
        f"At that threshold: {plural(test['true_positives'], 'resistor')} found,"
        f" {plural(test['false_positives'], 'box')} on something else,"
        f" {plural(test['missed'], 'resistor')} missed, and"
        f" {test['images_without_resistor_with_a_box']} of the"
        f" {test['images_without_resistor']} photos without a resistor got a box.",
        "",
    ]
    real = record["detection"]["real_world"]
    if measured(real) and real.get("photos"):
        lines += [
            "Real-world photos have no labelled boxes: a resistor was found in"
            f" {of(real['found'], real['photos'], real['rate'])}.",
            "",
        ]
    return lines


def _bands_section(record: Mapping[str, Any]) -> list[str]:
    bands = record["bands"]
    lines = ["## 2. Band count", ""]
    crops = bands["labelled_test_crops"]
    lines.append(
        "**Band localizer on your labelled test crops** (the stage alone, at the"
        " pipeline's band threshold): "
        + (
            f"count right on {pct(crops['count_accuracy'])} of {crops['crops']} crops,"
            f" whole sequence right on {pct(crops['order_accuracy'])}, mean IoU"
            f" {num(crops['mean_iou'])}, mAP@50 {num(crops['map50'])}."
            if measured(crops)
            else why(crops)
        )
    )
    lines.append("")
    pipeline = bands["pipeline"]
    lines.append(
        "**Bands the pipeline found** on resistors with a known band count: "
        + (
            of(pipeline["right"], pipeline["resistors"], pipeline["accuracy"])
            + " right; found minus true: "
            + ", ".join(f"{k}: {v}" for k, v in pipeline["found_minus_true"].items())
            + "."
            if measured(pipeline)
            else why(pipeline)
        )
    )
    lines.append("")
    lines += _group_tables(
        bands["by"],
        ["Group", "Resistors", "Band count right"],
        lambda entry: [
            entry["resistors"],
            of(entry["right"], entry["resistors"], entry["accuracy"]),
        ],
    )
    return lines


def _group_tables(
    by: Mapping[str, Mapping[str, Mapping[str, Any]]],
    header: Sequence[str],
    cells: Any,
) -> list[str]:
    lines = []
    for attribute, groups in by.items():
        rows = [
            [_escape(name), *cells(entry)]
            if measured(entry)
            else [_escape(name), *([""] * (len(header) - 2)), why(entry)]
            for name, entry in groups.items()
        ]
        if any(measured(entry) for entry in groups.values()):
            lines += [f"By {GROUP_TITLES[attribute].lower()}:", ""]
            lines += table(header, rows)
            lines.append("")
    return lines


def _confusion_table(confusion: Mapping[str, Any]) -> list[str]:
    order = confusion["order"]
    counts = confusion["counts"]
    used = [i for i in range(len(order)) if sum(counts[i]) or sum(r[i] for r in counts)]
    header = ["true \\ predicted", *[order[i] for i in used]]
    rows = [[order[i], *[counts[i][j] or "" for j in used]] for i in used]
    return table(header, rows)


def _colors_section(record: Mapping[str, Any]) -> list[str]:
    colors = record["colors"]
    lines = ["## 3. Colors", ""]
    crops = colors["labelled_test_crops"]
    if measured(crops):
        names = list(crops["classifiers"])
        lines += [
            "**Color classifiers on your labelled test band crops** (the stage alone):",
            "",
        ]
        lines += table(
            [
                "Classifier",
                "Bands",
                "Accuracy",
                "Balanced accuracy",
                "ECE (calibrated)",
            ],
            [
                [
                    name,
                    entry["bands"],
                    pct(entry["accuracy"]),
                    pct(entry["balanced_accuracy"]),
                    num(entry["ece_calibrated"]),
                ]
                for name, entry in crops["classifiers"].items()
            ],
        )
        main = crops["classifiers"][names[0]]
        lines += ["", f"Per color ({names[0]}):", ""]
        lines += table(
            ["Color", "Bands", "Recall", "Precision"],
            [
                [color, entry["bands"], pct(entry["recall"]), pct(entry["precision"])]
                for color, entry in main["per_color"].items()
                if entry["bands"]
            ],
        )
        lines += ["", f"Confusion matrix ({names[0]}):", ""]
        lines += _confusion_table(main["confusion"])
        lines.append("")
    else:
        lines += [
            "**Color classifiers on your labelled test band crops**: " + why(crops),
            "",
        ]
    pipeline = colors["pipeline"]
    if measured(pipeline):
        lines += [
            "**Colors of the bands the pipeline found**, on resistors read with the"
            " right band count, paired in the direction that matches better:"
            f" {pipeline['bands']} bands, accuracy {pct(pipeline['accuracy'])}.",
            "",
        ]
        lines += table(
            ["Color", "Bands", "Recall"],
            [
                [color, entry["bands"], pct(entry["recall"])]
                for color, entry in pipeline["per_color"].items()
                if entry["bands"]
            ],
        )
        lines += ["", "Confusion matrix:", ""]
        lines += _confusion_table(pipeline["confusion"])
        lines.append("")
    else:
        lines += ["**Colors of the bands the pipeline found**: " + why(pipeline), ""]
    lines += _group_tables(
        colors["by"],
        ["Group", "Bands", "Accuracy"],
        lambda entry: [entry["bands"], pct(entry["accuracy"])],
    )
    return lines


def _end_to_end_section(record: Mapping[str, Any]) -> list[str]:
    end = record["end_to_end"]
    lines = [
        "## 4. End to end",
        "",
        "Exact match: the best guess has the true value **and** tolerance (a"
        " low-confidence best guess counts: the app shows it, with a warning)."
        " Within one step: the best guess, rounded to the E series of the true"
        " tolerance, is the true value or a neighbor. Confidently wrong: a wrong"
        " value given without a warning. These three are over the photos whose"
        " resistor value is labelled. Answered: photos with a resistor given a"
        " value without a warning, right or not. False alarms: photos without a"
        " resistor where a box was read. Definitions: `ohmsight/eval/endtoend.py`.",
        "",
    ]
    lines += table(SUMMARY_HEADER, _summary_rows({"all photos": end["all"]}))
    lines.append("")
    for attribute, groups in end["by"].items():
        lines += [f"### By {GROUP_TITLES[attribute].lower()}", ""]
        lines += table(SUMMARY_HEADER, _summary_rows(groups))
        lines.append("")
    outcomes = end["all"]["outcomes"]
    lines += ["Outcomes of all photos:", ""]
    lines += table(["Outcome", "Photos"], [[k, v] for k, v in outcomes.items() if v])
    lines.append("")
    return lines


def _variant_row(
    record: Mapping[str, Any], key: str, *, detection: bool, colors: bool
) -> list[Any]:
    entry = record["variants"].get(key, {})
    name = entry.get("name", key)
    if not measured(entry):
        how = entry.get("how")
        text = why(entry) + (f". To run it: {how}" if how else "")
        return [f"`{key}`: {_escape(name)}", _escape(text), "", "", "", "", ""]
    by_set = entry["by_set"]
    test, real = by_set.get("test split", {}), by_set.get("real-world", {})
    extra = ""
    if detection:
        found = entry.get("detection") if key != "cnn" else record["detection"]["test"]
        extra = (
            f"mAP@50 {num(found['map50'])}, recall {num(found['recall'])}"
            if measured(found)
            else why(found)
        )
    if colors:
        crops = record["colors"]["labelled_test_crops"]
        if measured(crops) and key in crops["classifiers"]:
            extra = f"labelled crops: {pct(crops['classifiers'][key]['accuracy'])}"
        else:
            extra = f"labelled crops: {NOT_MEASURED} (section 3)"
    return [
        f"`{key}`: {_escape(name)}",
        _exact(entry["end_to_end"]),
        _within(entry["end_to_end"]),
        _wrong(entry["end_to_end"]),
        f"{_answered(test)} / {_answered(real)}",
        _alarms(test),
        _escape(extra),
    ]


def _ablations_section(record: Mapping[str, Any]) -> list[str]:
    lines = [
        "## 5. Ablations",
        "",
        "Each variant is a separate run of the pipeline on the same photos with"
        " the same thresholds; only the named part changes. They describe, they"
        " do not choose: picking a variant because it wins here would be tuning"
        " on the test split. A change they suggest is a proposed next experiment,"
        " decided on val.",
        "",
    ]
    header = [
        "Variant",
        "Exact match",
        "Within one step",
        "Confidently wrong",
        "Answered (test / real-world)",
        "False alarms (test)",
        "Stage metric",
    ]
    for ablation in record["ablations"]:
        lines += [f"### {ablation['question']}", ""]
        if ablation["key"] == "band_count":
            main = record["variants"].get("cnn", {})
            groups = main.get("by_band_count", {}) if measured(main) else {}
            rows = [
                [f"{name}-band resistors", *_summary_rows({name: groups[name]})[0][1:]]
                if name in groups and groups[name]["verifiable"]
                else [
                    f"{name}-band resistors",
                    f"{NOT_MEASURED}: no {name}-band resistor with a labelled value",
                    *([""] * 7),
                ]
                for name in ablation["groups"]
            ]
            lines += [
                "The shipped system on the 4-band and on the 5-band resistors among"
                " the same photos (a comparison of subsets, not a retraining).",
                "",
            ]
            lines += table(SUMMARY_HEADER, rows)
            lines.append("")
            continue
        detection = ablation["key"] == "synthetic_data"
        colors = ablation["key"] in ("classical_vs_cnn", "white_balance")
        lines += table(
            header,
            [
                _variant_row(record, key, detection=detection, colors=colors)
                for key in ablation["variants"]
            ],
        )
        if ablation["key"] == "synthetic_data":
            training = record["data"]["training"]["labelled_real_band_crops"]
            lines += [
                "",
                "The band localizer and the color classifier cannot be trained"
                " without synthetic images yet: they have"
                f" {sum(training.values()) if training else 0} labelled real crops"
                " (docs/band_labels.md).",
            ]
        lines.append("")
    return lines


def _latency_section(record: Mapping[str, Any]) -> list[str]:
    latency = record["latency"]
    cpu = latency["cpu"]
    lines = ["## 6. Latency", "", f"Machine: {machine_text(latency['machine'])}", ""]
    if not measured(cpu):
        return [*lines, f"CPU: {why(cpu)}", "", f"GPU: {why(latency['gpu'])}", ""]
    threading = cpu["onnxruntime_threading"]
    lines += [
        f"CPU: {cpu['warmup']} warm-up runs, then {cpu['runs']} timed runs cycling"
        f" through {cpu['photos']} photos with a resistor, read into memory first."
        " A stage's numbers are over the runs it ran in: a run that stops early"
        " (no resistor found, too few bands, ...) skips the later stages. Each"
        " model runs with"
        f" {threading_text(threading['threads'], threading['spinning'])}"
        " ([decision 0022](../docs/decisions/0022-onnx-threading.md)).",
        "",
    ]
    lines += table(
        ["Stage", "Runs", "Median (ms)", "p95 (ms)"],
        [
            [
                STAGE_NAMES.get(stage, stage),
                entry["runs"],
                entry["median_ms"],
                entry["p95_ms"],
            ]
            for stage, entry in cpu["stages"].items()
        ],
    )
    lines += ["", f"GPU: {why(latency['gpu'])}.", ""]
    return lines


def evaluation_markdown(record: Mapping[str, Any]) -> str:
    """Write ``reports/evaluation.md`` from the metrics record."""
    data = record["data"]
    settings = record["settings"]
    test, real = data["test"], data["real_world"]
    lines = _header(record, "OhmSight evaluation")
    lines += [
        "Nothing was fitted or tuned on the test split or the real-world set. The"
        " thresholds are the pipeline's defaults (detector"
        f" {settings['detector_confidence']}, bands {settings['band_confidence']},"
        f" overall confidence {settings['min_confidence']}); the classical"
        " baseline is fitted on train crops and calibrated on the"
        f" {data['baseline_temperature_fitted_on'] or 'val crops'}. Changes the"
        " results suggest are listed as proposed next experiments. Method:"
        " [decision 0021](../docs/decisions/0021-evaluation.md).",
        "",
        "## At a glance",
        "",
        *glance(record),
        "",
        "## What could be measured",
        "",
        *table(
            ["Metric", "Set", "Status"],
            [[a, b, _escape(c)] for a, b, c in measurable(record)],
        ),
        "",
        "## Data",
        "",
        f"- **Frozen test split**: {test['photos']} photos, {test['with_resistor']}"
        f" with a resistor ({test['resistor_boxes']} labelled resistor boxes) and"
        f" {test['without_resistor']} without; {test['resistors_with_colors']}"
        f" resistors with labelled band colors, {test['photos_with_values']} photos"
        " whose every resistor has them.",
        f"- **Real-world set**: {real['files']} photos found, {real['photos']} with"
        f" valid labels; {len(real['problems'])} problems,"
        f" {real['warnings']} warnings (`make validate-real-world`).",
    ]
    for problem in test["label_problems"] + real["problems"]:
        lines.append(f"  - left out: {_escape(problem)}")
    lines += ["", "## Models", ""]
    lines += table(
        ["Model", "File", "Size (MB)", "Run", "Input", "SHA-256"],
        [
            [
                name,
                m["file"],
                m["size_mb"],
                m["version"],
                m["input"],
                f"`{m['sha256'][:12]}`",
            ]
            for name, m in record["models"].items()
        ],
    )
    lines.append("")
    lines += _detection_section(record)
    lines += _bands_section(record)
    lines += _colors_section(record)
    lines += _end_to_end_section(record)
    lines += _ablations_section(record)
    lines += _latency_section(record)
    failures = record["failures"]
    lines += [
        "## 7. Error analysis",
        "",
        f"{failures['total']} failures; the {failures['shown']} worst, with what they"
        " have in common: [failures.md](failures.md) and"
        " [failures.png](failures.png).",
        "",
        *[f"- {line}" for line in diagnosis(record)],
        "",
        "## 8. Proposed next experiments",
        "",
        "Not done here, and never decided on the test split:",
        "",
        *[f"{i}. {line}" for i, line in enumerate(proposals(record), start=1)],
        "",
        "## Reproduce",
        "",
        "```text",
        "make eval",
        "```",
        "",
    ]
    return "\n".join(lines)


# --- Diagnosis ------------------------------------------------------------------------


def diagnosis(record: Mapping[str, Any]) -> list[str]:
    """Sentences on the main causes of failure, each from counts in the record."""
    failures = record["failures"]
    evidence = failures["evidence"]
    lines = []
    for name, entry in failures["funnel"].items():
        steps = entry["steps"]
        total = steps[0]["photos"]
        if not total:
            continue
        stops = entry["stopped_by"]
        main = [(reason, count) for reason, count in stops.items() if reason != "value"]
        path = ", ".join(f"{step['step']} {step['photos']}" for step in steps[1:])
        text = f"{name}: of {total} photos with a resistor, {path}."
        if main:
            reason, count = main[0]
            share = of(count, total, count / total)
            text += f" The most common stop is **{reason}**: {share}."
        lines.append(text)
    few = evidence["too_few_bands"]
    if few["photos"]:
        found = ", ".join(
            f"{plural(int(k), 'band')} on {plural(v, 'photo')}"
            for k, v in few["bands_found"].items()
        )
        text = f"Too few bands ({plural(few['photos'], 'photo')}): the localizer found"
        text += f" {found}."
        small = few["median_box_long_side_px"]
        passed = few["median_box_long_side_px_of_photos_with_3_bands_or_more"]
        if small is not None and passed is not None:
            text += (
                f" Their resistor boxes have a median long side of {small:.0f} px,"
                f" against {passed:.0f} px where 3 bands or more were found."
            )
        elif small is not None:
            text += f" Their resistor boxes have a median long side of {small:.0f} px."
        if few["median_band_score"] is not None:
            text += (
                f" The bands it did find scored {few['median_band_score']} (median)."
            )
        lines.append(text)
    missed = evidence["missed"]
    if missed["photos"]:
        text = f"No resistor found in {missed['photos']} photos that have one."
        if missed["median_labelled_long_side_px"] is not None:
            text += (
                " Their labelled resistors have a median long side of"
                f" {missed['median_labelled_long_side_px']:.0f} px."
            )
        lines.append(text)
    alarms = evidence["false_alarms"]
    if alarms["photos"]:
        lines.append(
            f"False alarms: a box was read in {alarms['photos']} photos without a"
            f" resistor (median score {alarms['median_score']});"
            f" {alarms['with_a_value']} of them got a value."
        )
    unsure = evidence["low_confidence"]
    if unsure["photos"]:
        lines.append(
            f"Low confidence on {unsure['photos']} photos: the decoder was unsure on"
            f" {unsure['decoder_unsure']}; median overall confidence"
            f" {unsure['median_overall_confidence']}."
        )
    wrong = evidence["wrong_values"]
    if wrong["photos"]:
        text = f"Wrong values on {wrong['photos']} photos;"
        text += f" {wrong['band_count_off']} were read with the wrong band count."
        if wrong["color_confusions"]:
            pairs = ", ".join(
                f"{k} ({v})" for k, v in wrong["color_confusions"].items()
            )
            text += f" Most frequent color mix-ups (true -> read): {pairs}."
        lines.append(text)
    if evidence["color_temperature_at_lower_bound"]:
        lines.append(
            f"The color classifier's temperature is {evidence['color_temperature']},"
            " the lower end of the range it is fitted in: its probabilities are"
            " nearly 0 or 1, so the decoder's confidence says little on the photos"
            " where the colors are wrong."
        )
    if not record["end_to_end"]["all"]["verifiable"]:
        lines.append(
            "Whether the values read are right cannot be said yet: no photo has a"
            " labelled value. The causes above are where the cascade stops, not"
            " why values are wrong."
        )
    return lines


def proposals(record: Mapping[str, Any]) -> list[str]:
    """Next experiments the counts point to: proposed, not done."""
    evidence = record["failures"]["evidence"]
    data = record["data"]
    labelled = data["training"]["labelled_real_band_crops"]
    real_crops = sum(labelled.values()) if labelled else 0
    out = []
    if not data["real_world"]["photos"]:
        out.append(
            "Take and label the real-world photos (docs/capture_guide.md, `make"
            " validate-real-world`): they are the only set with values, lighting"
            " and background, so the end-to-end numbers and most breakdowns wait"
            " for them."
        )
    if not data["test"]["resistors_with_colors"]:
        out.append(
            "Label the band boxes and colors of the test crops"
            " (docs/band_labels.md): that measures the band localizer and the"
            " color classifiers on real crops, stage by stage."
        )
    if evidence["too_few_bands"]["photos"]:
        out.append(
            "The band localizer stops most photos and has been trained on"
            f" synthetic crops only ({real_crops} labelled real crops): label real"
            " val crops, set `val: real` in configs/bands.yaml, and compare its"
            " count accuracy on val before and after adding real train crops."
        )
    if evidence["missed"]["photos"]:
        out.append(
            "Missed resistors: run the synthetic-data ablation for the detector"
            " (section 5) and compare its recall on val."
        )
    if evidence["false_alarms"]["photos"]:
        out.append(
            "False alarms: choose the detector's threshold on val (it is"
            f" {record['settings']['detector_confidence']}, Ultralytics' default),"
            " never on these photos."
        )
    if evidence["color_temperature_at_lower_bound"]:
        out.append(
            "Refit the color temperature on real val crops (configs/color.yaml"
            " `val: real`): on the synthetic holdout it hit its lower bound."
        )
    if evidence["wrong_values"]["color_confusions"]:
        out.append(
            "Label more real bands of the colors mixed up most (above) and"
            " compare per-color recall on val."
        )
    return out


# --- failures.md ----------------------------------------------------------------------


def _bands_text(bands: Sequence[Mapping[str, Any]]) -> str:
    if not bands:
        return ""
    parts = []
    for band in bands:
        if band["top"]:
            parts.append(" ".join(f"{c} {p:.2f}" for c, p in band["top"][:2]))
        else:
            parts.append(f"(score {band['score']:.2f})")
    return " · ".join(parts)


def failures_markdown(record: Mapping[str, Any]) -> str:
    """Write ``reports/failures.md`` from the metrics record."""
    failures = record["failures"]
    lines = _header(record, "The worst failures")
    lines += [
        f"{failures['total']} of {record['end_to_end']['all']['photos']} photos"
        f" failed; the {failures['shown']} worst are below and in"
        " [failures.png](failures.png). Worst first: a wrong value given with"
        " confidence, a box on something that is not a labelled resistor, a"
        " false alarm, a wrong value flagged low confidence, then no value; within"
        " each, the higher confidence first.",
        "",
        "Failures by outcome:",
        "",
        *table(
            ["Outcome", "Photos"], [[k, v] for k, v in failures["by_outcome"].items()]
        ),
        "",
        "## Where the cascade stops",
        "",
    ]
    for name, entry in failures["funnel"].items():
        lines += [f"{name}:", ""]
        lines += table(
            ["Step", "Photos left"], [[s["step"], s["photos"]] for s in entry["steps"]]
        )
        lines += [
            "",
            "Stopped by: "
            + ", ".join(f"{k} {v}" for k, v in entry["stopped_by"].items())
            + ".",
            "",
        ]
    lines += ["## Diagnosis", "", *[f"- {line}" for line in diagnosis(record)], ""]
    lines += [
        "## Proposed next experiments",
        "",
        *[f"{i}. {line}" for i, line in enumerate(proposals(record), start=1)],
        "",
        "## The failures",
        "",
        "Bands, in the order found along the resistor: the two most probable"
        " colors of each band and their calibrated probabilities. Where the"
        " pipeline stopped before the color stage (too few bands, for example),"
        " the colors were never classified: only the band localizer's score of"
        " each band found is given, in parentheses.",
        "",
    ]
    lines += table(
        [
            "#",
            "Set",
            "Photo",
            "Outcome",
            "Stopped at",
            "Read",
            "True",
            "Confidence",
            "Bands",
        ],
        [
            [
                item["rank"],
                item["set"],
                f"`{item['photo']}`",
                item["outcome"],
                item["stopped_at"] or "",
                _escape(item["predicted"] or "none"),
                _escape(item["true"]),
                num(item["confidence"], 2),
                _escape(_bands_text(item["bands"])),
            ]
            for item in failures["items"]
        ],
    )
    lines.append("")
    return "\n".join(lines)


# --- failures.png ---------------------------------------------------------------------

COLUMNS: Final = 5
TILE: Final = (300, 200)  # px, the photo area of a tile
CAPTION: Final = 74  # px, four lines of text under it
GAP: Final = 16
HEADER: Final = 84
MARGIN: Final = 1.0  # the shown area: the box plus this share of its size each side


def _shown_area(
    item: Mapping[str, Any], size: tuple[int, int]
) -> tuple[float, float, float, float]:
    boxes = [item["box"]] if item["box"] else []
    if not boxes and item["labelled_boxes"]:
        boxes = item["labelled_boxes"]
    if not boxes:
        return (0.0, 0.0, float(size[0]), float(size[1]))
    left = min(b[0] for b in boxes)
    top = min(b[1] for b in boxes)
    right = max(b[2] for b in boxes)
    bottom = max(b[3] for b in boxes)
    side = max(right - left, bottom - top) * (0.5 + MARGIN)
    cx, cy = (left + right) / 2, (top + bottom) / 2
    return (
        max(0.0, cx - side),
        max(0.0, cy - side * TILE[1] / TILE[0]),
        min(float(size[0]), cx + side),
        min(float(size[1]), cy + side * TILE[1] / TILE[0]),
    )


def _frame(draw: ImageDraw.ImageDraw, left: int, top: int) -> None:
    right, bottom = left + TILE[0] - 1, top + TILE[1] - 1
    for x, y, dx, dy in (
        (left, top, 1, 1),
        (right, top, -1, 1),
        (left, bottom, 1, -1),
        (right, bottom, -1, -1),
    ):
        draw.line([(x, y), (x + dx * CORNER, y)], fill=COPPER, width=3)
        draw.line([(x, y), (x, y + dy * CORNER)], fill=COPPER, width=3)


def _placed(
    box: Sequence[float], origin: tuple[float, float], scale: float
) -> list[float]:
    """A photo box on the sheet: scaled, then moved to ``origin``."""
    return [
        origin[0] + box[0] * scale,
        origin[1] + box[1] * scale,
        origin[0] + box[2] * scale,
        origin[1] + box[3] * scale,
    ]


def _fit(text: str, draw: ImageDraw.ImageDraw, font: Any, width: int) -> str:
    if draw.textlength(text, font=font) <= width:
        return text
    while text and draw.textlength(text + "...", font=font) > width:
        text = text[:-1]
    return text + "..."


def _tile(item: Mapping[str, Any], path: Path | None) -> Image.Image:
    """The photo around the resistor, with its boxes, cut to the tile's size.

    Drawn on its own image, so a box outside the area shown stays in the tile.
    """
    tile = Image.new("RGB", TILE, TILE_FILL)
    if path is None or not path.is_file():
        return tile
    with Image.open(path) as opened:
        photo = ImageOps.exif_transpose(opened).convert("RGB")
    area = _shown_area(item, photo.size)
    region = photo.crop(
        (round(area[0]), round(area[1]), round(area[2]), round(area[3]))
    )
    scale = min(TILE[0] / max(1, region.width), TILE[1] / max(1, region.height))
    shown = region.resize(
        (max(1, round(region.width * scale)), max(1, round(region.height * scale))),
        Image.Resampling.LANCZOS,
    )
    x0, y0 = (TILE[0] - shown.width) // 2, (TILE[1] - shown.height) // 2
    tile.paste(shown, (x0, y0))
    draw = ImageDraw.Draw(tile)
    origin = (x0 - area[0] * scale, y0 - area[1] * scale)
    if item["box"]:
        draw.rectangle(_placed(item["box"], origin, scale), outline=COPPER, width=2)
    for box in item["labelled_boxes"] or []:
        draw.rectangle(_placed(box, origin, scale), outline=NAVY, width=2)
    return tile


def _bands_caption(bands: Sequence[Mapping[str, Any]]) -> str:
    """The top color of each band, or the scores of bands never classified."""
    if not bands:
        return "none found"
    if all(band["top"] for band in bands):
        return ", ".join(f"{b['top'][0][0]} {b['top'][0][1]:.2f}" for b in bands)
    scores = " ".join(f"{band['score']:.2f}" for band in bands)
    return f"{len(bands)} found (scores {scores}), colors not classified"


def failures_png(record: Mapping[str, Any], paths: Mapping[str, Path]) -> bytes:
    """Draw the worst failures: each photo around the resistor, with captions.

    Navy boxes are labelled resistors, the copper box is the one the pipeline
    read; the captions say so in words, so nothing relies on color alone.
    """
    items = record["failures"]["items"]
    rows = max(1, math.ceil(len(items) / COLUMNS))
    width = GAP + COLUMNS * (TILE[0] + GAP)
    height = HEADER + rows * (TILE[1] + CAPTION + GAP)
    sheet = Image.new("RGB", (width, height), GROUND)
    draw = ImageDraw.Draw(sheet)
    title = ImageFont.load_default(size=18)
    font = ImageFont.load_default(size=12)
    draw.text(
        (GAP, 14),
        f"The {len(items)} worst failures of {record['failures']['total']}, worst"
        " first (reports/failures.md)",
        fill=INK,
        font=title,
    )
    draw.text(
        (GAP, 44),
        "Navy box: labelled resistor. Copper box: the box the pipeline read."
        " Below each photo: read and true values, and the top color of each"
        " band where the pipeline got to the color stage.",
        fill=INK,
        font=font,
    )
    if not items:
        draw.text((GAP, HEADER), "No failures.", fill=INK, font=title)
    for index, item in enumerate(items):
        left = GAP + (index % COLUMNS) * (TILE[0] + GAP)
        top = HEADER + (index // COLUMNS) * (TILE[1] + CAPTION + GAP)
        sheet.paste(_tile(item, paths.get(item["photo"])), (left, top))
        _frame(draw, left, top)
        captions = [
            f"#{item['rank']} {item['outcome']} ({item['set']})",
            f"read: {item['predicted'] or item['stopped_at'] or 'nothing'}",
            f"true: {item['true']}",
            f"bands: {_bands_caption(item['bands'])}",
        ]
        for line, text in enumerate(captions):
            draw.text(
                (left, top + TILE[1] + 4 + 17 * line),
                _fit(text, draw, font, TILE[0]),
                fill=INK,
                font=font,
            )
    buffer = io.BytesIO()
    sheet.save(buffer, format="PNG")
    return buffer.getvalue()


# --- The web app's metrics ------------------------------------------------------------


def _headline(
    key: str, label: str, entry: Mapping[str, Any] | None, value: Any, unit: str
) -> dict[str, Any]:
    if entry is not None and measured(entry) and value is not None:
        return {
            "key": key,
            "label": label,
            "measured": True,
            "value": value,
            "unit": unit,
        }
    reason = (entry or {}).get("missing") or "no labelled data yet"
    return {
        "key": key,
        "label": label,
        "measured": False,
        "value": None,
        "unit": unit,
        "missing": reason,
    }


def web_metrics(record: Mapping[str, Any]) -> dict[str, Any]:
    """The subset the web app's "Model & performance" page reads.

    Each headline says whether it was measured; one that was not carries the
    reason, so the page never shows a made-up number. Rates are 0 to 1.
    """
    detection = record["detection"]["test"]
    end = record["end_to_end"]["all"]
    verifiable = {
        "measured": bool(end["verifiable"]),
        "missing": "no photo with a labelled value yet",
    }
    colors = record["colors"]["pipeline"]
    cpu = record["latency"]["cpu"]
    total = cpu["stages"].get("total", {}) if measured(cpu) else {}
    titles = {
        "detector": "Resistor detector",
        "bands": "Band localizer",
        "color": "Color classifier",
    }
    return {
        "format": WEB_FORMAT,
        "created": record["created"],
        "git_commit": record["git_commit"],
        "source": "reports/metrics.json, written by `make eval`",
        "models": [
            {
                "stage": titles.get(name, name),
                "file": model["file"],
                "architecture": model["architecture"],
                "input": model["input"],
                "size_mb": model["size_mb"],
                "version": model["version"],
            }
            for name, model in record["models"].items()
        ],
        "data": {
            "test_photos": record["data"]["test"]["photos"],
            "test_photos_with_resistor": record["data"]["test"]["with_resistor"],
            "photos_with_labelled_value": end["verifiable"],
            "real_world_photos": record["data"]["real_world"]["photos"],
        },
        "headline": [
            _headline(
                "detection_map50",
                "Resistor detection mAP@50 (test split)",
                detection,
                detection.get("map50"),
                "ratio",
            ),
            _headline(
                "detection_recall",
                "Resistors found at the app's threshold (test split)",
                detection,
                detection.get("recall"),
                "ratio",
            ),
            _headline(
                "exact_match",
                "Exact value and tolerance",
                verifiable,
                end["exact_rate"],
                "ratio",
            ),
            _headline(
                "within_one_step",
                "Within one E-series step",
                verifiable,
                end["within_one_step_rate"],
                "ratio",
            ),
            _headline(
                "confidently_wrong",
                "Wrong value shown without a warning",
                verifiable,
                end["confidently_wrong_rate"],
                "ratio",
            ),
            _headline(
                "color_accuracy",
                "Band colors right",
                colors,
                colors.get("accuracy"),
                "ratio",
            ),
            _headline(
                "latency_median",
                "Full pipeline, median on the CPU",
                cpu,
                total.get("median_ms"),
                "ms",
            ),
        ],
        "latency": {
            "device": f"CPU: {record['latency']['machine']['cpu']}",
            "stages": [
                {
                    "stage": STAGE_NAMES.get(stage, stage),
                    "median_ms": entry["median_ms"],
                    "p95_ms": entry["p95_ms"],
                }
                for stage, entry in (cpu["stages"].items() if measured(cpu) else [])
            ],
        },
        "per_color_recall": {
            color: entry["recall"] for color, entry in colors["per_color"].items()
        }
        if measured(colors)
        else None,
        "limitations": list(LIMITATIONS),
        "links": {
            "report": "reports/evaluation.md",
            "failures": "reports/failures.md",
            "model_card": "docs/MODEL_CARD.md",
        },
    }


# --- The model card -------------------------------------------------------------------

_BLOCK = re.compile(re.escape(CARD_START) + r".*?" + re.escape(CARD_END), re.DOTALL)


def check_card(text: str) -> None:
    """Check that the model card has its metrics markers, once each, in order.

    Raises:
        ValueError: If it does not; nothing is written then.
    """
    if text.count(CARD_START) != 1 or text.count(CARD_END) != 1:
        raise ValueError(
            "docs/MODEL_CARD.md must hold the metrics markers once each:"
            f" {CARD_START} and {CARD_END}"
        )
    if text.index(CARD_START) > text.index(CARD_END):
        raise ValueError("the model card's metrics markers are in the wrong order")


def card_block(record: Mapping[str, Any]) -> str:
    """The model card's metrics block: copied from the record, never typed."""
    training = record["data"]["training"]
    photos = training["detection_photos"]
    crops = training["band_color_crops"]
    by_count = training.get("synthetic_resistors_by_band_count", {})
    lines = [
        CARD_START,
        "",
        f"From `reports/metrics.json` ({record['created']}, commit"
        f" `{(record['git_commit'] or 'unknown')[:7]}`).",
        "",
        "**Training data, as counted by `make eval`:**",
        "",
        "- Detector photos (one public dataset, CC BY 4.0): train"
        f" {photos.get('train')}, val {photos.get('val')}, frozen test"
        f" {photos.get('test')}.",
        "- Band and color crops: "
        + (", ".join(f"{k}: {v}" for k, v in crops.items()) or "none found")
        + ".",
        "- Synthetic resistors by band count (train): "
        + (", ".join(f"{k} bands: {v}" for k, v in by_count.items()) or "none found")
        + ".",
        "- Labelled real band crops: "
        + (
            ", ".join(
                f"{k}: {v}" for k, v in training["labelled_real_band_crops"].items()
            )
            or "none"
        )
        + ".",
        "",
        "**Metrics** (full report: [reports/evaluation.md](../reports/evaluation.md)):",
        "",
        *glance(record),
        "",
        CARD_END,
    ]
    return "\n".join(lines)


def model_card(text: str, record: Mapping[str, Any]) -> str:
    """Return the model card with its metrics block written from the record.

    Raises:
        ValueError: If the markers are missing (``check_card``).
    """
    check_card(text)
    return _BLOCK.sub(lambda _: card_block(record), text)
