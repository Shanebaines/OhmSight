# 0008: Audit the raw datasets before converting them

- Date: 2026-12-13
- Status: accepted

## What

- `scripts/audit_data.py` (`make audit SRC=<folder>`, or the `OHMSIGHT_SRC`
  environment variable) reads a dataset folder and writes
  `data/manifest_raw.csv` (one row per image) and `reports/data_audit.md`.
  It only reads the folder, and refuses to write any output inside it.
- **Sources and splits.** Each top-level folder is one source dataset.
  Split folders (`train`, `valid`, `test`) and layout folders (`images`,
  `labels`) at the top belong to one dataset named after the audited
  folder, because exports such as Roboflow put their splits side by side.
- **Label formats** are tried in this order, and the first match labels
  the image: COCO json, Pascal VOC xml, YOLO txt, folder-per-class,
  value in the file name, unlabeled. An image with two formats is reported.
  A folder only counts as a class if it has a sibling class folder, so a
  lone date or session folder is not mistaken for a class.
- **Value labels** (`4B-4K7-T5`) and value-to-colors tables are checked with
  `ohmsight.decode`, so the audit and the decoder agree on what a valid
  code and a standard (E-series) value are.
- **Dependencies.** PyYAML (for YOLO `data.yaml` files) is in a new `data`
  dependency group for dataset scripts. `[tool.uv] default-groups` installs
  it with `dev`, so `make setup` and CI get it. Its type stubs are in `dev`,
  and mypy now checks `scripts/` too.
- The datasets now live in `Datasets/`. The pre-commit `exclude` and the
  `.editorconfig` section point there, so no hook rewrites a dataset file:
  the JSON label files have no final newline, which `end-of-file-fixer`
  would otherwise add.

## Why

- Each source uses a different layout and label format. Converting them
  without knowing what is there risks silent label errors, and the brief
  forbids changing the originals.
- The report's numbers come from the script and are saved under
  `reports/`, as the brief requires. Re-running it regenerates them.
- Reusing the decoder's rules found real label problems (see
  `reports/data_audit.md`): a lookup row that starts with black, and a value
  outside every E series.

## Alternatives rejected

- **Each top-level folder as its own source, including `train`, `valid` and
  `test`**: splits one export into three datasets and hides that the same
  photo is in more than one split.
- **The audit inside the `ohmsight` package**: would make PyYAML a runtime
  dependency of a package that never reads YAML.
- **PyYAML in `dev`**: `dev` holds the tools that check code. Dataset
  scripts (this audit, and the conversion that follows) need it to run.
- **Near-duplicate detection by perceptual hash**: photos of one resistor
  look alike by design, so it would flag whole value folders. Exact hashes
  and Roboflow's original file names already find the copies that matter.

## Consequences

- The conversion step reads `data/manifest_raw.csv`, not the folder tree.
- Problems in the report need a decision from the student before
  conversion: which labels to fix, and which images to drop or keep.
- The script decodes every pixel to catch truncated files, so a run takes
  a while on large folders.
