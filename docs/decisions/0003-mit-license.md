# 0003: License the project under MIT

- Date: 2026-12-13
- Status: accepted

## What

OhmSight's own code is released under the MIT License (`LICENSE`).

## Why

- It is short, widely understood, and lets anyone reuse the code as long as
  they keep the copyright notice.
- Chosen by the student when the repository was scaffolded.

## Alternatives rejected

- **Apache-2.0**: adds an explicit patent grant and a duty to mark changed
  files. Useful for larger projects; more than this one needs.
- **AGPL-3.0, to match Ultralytics**: would put the same strict terms on
  parts that never touch Ultralytics, such as the decoder.

## Consequences

- Ultralytics, used for the detector and band localizer, is AGPL-3.0. A
  distributed or network-served build that includes it falls under AGPL-3.0
  terms. The README states this.
- The decoder has no ML imports, so it remains usable under MIT on its own.
