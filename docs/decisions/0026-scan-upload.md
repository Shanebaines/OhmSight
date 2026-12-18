# 0026: The Scan page reads an uploaded photo and explains the reading

- Date: 2026-12-17
- Status: accepted

## What

The Scan page (`/`) reads one photo of a resistor through `POST /api/predict`
and shows the result. Live camera is a disabled choice marked "coming next".

- **Input.** Drag and drop, a file picker, paste from the clipboard and three
  built-in samples.
  - Before sending, the browser checks the type (JPEG, PNG or WebP) and the
    size (8 MB). These limits match the service's defaults.
  - A refused file gets a sentence that says why and what to do instead.
- **Result.** It shows:
  - the photo with copper corners on the detected box;
  - a level close-up with a leader line from each band to its color chip;
  - the decode steps and the equation line;
  - the readout with tolerance and confidence;
  - the runner-up values;
  - how the resistor lies.
- **States.** Each state has its own text and icon:
  - empty;
  - loading (a skeleton);
  - no resistor found;
  - found but unreadable;
  - unsure (the service's `low_confidence`, shown as a best guess);
  - refused by the service;
  - service not answering;
  - offline.
- **Samples.** Three synthetic renders from `ohmsight.synth` (seed 2029,
  drawn backgrounds only), made by `scripts/make_web_samples.py`.
  - They were picked so that the current models give one outcome each: read
    correctly, unsure, and no resistor found.
- **Tests.** The Vitest tests mock the API with answers recorded from the
  real service for those samples, in `web/src/scan/fixtures/`.

## Why

- **Samples need a clear source.** The fixtures under `tests/fixtures/` show
  no resistor to the current detector, which was trained on real photos only.
  The dataset photos cannot go in the app either:
  - the 4-band and 5-band sets have an unknown license;
  - the Roboflow set's author is still unknown.

  Renders from the project's own generator carry no third-party content, and
  each comes with its true value, so a visitor can check the answer.
  - Most renders are not detected, so the three are picked, not typical. The
    README says so.
  - Renders with photo backgrounds are left out, because those backgrounds
    are Roboflow images.
- **The close-up is drawn in the browser.** The answer already has the box,
  the rotation and each band's four corners. A canvas turns the photo by the
  rotation (plus a half turn when the reading is reversed) and crops it to the
  bands. The bands then read left to right, which is reading order, so the
  leader lines never cross. The photo is already in memory, so the service
  sends no image back and its answer stays small.
- **Accessibility.**
  - Focus moves to the heading of each new state, so a screen-reader user
    hears the result or the problem without searching for it. After a cancel,
    focus returns to "Choose a photo".
  - The readout is `aria-live="polite"`, so it is announced without
    interrupting.
  - Each state has an icon and a title in words, never color alone.
  - Under reduced motion, the progress bar stands still at full width.
- **Offline is not the same as unreachable.** When the browser reports no
  network, the page says so and sends nothing; the fix is to reconnect. When
  the request fails while online, the service is down, and the page names
  `make serve`. The two need different actions, so they get different text.
- **Recorded answers keep the tests honest.** The mocks are real answers from
  the service, so the tests break if the page and the API's shape drift
  apart. `web/src/scan/fixtures/README.md` says how to record them again.

## Alternatives rejected

- **The service returns the cropped, turned image.** It would make every
  answer larger and add an endpoint to keep in step. The browser already has
  everything it needs to draw the crop.
- **Samples from the training datasets.** Their licenses and authors are not
  settled, and test-split photos must not be shown off as examples.
- **Samples picked at random.** Most renders give "no resistor found" with
  the current detector, so the samples would not show a reading.
- **Only server-side checks.** A 40 MB upload or a PDF would travel to the
  service only to be refused. Checking first gives a faster, friendlier
  message. The service still checks too.
- **Live camera hidden until it exists.** Showing it disabled tells the user
  it is planned. It keeps its place in the control, so the layout does not
  change in the next step.

## Consequences

- When the detector is trained on renders, or on more photos, the samples'
  outcomes can change. Run `scripts/make_web_samples.py`, record the answers
  again, and pick other render indexes if a sample no longer shows its
  intended outcome.
- `npm run screenshots` now needs the service running for the Scan pictures
  in `docs/screenshots/`.
- The live camera mode (next step) will reuse the result view and the state
  views; only the input changes.
