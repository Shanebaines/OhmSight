# 0028: The live camera takes a picture once the resistor is steadily found, and reads it like an upload

- Date: 2026-12-18
- Status: accepted

## What

Live camera mode no longer locks on the stream's vote, which was decision
0027's lock. Instead:

- **It looks with the stream.** It keeps sending small frames (640 pixels,
  JPEG 0.8, as in 0027) to `WS /api/stream`. These now only find the
  resistor and show a preview of the value.
- **It counts steady frames.** A meter counts the answers in a row whose
  resistor box overlaps the previous answer's box by an IoU of at least 0.5
  ("the same place"). An answer with no resistor sets the count back to 0.
- **At 8 in a row, it takes a picture.** The stream stops, and the page keeps
  the full-size frame that was read. It draws that frame at the camera's
  size, at most 1920 pixels on the longer side and never mirrored, and
  encodes it as a lossless PNG. A PNG over the 8 MB upload limit is made
  again at 1280 pixels. The picture goes to `POST /api/predict`, as an
  upload does.
- **It shows the result as Upload mode does.** The live mode uses the same
  components: the reading, a refused or failed request, no resistor, and an
  unreadable resistor. "Scan again" takes the place of "Choose another
  photo". A bar above offers:
  - Scan again;
  - Capture snapshot (the picture with the reading drawn on it);
  - Stop camera (the result stays on screen).

While it looks, the live preview, the overlay, the settings, the tips and the
tab rules stay as decision 0027 describes them.

## Why

- **The user asked for it.** They asked to detect the resistor, take a
  picture of it, analyse that picture and give the result. Of three
  triggers, they chose "when steadily found". The other two were "when the
  reading locks" and "only with a button".
- **The lock depended on the weakest part.** The lock waited for the band
  reading to agree 8 times in a row. Finding the resistor is steadier than
  reading its bands, so the picture is triggered by finding alone.
- **Decision 0027 gave the wrong likely cause for the live misread.** It
  suggested that 640-pixel frames give the band reader too few pixels. But
  the web samples are 640 × 480 themselves. `make encoding-check`
  (`scripts/check_encoding.py`, output in
  [reports/encoding_check.md](../../reports/encoding_check.md)) reads each
  sample in several encodings:
  - Sample `seed2029-345` flips between 5 bands (5.23 kΩ, right) and 4 bands
    (1.3 kΩ). JPEG at quality 95, 80 and 75 gives the wrong value; 90, 85
    and 70 give the right one. There is no pattern by quality.
  - Sample `seed2029-062` at JPEG quality 80, the quality the stream uses,
    is read as 910 kΩ with no unsure warning. Its original file gives an
    unsure 13 Ω.
  - A lossless PNG read the same as the original file for all three samples.

  So the picture is sent lossless. At full size, it also gives a real webcam
  more pixels than a stream frame.
- **The same input gets the same result.** Upload mode's views are already
  tested. They also show what the live preview lacks: the close-up with the
  bands, the decode steps and the runner-ups.
- **The steady rule.**
  - An IoU of 0.5 still counts a hand-held resistor that shifts a little
    from frame to frame.
  - 8 frames is the service's default `lock_after`, and about a second at
    the default rate.
  - Only the box counts, so a flickering band reading does not hold the
    picture back.
- **Stop camera keeps the result.** Reading the result does not need the
  camera. The 30-second hidden-tab rule can then release the camera without
  losing the result.

## Alternatives rejected

- **Take the picture when the reading locks.** Nothing would happen while
  the live reading flickers, which is when the picture helps most.
- **Take the picture only with a button.** The user asked for it to happen
  on its own.
- **Take several pictures and vote on their readings.** That means more
  requests and a new rule to justify. One picture comes first; a vote can
  follow if measurements show it helps.
- **Send the picture as a high-quality JPEG.** At quality 95, sample
  `seed2029-345` was misread (reports/encoding_check.md).
- **Send the picture over the stream.** The stream drops frames and has its
  own smoothing. `POST /api/predict` is the upload's path, with its limits
  and its tested views.
- **Freeze the camera view and show the result beside it.** The picture
  would appear twice. The upload layout shows it once, with the close-up.

## Consequences

- **The fake camera's picture is still misread.** Chromium's fake camera,
  playing sample `seed2029-345`, gives a picture that is read as
  1.3 kΩ ±0.5 % (docs/screenshots/live-picture.png). The fake camera turns
  the clip into camera video, so the picture is not the file's own pixels,
  and this sample's reading flips with small pixel changes. The exact cause
  was not measured.
- **Reading a real resistor this way has not been tried.** Measuring it
  needs recorded clips or photos of resistors with known values.
- **The service is unchanged.** It still computes its smoothing and lock and
  sends them; the page uses the voted value only for the preview.
  `scripts/stream_client.py` and the API are unchanged.
- **The lock's screenshot is gone.** `docs/screenshots/live-locked.png` is
  removed, and `live-picture.png` takes its place. The status of decision
  0027 says that its lock is superseded by this note.
- **Tests.**
  - `web/src/live/steady.test.ts`: the steady rule.
  - `web/src/live/picture.test.ts`: the PNG, its size and the limit.
  - `web/src/live/LiveView.test.tsx`: the picture flow, with the service
    mocked.
  - `tests/scripts/test_check_encoding.py`: the encoding check.
