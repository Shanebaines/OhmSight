# 0027: The live camera sends only the newest frame and locks on the service's vote

- Date: 2026-12-18
- Status: accepted; its lock is superseded by [0028](0028-live-picture.md)

## What

The Scan page's Live camera mode reads a resistor from a webcam through
`WS /api/stream` (decision 0024). The code is in `web/src/live/`.

- **Camera.** A `useCamera` hook asks for the camera at an ideal 1280 × 720,
  preferring a back camera on phones.
  - It lists the cameras; the page shows a picker when there is more than one.
  - It starts and stops the camera and keeps a mirror setting. Mirroring is
    on by default, except for a camera that reports it faces away from the
    user.
  - Failures map to their own help cards: blocked, no camera, in use, not a
    secure page, a browser without camera support, a camera that stopped, and
    a fallback that shows the browser's own message. Each card lists steps
    and offers "Try again" (when that can help) and "Use Upload instead".
- **Frames.** A frame is drawn from the video onto a canvas. It is never
  mirrored, it is shrunk so its longer side is at most 640 pixels, and it is
  encoded as JPEG at quality 0.8.
  - The rate is 8 frames a second by default. The choices are 4, 8, 12 and 15
    (the service's limit).
- **The newest frame wins in the browser too.**
  - A frame waits in one slot, and a newer frame replaces it.
  - It is sent only when the socket's send buffer is empty and fewer than two
    frames are waiting for an answer.
  - An answer for frame k settles every frame up to k. A frame with no answer
    after 4 seconds counts as lost, so a lost answer cannot stop the stream.
- **Reconnecting.**
  - After a dropped connection the page waits 0.5 s, then doubles the wait up
    to 10 s, with ±20 % jitter. After "busy" (close code 1013) it waits at
    least 4 s.
  - A badge shows the state in words with an icon: connecting, connected,
    retrying (with the reason, the wait and the try number), offline or
    paused.
- **Overlay.** A canvas over the video draws:
  - copper corners around the resistor box, smoothed;
  - a chip for each band with a leader line;
  - the value in a corner.
- **Lock.** When the service's smoothing reports `locked`, the page:
  - freezes on the exact frame that was read;
  - shows a "Locked" badge (a padlock and the word);
  - closes the stream;
  - offers Copy value, Capture snapshot and Scan again.

  A meter, "N of 8 readings in a row agree", shows progress toward the lock.
- **Performance panel.** This is off by default; a checkbox shows it. It
  gives:
  - the round trip (the median of the last 10 answers);
  - the service's frames a second, from its `frames.read` count over the last
    3 seconds;
  - the sending limit.
- **Leaving.** Leaving the page (unmount or `pagehide`) stops the stream and
  releases the camera. A hidden tab pauses the stream at once and releases
  the camera after 30 seconds.
- **Tips.** Two tips appear as toasts:
  - "More light" when the median brightness of the last 16 frames is below
    60 of 255;
  - "Hold steady" when the value changed at least 4 times in the last 10
    answers, and most of those answers read a value.

  Two tips are at least 8 s apart, and the same tip waits 30 s before it can
  come again.
- **Privacy.** A line under the camera says that frames are processed in
  memory and are not saved. It also says that a picture is saved only when the
  user presses Capture snapshot, and only to their own downloads.

## Why

- **A queue in the browser would undo the service's frame dropping.** The
  service already reads only the newest frame (decision 0024). Frames queued
  in the page or in the socket's send buffer would still wait their turn and
  arrive old. Two in flight keeps the service busy: one frame is being read
  and the next is already on its way. No frame waits behind older ones.
- **Frames are sent as the camera sees them.** A mirrored frame reverses the
  band order and is not what the detector was trained on. The mirror is only
  a CSS flip of the video, plus the same flip of the overlay's x positions.
- **640 pixels, JPEG 0.8.** The detector reads 640 pixels anyway (see
  `MAX_SIDE` in `ohmsight/pipeline.py`). Shrinking in the browser keeps each
  message small, so 8 to 15 a second do not crowd the connection.
- **The lock comes from the service.** The service already votes over 12
  frames and locks after 8 in a row (`ohmsight/smoothing.py`). With one rule
  in one place, the page and the API cannot disagree about when a reading is
  stable.
- **Lock closes the stream; Scan again opens a new one.** A new connection
  starts with empty smoothing, so Scan again cannot carry the old vote. While
  locked, nothing is sent, which saves the service's work and the laptop's
  battery.
- **The frozen picture is the frame that was read.** The page keeps a
  full-size copy (an `ImageBitmap`) of each frame waiting for an answer (at
  most two) and of the last frame answered, and closes the others. When the
  locking answer arrives, that frame's copy is the one kept. The frozen view and the snapshot then
  match the reading, rather than a later frame in which the hand had moved.
- **The snapshot is the only way a frame leaves memory, and only on
  request.** It is drawn full size and unmirrored, with the overlay, and
  saved as a PNG through the browser's download. This follows the brief's
  rule that frames are not stored unless the user opts in.
- **Box smoothing.**
  - Each new box moves halfway toward the new detection.
  - When the new box overlaps the old one by less than 0.3 IoU, the page
    jumps straight to it, because it is a different resistor or a big move,
    and blending would draw a box over nothing.
  - The box hides after 2 missed frames, so a single miss does not make it
    blink.
  - The band chips move by the same offset as the box.
- **The overlay is a canvas.** The snapshot must contain the overlay, and a
  canvas can draw the same picture onto the saved frame. Its colors are read
  from `tokens.css` with the resolver the contrast tests use, so the overlay
  follows the theme.
- **Each camera failure needs a different fix.**
  - Blocked: allow the camera in the address bar.
  - None found: plug one in.
  - In use: close the other app.
  - Not a secure page: browsers allow cameras only on `https` or
    `localhost`, so the card points to <http://localhost:5173>.

  One generic message would leave the user guessing.
- **The hidden-tab rule.** Reading frames nobody watches wastes the service's
  work, so the stream pauses at once. A short switch to another tab should
  not turn the camera off, so the camera stays on for 30 seconds, as the
  step asked.
- **Close code 1006 is ambiguous.** When the service refuses a page's origin,
  it closes before the handshake ends, and the browser reports 1006, as it
  does for a service that is down. The badge therefore says "not answering
  (is make serve running?)". `OHMSIGHT_API_CORS_ORIGINS` is the other cause
  to check.
- **`vite preview` is now an allowed origin by default.** The screenshots are
  taken from the built app on port 4173, and the service refused that origin.
  `http://localhost:4173` and `http://127.0.0.1:4173` joined the default
  origins.
- **The screenshots use Chromium's fake camera.** It plays a sample render,
  so no one's face or room ends up in the repository. A sample render also
  has a known true value.

## Alternatives rejected

- **Send at a fixed rate whatever the answers.** Frames would pile up in the
  socket buffer whenever the service is slower than the camera.
- **Keep the stream open on lock and send `reset` on Scan again.** Frames
  would keep flowing while nothing changes on screen.
- **Mirror the frames sent.** Band order would be reversed and the frames
  would not match a camera's view.
- **A second vote in the browser.** Two rules could disagree, and the page
  would lock on something the service never confirmed.
- **The service draws the overlay or sends crops back.** Answers would
  carry images, and the overlay would lag a round trip behind the video.
- **`ViewfinderCorners` (DOM) for the moving box.** The component is used for
  the stage's frame. The moving box must also be drawn into the snapshot, so
  the overlay is on the canvas.
- **Video over WebRTC or MediaRecorder.** The service reads still frames.
  A video stream would need a decoder in the service for no gain in reading.
- **Release the camera as soon as the tab is hidden.** Every tab switch would
  restart the camera, and a browser that does not remember the permission
  would ask for it again.

## Consequences

- **The live path can read worse than an upload of the same picture.**
  - Sample `seed2029-345` (true value 5.23 kΩ) is read correctly as an
    upload.
  - Played through the fake camera, it is read with 4 of its 5 bands and
    locks on 1.3 kΩ ±0.5 %, as `docs/screenshots/live-locked.png` shows.
  - The live frame is 640 pixels and encoded again, so the band reader gets
    fewer pixels of the resistor than from the full photo. That is a likely
    cause, but it was not measured.
  - Measuring the live path needs recorded clips of resistors with known
    values; none exist yet.
- **Decision 0026 expected the live mode to reuse the result view.** The live
  mode reuses `Readout`, `CopyButton`, `ViewfinderCorners` and the format
  helpers. It does not reuse the level close-up or the decode steps: the band
  chips are drawn on the video instead, and the steps belong to a single read.
- **`npm run screenshots` takes the live pictures with a fake camera.** It
  needs `make serve` running. It holds the stream's answers at 6 of 8 for the
  "reading" picture, then lets the lock through.
- **Only Chromium browsers were tried** (Microsoft Edge, with a fake camera
  and with a real webcam). Firefox and Safari have not been tried.
- **A real resistor has not been read live.** The real webcam streamed to
  the service with nothing held up. Holding a resistor up to it is still to
  be tried.
