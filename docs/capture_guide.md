# Capture guide: the real-world test set

This guide is for taking the photos of your own resistors that make up the
final test of OhmSight. The training data comes from other people's photos.
This set checks whether OhmSight works on your desk, with your lights and
your cameras.

These photos are **only ever tested on**. They are never used to train,
tune or choose settings. Why: [decision 0011](decisions/0011-real-world-test-set.md).

The goal: **at least 100 photos of at least 20 different resistors**, under
3 lightings, with 2 cameras, on at least 3 backgrounds.

## What you need

- **At least 20 resistors, each a different value.** At least 8 should be
  4-band (usually gold, ±5%) and at least 8 should be 5-band (usually brown,
  ±1%); 10 of each is best. Choose them so that:
  - the values range from about 10 Ω to 1 MΩ;
  - colors that are easy to mix up all appear: red, orange and brown; blue,
    violet and grey; white, grey and silver; gold, yellow and orange.
- **A multimeter.**
- **Two cameras:** your phone, and the webcam you will use with the web app.
- **Three light sources:**
  - daylight from a window;
  - a warm lamp: a bulb sold as "warm white", 2700 to 3000 K;
  - a cool LED: sold as "cool white" or "daylight", 5000 to 6500 K.
- **At least three backgrounds,** for example white paper, a wooden desk and
  a cutting mat or breadboard.
- **Paper and a pen,** to write down each value before taking any photo.

## 1. Find each resistor's true value first

Do this for every resistor **before** you take its photos, and never with
the app. The labels must come from you and the multimeter. If they come from
the app, the test can only agree with the app.

1. **Read the bands yourself**, in daylight, with a printed color code
   chart. Start from the end away from the tolerance band, which usually
   sits apart with a larger gap. Write down the colors and the value. For
   example, yellow, violet, red, gold is 47 × 100 = 4.7 kΩ ±5%.
2. **Compare with the packaging.** If the resistor came in a labelled bag
   or on a labelled tape strip, check that it says the same.
3. **Measure it with the multimeter:**
   - Take the resistor out of any circuit or breadboard.
   - Set the meter to resistance (Ω): auto range, or the smallest range
     above the value you expect.
   - Touch the probes to the two leads. Do not hold both leads with your
     fingers: your body then measures with the resistor and lowers the
     reading, most of all for large values. Use clips, or press the leads
     onto the table.
   - For values below about 10 Ω, first touch the two probes together and
     subtract that reading. It is the resistance of the probe wires.
4. **Check that they agree.** The reading must lie within the tolerance of
   the value you read, plus a little for the meter (about 1% for a cheap
   meter). For 4.7 kΩ ±5%, that is 4.465 kΩ to 4.935 kΩ.
5. **If they do not agree**, read the bands again, starting from the other
   end too. If they still disagree, set that resistor aside and do not use
   it.
6. **Write down the value the bands stand for**, not the meter reading. A
   4.7 kΩ ±5% resistor that measures 4.63 kΩ is labelled 4700: that is the
   answer OhmSight should give. Keep the meter readings in your notes.

Never change a label because the app answered something else. If you think
a label is wrong, measure that resistor again. Change the label only if the
meter shows you made a mistake, and write down what you changed and why.

## 2. Set up each shot

- **One resistor per photo.** Other parts, such as a capacitor or a wire,
  may be in a few photos, but never a second resistor.
- **Lighting:** use one light source at a time.
  - `day`: daylight near a window with the lamps off. Keep direct sun off
    the resistor.
  - `warm`: only the warm lamp. Close the curtains or wait until dark, and
    switch the room light off.
  - `cool`: only the cool LED, in the same way.
- **Camera settings:** use the normal camera app with everything automatic
  (focus, exposure, white balance). Turn off the flash, filters, portrait
  mode and HDR effects. Stay at 1x zoom and move closer instead.
  - **Phone:** save photos as JPEG. On an iPhone, set Settings > Camera >
    Formats to "Most Compatible". Turn off location tags.
  - **Webcam:** use the Windows Camera app, or another app that saves the
    webcam's full resolution, at the highest resolution it offers.
- **Distance:** change it from shot to shot.
  - near: the resistor is about half as wide as the photo;
  - mid: about a quarter;
  - far: about a tenth, with the bands still visible to you.

  The webcam may not focus up close. Then go only as near as it still
  focuses.
- **Angle:** take some photos straight from above, and some tilted by up to
  about 30°.
- **Turn the resistor between shots:** horizontal, vertical or diagonal.
  Also flip it end to end, so the tolerance band is on the left in some
  photos and on the right in others.
- **Decide at once which photos to keep.** Keep a photo if you can read
  every band in it on screen; delete it right away if not. Never delete a
  photo later because the app gets it wrong: that would be choosing the
  test to suit the app.

## 3. Capture plan

Photograph **every resistor under every lighting with both cameras**: 6
photos per resistor, 120 photos for 20 resistors. Then accuracy per lighting
or per camera compares the same resistors. A difference then comes from the
light or the camera, not from which resistors happened to be photographed
in it.

It is easiest to work one lighting at a time: all the `day` photos in one
session, then `warm`, then `cool`. For the first resistor, with backgrounds
A, B and C:

| Shot | Lighting | Camera | Background | Distance | Angle |
|---|---|---|---|---|---|
| 1 | day | phone | A | near | straight |
| 2 | day | webcam | B | mid | tilted |
| 3 | warm | phone | C | far | tilted |
| 4 | warm | webcam | A | near | straight |
| 5 | cool | phone | B | mid | straight |
| 6 | cool | webcam | C | far | tilted |

For the next resistor, start the backgrounds one step later: B, C, A, B, C,
A. Then every background meets every lighting and camera. Vary distance,
angle and rotation from one resistor to the next too.

## 4. Name the files

Rename each photo right after the session:

```
rw_<value>_<tolerance>_<light>_<cam>_<nn>.jpg
```

| Part | How to write it | Examples |
|---|---|---|
| `value` | The value as an RKM code (IEC 60062): the letter takes the place of the decimal point. `R` means ohms, `K` means kΩ and `M` means MΩ, in capitals. | `4K7` = 4.7 kΩ, `47K` = 47 kΩ, `470R` = 470 Ω, `10R` = 10 Ω, `4R7` = 4.7 Ω, `0R47` = 0.47 Ω, `1M` = 1 MΩ |
| `tolerance` | The tolerance in percent, with `p` for a decimal point | `5`, `1`, `2`, `10`, `0p5`, `0p25`, `0p1` |
| `light` | `day`, `warm` or `cool` | `day` |
| `cam` | `phone` or `webcam` | `webcam` |
| `nn` | Two digits that make the name unique: `01`, then `02` for the next photo with the same value, tolerance, light and camera | `01` |

The file ends in `.jpg`, in lowercase. Examples:

- `rw_4K7_5_day_phone_01.jpg`: yellow, violet, red, gold (4.7 kΩ ±5%), in
  daylight, with the phone.
- `rw_10K_1_cool_webcam_01.jpg`: brown, black, black, red, brown (10 kΩ ±1%),
  under the cool LED, with the webcam.

Put the photos directly in `data/real_world/`, not in subfolders.

## 5. Fill in labels.csv

Copy `data/real_world/labels.csv.template` to `data/real_world/labels.csv`
and add one row per photo:

| Column | What to write | Example |
|---|---|---|
| `filename` | The photo's file name | `rw_4K7_5_day_phone_01.jpg` |
| `value_ohms` | The value the bands stand for, in ohms, as a plain number | `4700` |
| `tolerance_percent` | The tolerance in percent | `5` |
| `band_count` | The number of bands: 3, 4, 5 or 6 | `4` |
| `lighting` | `day`, `warm` or `cool` | `day` |
| `camera` | `phone` or `webcam` | `phone` |
| `background` | Lowercase words joined by `-`. Use the same words each time. | `white-paper` |

For example:

```
filename,value_ohms,tolerance_percent,band_count,lighting,camera,background
rw_4K7_5_day_phone_01.jpg,4700,5,4,day,phone,white-paper
rw_4K7_5_day_webcam_01.jpg,4700,5,4,day,webcam,wood
rw_10K_1_cool_webcam_01.jpg,10000,1,5,cool,webcam,cutting-mat
```

You can edit the file in a spreadsheet. Save it as CSV (UTF-8).

## 6. Check the set

After every session, run:

```
make validate-real-world
```

It lists errors and warnings, then counts the usable photos per lighting
and camera, background and band count, and shows which targets of this
guide are met. Targets that are not met yet are not errors, so you can run
it while you are still taking photos.

- **Errors** must be fixed. They are: a photo without a row, a row without
  a photo, a name that breaks the convention or disagrees with its row, an
  invalid value, a photo that cannot be opened, and two identical files.
- **Warnings** must be checked by eye:
  - *near duplicate*: two photos look almost the same. If they are the same
    shot, delete one.
  - *not in E24 or coarser* (or another E series): the value is unusual
    for its tolerance. Read the bands and measure again.
- **REAL-WORLD PHOTO IN TRAINING**: a train or val image is one of your
  photos. It is a copy, has a name starting with `rw_`, or looks almost the
  same. `make split` stops with the same error.
  - If it really is your photo, take that copy out of the original dataset
    folder, then run `make convert` and `make split` again.
  - If it is a different photo that only looks alike (for example, the
    same plain background), retake your photo on another background.

## Rules

- Never use these photos to train, tune or choose settings. Use them only
  for the final evaluation.
- Never copy them, or other shots from the same sessions, into the original
  dataset folder, Roboflow or `data/canonical/`.
- Do not edit, crop or filter the photos.
- The photos and `labels.csv` are not in git. **Back up
  `data/real_world/`** somewhere else.
- Labels come from your own reading and the multimeter, never from the app.
