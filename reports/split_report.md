# Split report

Made by `scripts/dedupe_and_split.py` from `data/manifest.csv` with seed 0, duplicate threshold 8 of 64 bits and 200 tries per split. The same inputs and seed give the same split. Lists: `data/splits/{train,val,test}.txt`.

## Leakage check

Run after the split, on the manifest's columns and the image hashes, independently of how the split was made. The last check compares train and val with the real-world test photos in `data/real_world/`.

| Check | Result | Detail |
|---|---|---|
| no group in two splits | passed | 376 checked, each in one split |
| no photo group in two splits | passed | 460 checked, each in one split |
| no session in two splits | passed | 1 checked, each in one split |
| no resistor value (per source) in two splits | passed | 0 checked, each in one split |
| no identical file in two splits | passed | 460 checked, each in one split |
| no near duplicate (<= 8 bits) in two splits | passed | closest pair in different splits: 10 bits apart |
| no real-world test photo in train or val | passed | 0 real-world photos checked: no train or val image is one of them, a near duplicate (<= 8 bits) or named `rw_...` |

Frozen test split: verified unchanged; `test.sha256` is `a1abf805d06ba42807d1274498e431fbb9fce0664f3bce0b3980a7b1f2dd643f`.

## Sizes

| Split | Images | Share of kept | Target | Groups |
|---|--:|--:|--:|--:|
| train | 322 | 70.0% | 70% | 238 |
| val | 69 | 15.0% | 15% | 69 |
| test | 69 | 15.0% | 15% | 69 |
| excluded (in a test group, not in the frozen test) | 0 | 0.0% | | |
| removed (duplicates) | 14 | | | |
| all images | 474 | | | |

## Balance

Counts per split. In brackets: for sources and tasks, the share of the split's images; for band colors, the share of the split's band color labels.

### Sources

| Source | train | val | test |
|---|--:|--:|--:|
| Datasets | 322 (100.0%) | 69 (100.0%) | 69 (100.0%) |

### Band colors

No band color labels yet: no image has color crops or band colors, so the split could not be balanced by color.

### Tasks

| Task | train | val | test |
|---|--:|--:|--:|
| detection | 322 (100.0%) | 69 (100.0%) | 69 (100.0%) |
| band | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| color | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| full_value | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| detection negatives | 99 (30.7%) | 23 (33.3%) | 23 (33.3%) |

## Groups

Images are one group if they share a resistor value within a source, a session within a source (a date and counter in the name, or a folder), a photo group (copies of one photo, or one value folder), or a duplicate cluster. A group is named after its value, else its session, else its photo group, and goes to one split as a whole.

| Named by | Groups | Images |
|---|--:|--:|
| value | 0 | 0 |
| session | 1 | 83 |
| photo | 375 | 377 |

Largest groups:

| Group | Images | Split |
|---|--:|---|
| `Datasets:session:LINE_ALBUM_-_240526` | 83 | train |
| `Datasets:229289_0` | 3 | train |
| `Datasets:227493_0` | 1 | test |
| `Datasets:227494_0` | 1 | train |
| `Datasets:227495_0` | 1 | train |

## Duplicates

Exact: the same sha256. Near: pHashes at most 8 of 64 bits apart. Images are visited in keep order: frozen test images first, then the most labelled objects, the most pixels, the smallest id. An image is removed if it is a duplicate of an image kept before it, so every removed image is within the threshold of the image kept in its place, and kept images are more than the threshold apart. Duplicate pairs also join their images into clusters (transitively), and a cluster is always in one group. Pairs on both sides of the threshold: `reports/dedupe_examples.png`.

| Duplicates | Images |
|---|--:|
| removed as exact duplicates | 0 |
| removed as near duplicates | 14 |
| in duplicate clusters (9 clusters) | 25 |

| Removed | Kept in its place | Kind | Bits apart | Removed photo | Kept photo |
|---|---|---|--:|---|---|
| `datasets-79de1d3002ac` | `datasets-1109267c7944` | near | 8 | `Datasets:LINE_ALBUM_-_240526_14` | `Datasets:LINE_ALBUM_-_240526_13` |
| `datasets-d97f18066bfc` | `datasets-1109267c7944` | near | 8 | `Datasets:LINE_ALBUM_-_240526_18` | `Datasets:LINE_ALBUM_-_240526_13` |
| `datasets-1ff771d40956` | `datasets-14366e25de8e` | near | 8 | `Datasets:LINE_ALBUM_-_240526_6` | `Datasets:LINE_ALBUM_-_240526_19` |
| `datasets-3a009af20877` | `datasets-14366e25de8e` | near | 8 | `Datasets:LINE_ALBUM_-_240526_5` | `Datasets:LINE_ALBUM_-_240526_19` |
| `datasets-c0633b798272` | `datasets-26f7fd722bdc` | near | 8 | `Datasets:229305_0` | `Datasets:229301_0` |
| `datasets-d8cb532ac629` | `datasets-26f7fd722bdc` | near | 8 | `Datasets:229302_0` | `Datasets:229301_0` |
| `datasets-8265d6d1ed7c` | `datasets-3da3dfaa076a` | near | 8 | `Datasets:LINE_ALBUM_-_240526_24` | `Datasets:LINE_ALBUM_-_240526_23` |
| `datasets-70fa7ab1f058` | `datasets-4267e5fe0c45` | near | 8 | `Datasets:229293_0` | `Datasets:229298_0` |
| `datasets-8fc3f894829b` | `datasets-69c20f38e51b` | near | 6 | `Datasets:227513_0` | `Datasets:227512_0` |
| `datasets-a6b487d4f99a` | `datasets-7b7ecd31bf0e` | near | 2 | `Datasets:265010` | `Datasets:265009` |
| `datasets-e19bd5fd5d79` | `datasets-8bf8e94be9ae` | near | 6 | `Datasets:229277_0` | `Datasets:229282_0` |
| `datasets-d7443b5f1a27` | `datasets-a9f1c5e701dc` | near | 4 | `Datasets:229300_0` | `Datasets:229303_0` |
| `datasets-da0ac2872fc6` | `datasets-a9f1c5e701dc` | near | 8 | `Datasets:229290_0` | `Datasets:229303_0` |
| `datasets-c886bf8c6d99` | `datasets-c34d3d945de0` | near | 6 | `Datasets:229285_0` | `Datasets:229284_0` |
