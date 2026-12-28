# FitSense – Intelligent Body Measurement System

[![Tests](https://github.com/Ross-Susal/fitsense/actions/workflows/tests.yml/badge.svg)](https://github.com/Ross-Susal/fitsense/actions/workflows/tests.yml)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue)](https://www.python.org/)
[![MediaPipe 0.10.21](https://img.shields.io/badge/MediaPipe-0.10.21-orange)](https://github.com/google/mediapipe/releases/tag/v0.10.21)

FitSense estimates body measurements, body shape and clothing sizes from a **front photo**, a **side photo**, and basic details (**height, weight, gender, fit preference**). MediaPipe pose landmarks and a body silhouette are measured against your entered height, checked for photo quality, and blended with a height+weight model trained on tape-measured people; every result is shown with its photo value, its height+weight value and an error bar, and can be corrected by hand. It is a **prototype**: values are estimates, not tape-measure replacements (see Limitations).

## How it works

```
front photo ──┐
              ├─> MediaPipe pose landmarks + silhouette/segmentation mask
side photo ───┘            │
height, weight, gender,    v
fit preference ────> photo-quality checks (pose, camera, crop, swapped views)
                             │
                             v
              photo measurements  +  height+weight learned prior
                             │            (inverse-variance / per-target chosen model)
                             v
              final measurements (± error, editable) + body-shape probabilities
                             │
                             v
              size recommendations from the products/ warehouse ──> results page
```

## Quick start

```bash
# Option A: conda
conda env create -f environment.yml
conda activate fitsense

# Option B: pip in a virtualenv
pip install -r requirements.txt

python run.py            # opens http://127.0.0.1:5000
```

The MediaPipe model (`models/pose_landmarker_heavy.task`) is included, so no download is needed just to run the app. `Ctrl+C` stops the server (`NO_BROWSER=1` suppresses auto-opening the browser).

Tested with: Python 3.11, mediapipe 0.10.21, Windows.

## Results

Leave-one-person-out cross-validation (LOOCV) mean absolute error, in cm. **Prior** = height+weight(+BMI, gender) only; **photo** = raw silhouette reading; **chosen** = the per-measurement model the app deploys. Source: `data/cleaned/training_report.md` and `app/engine/learned_model.json` (aggregate numbers only).

| Measurement | n | Prior MAE | Photo MAE | Chosen model | Chosen MAE |
|---|---|---|---|---|---|
| Chest | 21 | 3.48 | 6.79 | full2 | 2.63 |
| Underbust | 21 | 4.62 | 6.56 | full | 3.89 |
| Waist | 21 | 3.79 | 7.41 | blend2 | 3.71 |
| Hip | 20 | 4.16 | 6.58 | prior | 4.16 |
| Shoulder width | 20 | 3.04 | 2.33 | photo | 2.33 |
| Neck | 21 | 1.91 | 3.49 | prior | 1.91 |
| Thigh | 21 | 2.88 | 4.69 | prior | 2.88 |
| Sleeve length | 21 | 2.65 | 4.08 | prior | 2.65 |
| Torso front length | 21 | 3.76 | 4.42 | prior | 3.76 |
| Outseam | 21 | 4.79 | 5.36 | blend | 4.77 |
| Front build width | 21 | 2.24 | 3.86 | prior | 2.24 |

Plainly: **for most measurements the height+weight prior beats the photo alone, and only shoulder width benefits from the photo** (photo 2.33 cm vs prior 3.04 cm). The deployed model mostly falls back to the prior; it uses photo/full features only where LOOCV picked them (chest, underbust, waist, outseam-blend).

Caveats: **n = 21, one data source, leave-one-person-out** — every number above is on a person the fit never saw in that fold. The model variant was also selected on those same folds, so the chosen-model numbers are **slightly optimistic**; nested cross-validation is future work. These are honest expectations for similar home photos, not proof for every person, body type, age or camera. The app shows 16 measurements in total; the 11 above are the tape-labelled targets (inseam and trouser waist are derived, upper arm and calf are unvalidated photo estimates).

## Screenshots

**Input page — your details and front/side photo upload, with the built-in photo guide:**

![FitSense input page: about-you details, front and side photo upload, and the photo guide](Website_images/Screenshot%202026-12-28%20170701.png)

**Results page — photo-quality notes and measurement tiles (Tops, Trousers):**

![FitSense results page: photo-quality notes and measurement tiles for tops and trousers](Website_images/Screenshot%202026-12-28%20171011.png)

**Length measurements, body-shape probabilities, and “you, scaled to your height”:**

![Length measurement tiles, body-shape probabilities, and the scaled-to-height transparency view](Website_images/Screenshot%202026-12-28%20171029.png)

**“What the system saw” — Gradient edges:**

![Gradient-edges transparency view showing the traced silhouette outline](Website_images/Screenshot%202026-12-28%20171043.png)

**“What the system saw” — Where it measured:**

![Measurement lines drawn on the front and side photos](Website_images/Screenshot%202026-12-28%20171100.png)

**“What the system saw” — Frontalised (angle-corrected):**

![Frontalised front view, straightened square-on](Website_images/Screenshot%202026-12-28%20171110.png)

**Size suggestion cards — shirts and T-shirts (recommended, one down, one up):**

![Size cards for shirts and T-shirts with recommended size and alternatives](Website_images/Screenshot%202026-12-28%20171125.png)

**Size suggestion cards — T-shirts and trousers:**

![Size cards for T-shirts and trousers with stock status and length guides](Website_images/Screenshot%202026-12-28%20171144.png)

## Taking the photos

This decides how accurate your sizes are.

- **Full body, head to feet**, standing straight, feet slightly apart.
- Plain, uncluttered wall and good light. Camera at **chest height**, about **3 m** away.
- **Front photo:** square-on in an **A-pose** — arms slightly away from your sides, about 30–45°. Arms hanging straight down also works, but don't press them tight to your body, cross them, or put hands on hips.
- **Side photo:** fully sideways, arms hanging naturally. Take both photos from the same distance.
- Wear **close-fitting clothes**. Loose clothes read bigger than your body.

## What the website shows

**Input page.** Choose Men's/Women's and fit preference (Slim / Regular / Relaxed), enter height and weight (cm ↔ inches and kg ↔ lb / ft-in toggles included), then upload the front (A-pose) and side photos by click or drag-and-drop — previews are shown, click again to change. “Blend with the height+weight model” is ticked by default; untick it to see photo-only results. A built-in photo guide sits beside the upload boxes. **Measure me & suggest sizes** opens the results page.

**Results page.** A summary line (height, weight, BMI, body shape, fit) with Back / Print-save buttons; **photo-quality notes** first, in plain language (turned body, low camera, arms hiding the chest edge, …) so you know whether to retake. **Your measurements** are tiles grouped into Tops, Trousers and Lengths — each shows the final editable value, the photo value, the height+weight value, a ± error and a source label; correct any value and press *Update sizes with my corrections* (cm/inches toggle included). **Body shape** is shown as a probability per shape (Rectangle, Trapezoid, Inverted Triangle, Apple/Oval, Triangle/Pear, Hourglass) with a short explanation. **What the system saw** shows transparency views: you isolated and scaled to your entered height with a cm ruler, gradient edges, measurement lines on both photos, and a frontalised (angle-corrected) front view. **Size cards** for shirts, T-shirts and trousers give the recommended size plus one down / one up, each with confidence, stock status, product photos and length guides; sizes with empty/missing product folders show as out of stock.

## Challenges and how they were addressed

- **Calibration fitted on synthetic people** — **Mitigated.** Early correction factors were fitted on generated people with assumed weights. Replaced by a learned height+weight prior trained on 21 real tape-measured people with leave-one-person-out evaluation.
- **Old Excel lookup was formula-generated, not people** — **Mitigated.** The spreadsheet was a smooth formula of height × weight × shape covering a narrow BMI range. Removed entirely; the learned prior replaces it.
- **Background removal leaked on real rooms and was inconsistent** — **Mitigated.** The neural segmentation mask is now primary on tested MediaPipe versions (`TESTED_VERSIONS` guard in `app/engine/vision.py`, since newer builds can crash reading the mask), with a deterministic GrabCut fallback; edge-alignment checks refuse untraceable outlines.
- **Arms-down photos hide the body (chest edge hidden by arms)** — **Open.** Photo-quality notes flag it and the blend leans on the height+weight prior, but the photo reading itself remains weak there — chest is the weakest measurement (photo MAE 6.79 cm).
- **Turned, tilted and low/close cameras** — **Mitigated.** Pose-quality checks estimate facing angle/camera problems, widths are yaw-corrected, a frontalised view is shown for checking, and retake advice is given in plain language. Accuracy still degrades; the checks advise, they do not fix a bad photo.
- **Loose clothes, long tops, hands on hips** — **Open.** Parts of this are detected and the system leans on the height+weight prior, but a camera cannot see through loose clothing — fitted clothing is still required for photo measurements to be trusted.
- **Only 21 real training people** — **Open.** The tape-measured dataset is very small, so a deep-learning approach could not be trained responsibly. Results above are indicative, not proof (single source; see Results caveats).
- **Dirty tape data** — **Mitigated.** Audit flags implausible values, hard-quarantines the worst, down-weights “to be reviewed” rows, and keeps per-person tables local-only (not published). The underlying n stays small.
- **Phone-photo realities (EXIF rotation, swapped front/side, cropped body)** — **Mitigated.** EXIF rotation is honoured, swapped views are detected, and cropped photos are refused with an explanation instead of silently returning wrong numbers.
- **Cluttered results page** — **Mitigated.** Two-page flow (input → results), measurements grouped into tiles with photo/prior/error/source side by side, and quality notes summarised in plain language up front.

## Limitations

- **Results are estimates** and will differ from tape measurements — typically a few centimetres per measurement (see Results), weakest at the chest.
- **Loose or baggy clothing cannot be seen through a camera.** FitSense detects some of this and leans on height+weight, but fitted clothing remains the real fix.
- **Accuracy depends on your photos:** pose, camera height/distance/angle, cropping, cluttered backgrounds and poor light all reduce it.
- **The model was trained and evaluated on only 21 people** from a single dataset, mostly arms-down home photos.
- **Some values are not tape-validated:** upper arm and calf are labelled unvalidated in the app; trouser waist and inseam are derived.
- **Size charts and product images are placeholders** (`app/sizing/size_charts.json`, `products/`). Real recommendations for a real store need that store's own garment charts and warehouse.
- **A prototype, not a measuring service.** Correct any value with a tape measure before relying on it for an exact fit; the website lets you edit every value.

## Project structure

```
app/
  server.py            Flask backend (/api/analyze, /api/recommend, ...)
  engine/              vision, measure, gradients, reconstruct, pose_quality,
                       learned model runtime, calibration, overlays, pipeline
  sizing/              size charts, recommendation logic, warehouse reader
  static/              input + results pages (plain HTML/CSS/JS, no build step)
models/                MediaPipe pose_landmarker_heavy.task
products/              sample warehouse: products/<male|female>/<category>/<size>/…
                       (regenerable with tools/make_sample_products.py)
data/
  cleaned/             audited training reports (in git: audit + training reports,
                       aggregates only); per-person CSV tables are local-only
                       and gitignored
  body_measurements_dataset/   raw dataset — NOT in git (see Licence below)
tools/                 download_body_images.py, audit_and_clean_dataset.py,
                       extract_features.py, train_model.py,
                       calibrate_from_csv.py, make_sample_products.py,
                       prepush_check.sh
tests/                 unittest suites (fusion, learned, recommend, api, vision guard)
docs/                  project notes (see Documentation)
run.py                 entry point:  python run.py
Website_images/        website screenshots embedded in the Screenshots section above
```

**Stack:** Python 3.10–3.12, Flask, MediaPipe, OpenCV, NumPy, Pillow — plain HTML/CSS/JS frontend, no build step.

## Training / retraining the model

The runtime model (`app/engine/learned_model.json`) is **already trained and included** — none of this is needed just to run the app. To retrain after collecting more people:

```bash
python tools/download_body_images.py        # raw dataset -> data/body_measurements_dataset/ (gitignored)
python tools/audit_and_clean_dataset.py     # -> data/cleaned/{body_measurements_clean,outliers}.csv (local-only) + audit_report.md
python tools/extract_features.py            # vision/measure over every photo -> data/cleaned/features.csv (local-only)
python tools/train_model.py                 # -> app/engine/learned_model.json + training_report.md
```

`tools/calibrate_from_csv.py` refits the legacy photo-only calibration factors; `tools/make_sample_products.py` regenerates the sample warehouse in `products/`.

## API

| endpoint | description |
|---|---|
| `GET /` | input page |
| `GET /results` | results page (loads the last analysis) |
| `POST /api/analyze` | multipart photos + height/weight/gender/fit → measurements, body shape, quality, overlays, recommendations |
| `POST /api/recommend` | JSON measurements → refreshed size recommendations |
| `GET /api/last-result` | most recent analysis (for the results page) |
| `GET /api/model-info` | trained targets, chosen model kinds and LOOCV sigmas |
| `GET /api/health` | `status`, products folder, outputs folder |
| `GET /products/<path>` | product images from the warehouse |

## Tests

```bash
python -W ignore -m unittest tests.test_fusion tests.test_recommend tests.test_learned tests.test_vision_guard -v
python -m unittest tests.test_api -v
# test_api needs sample photos: put Man1f.png/Man1s.png/Women2f.png/Women2s.png in tests/photos/
# (or set FITSENSE_TEST_PHOTOS to a folder containing them); it skips cleanly without them
```

The first command is the photo-free suite run by CI (`.github/workflows/tests.yml`).

## Configuration

Environment variables (all optional):

| variable | default | meaning |
|---|---|---|
| `PORT` | `5000` | server port |
| `NO_BROWSER` | unset | `1` = don't auto-open the browser |
| `FITSENSE_PRODUCTS` | `./products` | warehouse folder |
| `FITSENSE_MEASUREMENT_OUTPUTS` | `./measurement_outputs` | where per-analysis overlay JPGs are saved (created automatically; gitignored) |
| `FITSENSE_MODEL` | `models/pose_landmarker_heavy.task` | MediaPipe model file |
| `FITSENSE_FORCE_NEURAL_MASK` | unset | `1` = use the neural segmentation mask even on untested MediaPipe versions (see `TESTED_VERSIONS` guard in `app/engine/vision.py`) |

## Documentation

Long-form notes live in `docs/` (read this README as the current source of truth where they differ):

- `docs/SENIOR_AUDIT_AND_TRAINING.md` — the v1 audit, dataset audit, training and honest errors (start here)
- `docs/GRADIENT_RECONSTRUCTION_APPROACH_AND_UPDATES.md` — gradient arm-removal, torso rebuild, outfit handling
- `docs/archive/MEASUREMENT_METHOD.md` — measurement levels and ellipse method (**historical v1 notes**; see banner in that file)
- `docs/SIZE_CHARTS_AND_WAREHOUSE.md` — how sizes are chosen and how the product warehouse works
- `docs/GITHUB_PREP_LOG.md` — public-repo preparation log (privacy/licence checks, changes made)

## Licence, copyright and data notes

**Copyright © 2026 SUSAL RAHUL ROSS. All rights reserved.** See the [LICENSE](LICENSE) file: viewing, cloning and running locally for non-commercial evaluation is permitted; other reuse needs prior written permission. Attribution for third-party material is in [NOTICE](NOTICE).

- **Raw training dataset:** the `UniqueData/body-measurements-dataset` on Hugging Face, **CC BY-NC-ND 4.0** (commercial use requires a licence from the vendor). It is gitignored and **must not be published**; the per-person cleaned tables derived from it are likewise local-only and gitignored.
- **Trained model:** `app/engine/learned_model.json` was trained on features derived from that dataset, so it is included for portfolio / non-commercial evaluation use only.
- **MediaPipe** (`models/pose_landmarker_heavy.task`) and the Python libraries (Flask, OpenCV, NumPy, Pillow) remain under their own licences — see `NOTICE`.
- People's photos in `measurement_outputs/` are runtime artefacts — gitignored, never commit them. Handle uploads as biometric-adjacent personal data in any real deployment (consent, retention, deletion).
- The screenshots in `Website_images/` are part of this project and covered by the copyright above; please take permission before reusing them.

## Roadmap

1. **Collect 150–300+ people** (all builds, ages, clothing, cameras), each in **both A-pose and arms-down** with the same tape protocol — the single biggest accuracy lever. Re-run the training commands above.
2. Replace the n=21 prior with a licence-clean source (first-party data or ANSUR II); keep this dataset for validation if its licence requires.
3. Add nested cross-validation so model selection is evaluated honestly (current chosen-model numbers are slightly optimistic).
4. Evaluate a body-model fit (e.g. Anny, Apache-2.0) for loose-clothing handling.
5. Ship real garment size charts per brand instead of the generic placeholders.

## Author

- GitHub: [@Ross-Susal](https://github.com/Ross-Susal)
- LinkedIn: <YOUR LINKEDIN URL>
- Portfolio: <YOUR PORTFOLIO URL>
- Email: <YOUR EMAIL>
