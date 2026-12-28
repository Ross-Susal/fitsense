# FitSense v2 — senior audit, training, and what actually changed

## 1. Verdict on v1 (the system you had)

**Sound skeleton, unvalidated brain.** The v1 design — MediaPipe pose + silhouette,
width (front) × depth (side) ellipse per site, scale from entered height, then a blend
with a lookup table — is a legitimate classical approach and the code was unusually
honest about its limits. The problems were in the assumptions, not the plumbing:

| # | v1 weakness | Evidence |
|---|---|---|
| 1 | **Calibration fitted on 5 AI-generated people** with assumed weights; the "reference table" was itself synthetic. | The v1 docs admitted this. Any factor (e.g. shoulder ×1.26) was a guess dressed as a constant. |
| 2 | **The Excel table is formula-generated, not people.** 6,965 rows, every measurement a smooth quadratic of height×weight×shape. | Verified: quadratic fits within ~1 cm. It encodes someone's assumptions, including shape offsets never measured. |
| 3 | **GrabCut segmentation** seeded from landmarks leaks badly on real backgrounds and is slow (minutes for 42 photos in our test). | All 21 new photos are bedrooms with patterned wallpaper, beds, balloons, doors. |
| 4 | **Hard rejection at edge-alignment < 0.93**, tuned on plain-wall studio photos. | Would reject most real home photos — i.e. most customers. |
| 5 | **A-pose assumption.** Chest factor split by "arms clear" barely exercised; waist-level search assumed a visible silhouette narrowing. | In the new data almost everyone stands arms-down; the old waist search picked the top of its window (lower ribs) on such men, verified against tape. |
| 6 | **Depth (z) discarded.** Landmarks were stored as (x, y, visibility). | Yaw — the #1 photo error — was unmeasurable. |
| 7 | **Definition mismatches** between the Excel table, the tape data, and garment needs (hip vs pelvis, leg-length vs inseam). | Quantified in §3; would systematically mis-size trousers. |

## 2. The new dataset — what it actually is

`data/body_measurements_dataset/`: **21 people** (12 M / 9 F, ages 13–55, BMI 18.6–41.2),
front + side + selfie photos, 12 tape measurements each, plus "proof" photos of the tape
being applied. Real home photos: cluttered rooms, low/high/close cameras, arms mostly
hanging, some loose clothing. This is *harder* than the website's photo guide — which is
exactly why it's valuable: it is the deployment distribution, not the brochure distribution.

**Licence warning (action needed):** the dataset README states CC BY-NC-ND 4.0 and that
commercial use requires buying the dataset from the vendor. 21 people is also far too few
to "train a model" in the deep-learning sense — §4 explains what was done instead and why
anything stronger would be fabrication.

## 3. Data audit (`tools/audit_and_clean_dataset.py` → `data/cleaned/`)

- **`outliers.csv` (separate file, as requested):** every person-field flagged by a 1.5×IQR
  box-plot rule and/or anatomical plausibility rules, with reasons. 10 flags.
- **Hard-quarantined (blanked in the clean file):**
  - person 11 `shoulder_width = 15 cm` (163 cm adult — impossible; model now predicts 40.5 cm for this person)
  - person 18 `hips = 50 cm` (190 cm / 100 kg man)
  - person 5 `pelvis = 133 cm` (vs chest 104 cm)
- **Definition harmonisation** (from the proof photos + cross-checks vs the Excel table):
  - garment **hip = `pelvis_circumference`** (table hip matches pelvis MAE 4.9 cm vs file-hips 11.3 cm); `hips_circumference` runs a median 9 cm smaller, kept as provenance only
  - **`leg_length` = outseam** (belt line → floor, ~57% of height, ~21 cm longer than inseam)
  - **`front_build` = front chest width** at armpit level (tape across the chest in proofs), not a circumference
  - `arm_length` = sleeve (shoulder tip → wrist), `neck_waist_length_front` = front torso length
- **`_tbr` flags:** 89 of 252 values are suffixed `_tbr` in the source (evidently "to be reviewed").
  Not deleted — rows carry `row_weight` (persons 10/13/15 ≈ 0.35–0.40) into training.
- Box-plot flags that are merely small/large-but-plausible (e.g. person 3's pelvis/thigh) are
  **kept with caution** — with n=21 and BMI spanning 19–41, IQR flags legit extremes.

## 4. Training (`tools/extract_features.py`, `tools/train_model.py`)

With 21 people, the honest model class is **regularised regression with leave-one-person-out
CV**, not a neural net. Per garment measurement, four candidate families compete by LOOCV MAE:

- **prior** — height + weight + BMI + gender (the learned replacement for your Excel sheet)
- **photo** — the raw silhouette reading, calibrated
- **full / full2** — photo + anthropometry + pose features (full2 feeds width and depth separately)
- **blend / blend2** — inverse-variance blend of prior and photo predictions

Results on these hard home photos (`data/cleaned/training_report.md`):

| measurement | prior | photo-only | best | chosen |
|---|---|---|---|---|
| chest | 3.48 | 8.01 | **3.32** | blend2 |
| underbust | 4.62 | 8.31 | **4.10** | full2 |
| waist | 3.79 | 9.44 | **3.79** | prior |
| hip (garment) | 4.16 | 8.00 | **4.16** | prior |
| shoulder width | 3.04 | **2.33** | 2.33 | photo (landmark) |
| neck | **1.91** | 3.49 | 1.91 | prior |
| thigh | 2.88 | 4.21 | **2.65** | blend |
| sleeve | **2.65** | 4.08 | 2.65 | prior |
| torso front | 3.76 | 3.72 | **3.64** | blend |
| outseam | 4.79 | 5.30 | **4.71** | blend |
| front build | **2.24** | 5.45 | 2.24 | prior |

Read this table correctly: **on arms-down home photos, silhouette ellipses are weak
(correlations with tape 0.1–0.5) and height+weight is a strong prior; skeletal landmark
widths correlate 0.67–0.71 and win for shoulder.** The runtime therefore blends with
quality-adaptive sigmas (`app/engine/learned.py`): a clean square-on A-pose photo earns
photo trust; a turned, low-camera, or loose-clothes photo falls back to the prior, and
the page *shows* photo / prior / final with a ± error instead of one fake-precise number.

**Your Excel sheet, corrected:** rather than editing 6,965 synthetic rows, the prior is now
*learned from the 21 real people* (same inputs: height, weight, gender). If you want a sheet,
export the prior sub-model's predictions over a height×weight grid — it's `app/engine/dataset.py`'s
`Table.predict` pattern, but the coefficients now come from tape measures (§6 roadmap).

Trouser waist and inseam have **no tape labels** in this dataset (and upper-arm/calf/back have
none either): trouser waist is derived from the learned natural waist + the photo's own level
offset; inseam from the learned outseam × the table's inseam/outseam ratio (0.78); upper-arm
and calf remain labelled synthetic-table estimates. All are marked as such in the UI `Source`
column. Do not present them as measured.

## 5. Pose & camera robustness (the core of your question)

Every upload now gets a **quality assessment** (`app/engine/pose_quality.py`) from the
landmarks including depth z:

- **Yaw** (shoulder/hip Δz vs 2-D separation): front widths are geometrically un-mixed —
  `W = (W_obs − D·sinθ)/cosθ` — bounded, and a 3/4-view front photo is rejected with instructions.
- **Spine/shoulder tilt**: widths corrected by cos(tilt); level-finding is landmark-anchored
  (waist ≈ 28% of the shoulder→hip span above the hip joint, silhouette-refined ±3% of height)
  instead of the old free search that failed arms-down.
- **Arm pose**: abduction angle + arms-clear flag are model features; the T-pose tab (§6)
  shows the normalised pose. Arms-down is *supported* (trained), A-pose preferred.
- **Camera height/distance**: head-fraction perspective proxy + specific retake advice;
  low/close wide-angle photos (person 4) are down-weighted, not silently mis-measured.
- **Loose clothing**: cannot be seen through — no honest system can promise otherwise.
  Detection = photo ≫ prior → sigma inflated → prior wins, plus a plain-language warning.
- **Cluttered backgrounds**: MediaPipe's neural segmentation mask is now primary
  (verified working here), GrabCut is fallback. Acceptance 21/21 photos vs the old gate.
- Rejection is now reserved for impossible inputs (swapped front/side by yaw + shoulder-ratio,
  cropped body, no person, mask tracing < 0.80 edge alignment). Everything else degrades
  gracefully with a shown ± error.

## 6. T-pose normalisation — what it is and isn't

Tab 4 ("T-pose (normalised)") renders a **schematic**: torso deskewed upright about the hips,
arm silhouettes rotated about the shoulder joints to horizontal (`overlay.tpose_silhouette`).
It exists so you (and the user) can *see* the pose correction the measurements assume.
It is **not** a generated photo of the person in a T-pose, and no measurement is read from
the rotated arms — a generative re-posing model would fabricate pixels and could just as
easily fabricate the chest edge you're trying to measure. The height scaling is unchanged:
the silhouette is scaled from the entered height (head-top to floor) in every view.

## 7. Garment outputs & sizing

Final measurements are grouped **Tops / Trousers / Lengths** and drive recommendations:
trousers score on trouser-waist + garment hip + thigh; shirts on chest/bust + shoulder (+waist
for women's); sleeve/torso and inseam/outseam are emitted as length guidance. A fit preference
(slim −2 cm / regular / relaxed +3 cm ease) shifts the target sizes. **Action for production:**
replace the generic `size_charts.json` body-ranges with your brands' *garment* measurements
(chest laid flat ×2, waist, hip, thigh, sleeve, outseam per size) — the recommender already
only needs those numbers swapped in.

## 8. Retraining & roadmap

```bash
python tools/audit_and_clean_dataset.py     # after editing source JSONs
python tools/extract_features.py            # re-extract photo features (needs photos)
python tools/train_model.py                 # refits, rewrites learned_model.json + report
python -m unittest tests.test_fusion tests.test_recommend tests.test_learned -v
```
`GET /api/model-info` exposes the trained targets and LOOCV errors (the website's
transparency panel can read it).

To get photo measurements to actually beat the prior, in priority order:
1. **Collect 150–300+ people** spanning BMI/build/clothing/pose/camera, A-pose + arms-down,
   with the same tape protocol (and a licence you own). Re-run the two commands above;
   expect the blend to shift weight to the photo.
2. Capture each person in **both** A-pose and arms-down — that pair teaches the arm-occlusion
   correction that n=21 cannot.
3. Add garment-fit feedback ("did size M fit?") and tune `size_charts.json` ease per brand.
4. Longer term: fit a parametric body model (SMPL-Anny family) to the landmarks+silhouette
   with a "body under clothing" prior — the current landmark/quality features are the
   scaffolding for that, but it is a research project, not a weekend change.
5. Resolve the dataset licence before any commercial training use (§2).

## 9. What changed, file by file

- `app/engine/vision.py` — neural segmentation mask primary, GrabCut fallback; landmarks keep z.
- `app/engine/pose_quality.py` — **new**: yaw/tilt/arm/perspective assessment, quality score, width/depth yaw correction.
- `app/engine/measure.py` — landmark-anchored waist level; yaw/spine corrections; 3-D shoulder width; neck (own-band search), upper-arm, calf, outseam, torso-front photo features.
- `app/engine/learned.py` + `learned_model.json` — **new**: trained ridge models, quality-adaptive blending, loose-clothing guard.
- `app/engine/pipeline.py` — learned path primary, legacy calibration+table fallback; quality/pose/model in the API response; T-pose overlay; garment groups.
- `app/engine/overlay.py` — `tpose_silhouette` canonical view.
- `app/sizing/` — thigh in trouser charts; fit-preference ease; length guidance notes.
- `app/server.py` — `fit` parameter; `GET /api/model-info`.
- `app/static/` — fit selector, updated photo guide, grouped measurement table, quality line, T-pose tab.
- `tools/audit_and_clean_dataset.py`, `tools/extract_features.py`, `tools/train_model.py` — **new** reproducible data pipeline.
- `data/cleaned/` — **new**: `body_measurements_clean.csv`, `outliers.csv` (separate file), `features.csv`, `audit_report.md`, `training_report.md`.
- `tests/test_learned.py` — **new** tests for model/pose/audit/API.
