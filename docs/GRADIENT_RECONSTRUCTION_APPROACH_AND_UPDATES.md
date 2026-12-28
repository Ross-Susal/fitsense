# Gradient-guided measurement: approach and updates

This note records the chest-accuracy problem, the approach agreed for fixing it
(prompt material in `gradients_measurements/`), what was implemented, and the
measured results on the 21 tape-measured people. It supersedes section 3 of
`archive/MEASUREMENT_METHOD.md` (gradients are now used to find torso edges, not only
for the outline-quality gate). For the learned model itself see
`SENIOR_AUDIT_AND_TRAINING.md` and `data/cleaned/training_report.md`.

> Environment used for all runs below: the Miniconda env that has
> `mediapipe` + `flask` installed (in the project's conda env on this machine).

## 1. The problem

Chest (and waist/hip) widths were read from the silhouette. With the arms
hanging — or worse, a forearm bent — the silhouette at chest level is
arm + torso merged, so the "chest width" includes the arms and reads too
large. The supplied chest code (`gradients_measurements/chest_measurement.md`)
already showed the fix direction: scan the gradient/edge image for the
arm|torso boundary (the strongest vertical gradient wall near the expected
torso edge), and only then measure between the two torso walls.

## 2. Requirements agreed

1. **Use gradients where they help** — per measurement, not one method for all.
2. **Remove hands/arms only where they hurt a reading, and only after the
   shoulder is measured** (shoulder is landmark-only, never arm-removed).
3. **When an arm is removed, rebuild the torso** — no gaps: fill the covered
   side from the torso curve (and the other side's symmetry), including the
   hip curve, so waist/hip are not shrunk by a hand-on-hip covering them.
4. **Depth, in the real sense**: the side photo's front-to-back profile is the
   depth evidence (e.g. a belly protruding further forward than the chest
   shows up in the side depth curve), plus landmark `z` to tell an arm
   carried in front of the torso from the torso itself. A monocular
   "temperature/depth-colour" map was deliberately **not** used: it would
   show the clothing surface, needs a model that is not available offline,
   and cannot see the body under loose clothes anyway.
5. **Identify the outfit first** for the lower body (trousers / shorts /
   leggings / skirt-dress, fitted vs loose), then choose the method: read
   visible skin/fabric, or draw a body-shaped leg when the fabric hides it
   (straight hip→ankle "triangle" = loose). The leg template is anchored on
   whatever is actually visible.
6. **Retest on `data/body_measurements_dataset`** (21 people, tape measures)
   and retrain the learned model on the new readings.

## 3. What was implemented

All of it lives in `app/engine/reconstruct.py` (pose/outfit analysis and
curve reconstruction), `app/engine/gradients.py` (the user's Sobel/Canny
recipe and `find_gradient_wall`, i.e. their `pick_torso_wall`:
score = 0.7·|Gx| + 0.3·magnitude, +45 where a Canny edge coincides), wired
into `app/engine/measure.py`, with diagnostics flowing into the learned
model (`learned.py`, `tools/extract_features.py`, `tools/train_model.py`)
and the magenta reconstructed-torso outline drawn on the "Where it
measured" picture (`overlay.py`).

### 3.1 Pose detection first

- **Shoulder width** is read from the shoulder landmarks before anything
  else and is never affected by arm removal.
- Per arm: elbow flexion angle, wrist↔hip distance (in shoulder spans), and
  elbow-forward offset from landmark `z` (an arm carried well in front of
  the torso plane). `hand_on_hip` = flexed elbow (< 125°) with the wrist
  brought back to the hip. In the dataset only person 1 clearly poses this
  way; the detector flags her, and her chest methods become grad/filled.

### 3.2 Front torso reconstruction (chest, underbust, waist, hip)

For every row from the shoulder line to below the hips, each side picks its
edge from, in confidence order:

1. **`gap`** — background separates arm from torso: the silhouette edge is exact.
2. **`grad`** — strongest gradient wall inside the user's window (centre
   offset ≈ 0.18–0.66 × shoulder span, clamped near the shoulder→hip joint
   line and near the mirror estimate; a strong edge medial to the mirror
   estimate is a sleeve seam/fold, not the torso wall).
3. **`mirror`** — the arm's inner edge mirrored about its centre line.
4. **`filled`** — rows where a bent forearm/hand covers the edge are
   low-confidence and curve-filled from the reliable rows (median+box
   smoothing); where one side is reliable and the other occluded, the
   reliable half-width is mirrored across the torso centre line. The waist
   and hip curves therefore keep their shape even under a hand.

The side-depth reconstruction (`reconstruct_side_depth`) applies the
user's side rule on the **back edge only**: a hanging arm protruding
behind the back is trimmed at the strong inner gradient just inside the
silhouette. The front is not trimmed (a profile arm overlaps mid-depth,
so its front gradient is not the torso's front).

Depth sanity bounds added after dataset testing: torso depth is capped at
≤ 1.02 × the arm-removed width (adult chest/waist/hip depth never exceeds
its width; larger readings are the profile arm/hand extending the segment),
and thigh depth is capped to 0.7–1.25 × thigh width.

### 3.3 Lower body: outfit first, then the right method

`analyse_lower_body` builds the per-leg width profile hip→ankle and
classifies the garment from (a) a hem line (total-width drop corroborated
by a horizontal-gradient line), (b) whether the legs already separate
above the hem, (c) ankle width vs top-thigh width, (d) mid-leg width vs the
straight hip→ankle cone ("triangle index") and vs a body-shaped leg
template (knee dip, calf bulge, ankle taper):

| Garment | Method |
|---|---|
| shorts / skirt-dress | read the skin below the hem; template anchored there only above the hem |
| fitted trousers / leggings | read the fabric width (it follows the leg) |
| loose trousers (straight, reaches ankle) | body-shaped template anchored on the top-thigh width, blended 50/50 with the fabric width at the reading level |

Thigh level fix (this session): the reading row is now anatomical —
22% of hip→ankle for every outfit. Previously it was the silhouette
crotch gap + 3% of height, which for touching legs (leggings/trousers)
landed at 28–66% down the leg, near the shin.

### 3.4 Learned model

New photo features: reconstructed-vs-filled torso fractions, hand-on-hip,
loose-lower, thigh-reconstructed, leg ankle ratio — so the model can
discount a reading exactly where reconstruction was needed. Chest and
underbust now win as `full2` (front width and side depth as *separate*
features, so the ridge can down-weight a contaminated depth).

### 3.5 Website

The input form column was widened (up to 720 px, larger inputs, taller
photo boxes, stacking breakpoint 1150 px) so the page reads like a small
tablet. The result payload now also carries `analysis` (garment, loose
flag, hand-on-hip, per-site methods) and the "Where it measured" tab
explains the magenta arm-removed torso outline.

## 4. Results on the 21 tape-measured people

Raw (uncalibrated) photo ellipse readings, old silhouette method → new:

| Reading | Old MAE / bias | New MAE / bias |
|---|---|---|
| chest | 11.0 / −9.1 cm | 10.3 / −9.6 cm (front-build width alone: 8.2 → 5.4) |
| waist | 13.8 / +13.1 cm | 11.9 / +10.7 cm |
| hip | 10.5 / +9.8 cm | 8.1 / +4.0 cm |
| thigh | measurable for 8/21 people | measurable for 21/21, MAE 8.6 cm raw |

Final learned model, leave-one-person-out MAE (person never in that fold's
training) — full table in `data/cleaned/training_report.md`:

| Measurement | Before | After | Chosen model |
|---|---|---|---|
| chest | 3.43 | **2.51** | full2 (width, depth separate) |
| underbust | 4.10 | **3.83** | full2 |
| waist | 3.79 | 3.79 | prior (photo still weak: 9.44 → 7.57) |
| hip | 4.16 | **4.12** | blend2 |
| shoulder | 2.33 | 2.33 | photo (landmarks, unchanged) |
| thigh | 2.65 | 2.88 | prior (photo now exists for all: 4.69) |

Spot examples (final values, people the model trained on — smoke test only):
person 20 (long top over trousers) chest 93.4 vs tape 93; person 0
(skirt-like shorts) chest 79.4 vs tape 79; person 13 (loose cargo trousers,
`loose_lower` detected) chest 106.9 vs tape 105.

## 5. Verification

```
python tools/extract_features.py   # 21/21 people, 0 failures
python tools/train_model.py        # writes learned_model.json + training_report.md
python -m unittest tests.test_fusion tests.test_recommend tests.test_learned -v   # 28 tests OK
python run.py                      # http://127.0.0.1:5000
```

End-to-end `/api/analyze` smoke-tested on dataset front/side pairs.
Person 1's front photo is rejected by the pre-existing full-body gate
(feet cropped) — her measurement path was verified through `measure()`
directly (hand-on-hip detected, chest grad/filled).

## 6. Known limits / next steps

- n = 21, one dataset, mostly arms-down home photos; only one clear
  hand-on-hip pose. More posed examples (A-pose, hand-on-hip, baggy
  trousers) would sharpen the gradient-wall thresholds and the leg template.
- Waist from photos is still weak (arms/hands at waist level), so the
  height+weight prior rightly dominates it; fitted clothes and an A-pose
  are the real fix there.
- A long top covering waist/hip (person 20) still inflates those raw
  readings; the learned model discounts them, but a dedicated long-top
  detector above the hip would help.
- The leg template is a fixed average shape; a per-person template scaled
  from the visible calf/knee would be the next refinement.
