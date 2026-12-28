# How the measurements are computed

> **Historical v1 notes — read with care.** The current app uses MediaPipe
> segmentation as primary (GrabCut is fallback), has no lookup table, and
> blends photo readings with a height+weight model trained on 21
> tape-measured people. For the current method and numbers see the
> README ("How it works", "Results") and
> `docs/GRADIENT_RECONSTRUCTION_APPROACH_AND_UPDATES.md`. Sections below
> describing GrabCut, the table, or calibration on 5 people are history.

## 1. Isolate the person and scale to height
The entered height is the only real-world length. MediaPipe finds 33 body landmarks; they seed a GrabCut cut-out that removes the
background. The head-top row and sole row (thin slivers ignored) give `cm_per_pixel = height / (sole - head top)` for each photo, so the
two photos need not be taken from the same distance. The page shows this step (tab 1): only you, scaled to your height, with a cm ruler.
GrabCut's random seed is fixed so the same photo always gives the same numbers.

## 2. Photo checks
Feet and head inside the photo; front and side not swapped (shoulder-width-to-height ratio); the outline follows real edges
(`edge_alignment`, a gradient test: 12/12 plain photos pass, 10 of 12 synthetic cluttered ones are refused).

## 3. Gradients: what they are used for (and not)
`gradients.py` computes Scharr gradient magnitude/direction (tab 2 shows it). They are used for the outline-quality gate and the
picture. I tested them as a way to find the chest width directly (the strongest edge near the arm/torso boundary at chest height,
like your `src3` method): it lands on the same visible boundary as the silhouette (within 0.5 cm for 5 of 6 test photos) and fails
on embroidery (kurti: 21 cm instead of 26), because **the real chest edge is hidden behind the arm and there is no edge to find**.
Widths therefore come from the silhouette.

## 4. Levels (heights on the body, fractions of the way from the shoulder line to the hip line)
chest/bust 36% (nipple line); underbust 3.5% of body height lower; natural waist = narrowest torso width between 45% and 80%; trouser
waist = a quarter of the way from the waist to the hip; hip = widest point near the hip landmark. The **armpit** (first row where both
arms separate from the torso) is drawn as a dashed line.
Your tape-measure picture puts the chest tape at the armpit level (about 9 cm above my chest level). I scanned chest levels from the
armpit down (12% ... 64%): at armpit level the width is unreliable (leave-one-person-out error 7-10 cm, worst 20-33 cm) because the
arm is attached there. A level near the middle of the torso (48-56%) looked best (error 1.9-2.5 cm) **but I rejected it**: in the
reference table chest is always about 1.2 x waist, so any mid-torso girth would "predict" chest by echoing that pattern and would fail
on a person with a belly. The chest stays at the anatomical level; the fix for the hidden edge is the A-pose.

## 5. Circumference
Width (front) and depth (side) at the same level -> ellipse perimeter (Ramanujan) x a calibrated factor per site
(`app/engine/calibration.json`: chest ~1.18/1.11, underbust 0.99, waist 0.94, hip 0.92, shoulder 1.26). Where an arm touches the torso the
torso edge is taken at the arm's inner edge; the page warns that chest/bust is then less certain. Factors are fitted on 5 people.

## 6. The other measurements
| Measurement | How | Status |
|---|---|---|
| Shoulder width | distance between the shoulder-joint landmarks x factor. Contour-based "shoulder tip" detection was tried and was worse (4.9 cm vs 2.4 cm error; one variant failed completely) | validated (5 people) |
| Back width | shoulder width x fitted ratio (not visible in the photos) | estimate |
| Inseam | crotch to floor if plausible (0.40-0.50 of height), else the table value | measured / table |
| Thigh | one leg's width x side depth just below the crotch, only if the crotch is visible | not validated |
| Sleeve length | shoulder joint > elbow > wrist (the table's sleeve is longer, probably measured from the neck) | not validated |
| Neck, upper arm, calf, torso length | **table only** | not measured |

## 7. Body shape and the table
Body shape now comes from photo measurement ratios only (`app/engine/fusion.py`);
there is no lookup table. See the README, "Measurements, body shape and sizes".

## 8. Not used
- **Neural depth estimation.** Needs PyTorch/ONNX models (PyTorch is blocked on your machine; I cannot download or test models here), and a
  depth map shows the clothing surface, not the body under it. The side photo is the depth information.
- **Weight as a volume check**: silhouette volume vs weight overshot by about 45% even on a tank top and shorts, so it cannot detect loose
  clothing. Weight is used through the table instead.
