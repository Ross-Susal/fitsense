# Training report — leave-one-person-out cross-validation (21 people)

Every error below is on a person the model never saw in that fold. `prior` uses height+weight+BMI+gender only (the learned replacement for the synthetic Excel table); `photo` is the raw silhouette reading calibrated; `full` adds pose features; `blend` inverse-variance blends prior+photo.

| measurement | n | prior MAE | photo MAE | full MAE | blend MAE | chosen | chosen sigma | full2 MAE |
|---|---|---|---|---|---|---|---|---|
| chest | 21 | 3.48 | 6.79 | 4.60 | 3.17 | **full2** | 3.90 | full2=2.63 |
| underbust | 21 | 4.62 | 6.56 | 3.89 | 4.35 | **full** | 4.95 | full2=4.12 |
| waist | 21 | 3.79 | 7.41 | 6.26 | 4.25 | **blend2** | 4.84 | full2=3.86 |
| hip | 20 | 4.16 | 6.58 | 5.35 | 4.31 | **prior** | 5.90 | full2=4.80 |
| shoulder_width | 20 | 3.04 | 2.33 | 3.12 | 2.52 | **photo** | 2.90 | |
| neck | 21 | 1.91 | 3.49 | 3.55 | 1.99 | **prior** | 2.23 | |
| thigh | 21 | 2.88 | 4.69 | 5.57 | 3.05 | **prior** | 3.96 | |
| sleeve_length | 21 | 2.65 | 4.08 | 4.18 | 2.87 | **prior** | 3.13 | |
| torso_front_length | 21 | 3.76 | 4.42 | 4.00 | 4.05 | **prior** | 4.77 | |
| outseam | 21 | 4.79 | 5.36 | 5.83 | 4.77 | **blend** | 5.99 | |
| front_build_width | 21 | 2.24 | 3.86 | 3.78 | 2.53 | **prior** | 2.96 | |

Inseam/outseam ratio (from synthetic table over measured outseams): 0.782 (no inseam tape labels exist in the dataset; inseam stays a derived estimate).

Caution: n=21, one source, mostly arms-down home photos, several `_tbr` rows. These LOOCV numbers are the honest expectation for similar photos, not a guarantee for studio A-pose photos (see docs/SENIOR_AUDIT_AND_TRAINING.md).
