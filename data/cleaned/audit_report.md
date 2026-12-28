# Dataset audit — body_measurements_dataset (21 people)

People: 21 (12 male, 9 female), ages 13-55, height 152-190 cm, BMI 18.6-41.2.

## Suspicious measurements (aggregates only)

10 person-field combinations flagged; 3 hard-quarantined (blanked in the clean file).
Per-person details stay in the local `outliers.csv` only (gitignored); this
report carries counts only.

| field | flagged | hard-quarantined |
|---|---|---|
| `shoulder_width_cm` | 1 | 1 |
| `hips_circumference_cm` | 3 | 1 |
| `pelvis_circumference_cm` | 4 | 1 |
| `thigh_circumference_cm` | 2 | 0 |

Reason categories (a flagged value can carry several):

- box-plot IQR outlier: 5 values
- anatomically implausible absolute value: 2 values
- value/height outside the plausible ratio range: 1 value
- pelvis vs hips-file gap far from the 9 cm median gap (23–61 cm): 3 people, 6 flagged values — one of the two source fields is wrong for those rows
- pelvis exceeds chest by >25 cm: 1 value

## `_tbr` flags in the source JSON

- `chest_circumference_cm`: 4/21 values suffixed `_tbr`
- `under_chest_circumference_cm`: 4/21 values suffixed `_tbr`
- `waist_circumference_cm`: 8/21 values suffixed `_tbr`
- `hips_circumference_cm`: 6/21 values suffixed `_tbr`
- `pelvis_circumference_cm`: 4/21 values suffixed `_tbr`
- `neck_circumference_cm`: 3/21 values suffixed `_tbr`
- `thigh_circumference_cm`: 4/21 values suffixed `_tbr`
- `arm_length_cm`: 6/21 values suffixed `_tbr`
- `leg_length_cm`: 8/21 values suffixed `_tbr`
- `neck_waist_length_front_cm`: 12/21 values suffixed `_tbr`
- `shoulder_width_cm`: 13/21 values suffixed `_tbr`
- `front_build_cm`: 13/21 values suffixed `_tbr`

3 rows are `_tbr` on >=90% of fields: they enter training with `row_weight` 0.35-0.40 instead of 1.0, not excluded.

## Definition harmonisation (applied in the clean file)

- `hip_cm` = source `pelvis_circumference_cm` (garment seat hip). Source `hips_circumference_cm` kept as `hips_file_cm` for provenance: it runs a median 9 cm smaller and matches neither the photo hip site nor the lookup table.
- `outseam_cm` = source `leg_length_cm` (~57% of height; ~21 cm longer than inseam).
- `front_build_width_cm` = source `front_build_cm`: front chest WIDTH at armpit level (see proofs/ tape photos), not a circumference.
- `sleeve_cm` = `arm_length_cm`; `torso_front_cm` = `neck_waist_length_front_cm`.

## Licence warning

`data/body_measurements_dataset/README.md` states CC BY-NC-ND 4.0 and that commercial use requires purchasing the dataset from the vendor. Training a commercial product on these 21 people without a licence is a legal risk — resolve it before production use.
Calibration constants fitted here are derived from the data (ND = no-derivatives for the dataset itself); do not redistribute the cleaned CSV commercially without checking.
