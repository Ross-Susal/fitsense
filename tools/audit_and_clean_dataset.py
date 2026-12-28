"""Audit the supplied body-measurements dataset and write a cleaned, garment-oriented version.

    python tools/audit_and_clean_dataset.py

Inputs : data/body_measurements_dataset/files/<id>/measurements.json (+ front/side photos)
Outputs:
  data/cleaned/body_measurements_clean.csv   one row per person, harmonised garment columns,
                                              quarantined fields blanked, sample weight per row
  data/cleaned/outliers.csv                  SEPARATE file: one row per suspicious measurement
                                              (box-plot IQR outliers and anatomical impossibilities),
                                              so you can diff them at a glance
  data/cleaned/audit_report.md               human-readable findings

Definitions discovered from the dataset's own "proofs" photos + cross-checks against the
synthetic lookup table (app/data/anthropometric_lookup.csv):
  * pelvis_circumference  == the garment "hip" (widest seat). The table's Hips_cm matches
    pelvis (MAE ~4.9 cm) far better than the file's hips_circumference (MAE ~11.3 cm).
  * hips_circumference    == a smaller hip-bone level (~9 cm less than pelvis). Kept for
    provenance as hips_file_cm, NOT used as the garment hip.
  * leg_length            == trouser OUTSEAM. It is ~57% of height and ~21 cm more than the
    table's Inseam_cm on every person, so it cannot be an inseam.
  * front_build           == front chest WIDTH (armpit to armpit, tape across the chest in
    proofs/), not a circumference.
  * arm_length            == sleeve length (shoulder->wrist, matches table Sleeve_Length).
  * neck_waist_length_front == front torso length (neck point -> natural waist).
Values suffixed "_tbr" in the source JSON are kept, flagged, and down-weighted in training
(never silently deleted): a "_tbr" value was evidently marked "to be reviewed".
"""
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "body_measurements_dataset" / "files"
OUT = ROOT / "data" / "cleaned"

FILE_FIELDS = ["chest_circumference_cm", "under_chest_circumference_cm", "waist_circumference_cm",
               "hips_circumference_cm", "pelvis_circumference_cm", "neck_circumference_cm",
               "thigh_circumference_cm", "arm_length_cm", "leg_length_cm",
               "neck_waist_length_front_cm", "shoulder_width_cm", "front_build_cm"]

# Anatomically plausible absolute ranges (adults, cm) and ratio-to-height ranges.
ABS_RANGE = {
    "chest_circumference_cm": (60, 170), "under_chest_circumference_cm": (50, 160),
    "waist_circumference_cm": (45, 175), "hips_circumference_cm": (55, 175),
    "pelvis_circumference_cm": (60, 185), "neck_circumference_cm": (24, 60),
    "thigh_circumference_cm": (32, 95), "arm_length_cm": (40, 85),
    "leg_length_cm": (60, 135), "neck_waist_length_front_cm": (28, 70),
    "shoulder_width_cm": (30, 58), "front_build_cm": (20, 56),
}
RATIO_RANGE = {   # field -> (min, max) of value / height
    "shoulder_width_cm": (0.19, 0.32), "waist_circumference_cm": (0.36, 0.68),
    "chest_circumference_cm": (0.42, 0.85), "leg_length_cm": (0.44, 0.66),
    "arm_length_cm": (0.28, 0.42), "neck_waist_length_front_cm": (0.20, 0.36),
    "front_build_cm": (0.14, 0.30),
}


def parse(raw):
    s = str(raw).strip()
    return float(s.replace("_tbr", "")), s.endswith("_tbr")


def load_people():
    people = []
    for d in sorted(SRC.iterdir(), key=lambda p: int(p.name)):
        m = json.loads((d / "measurements.json").read_text(encoding="utf-8"))
        rec = {"person_id": d.name, "gender": m["gender"], "age": int(m["age"]),
               "height_cm": float(m["height"]), "weight_kg": float(m["weight"])}
        rec["bmi"] = round(rec["weight_kg"] / (rec["height_cm"] / 100) ** 2, 1)
        for f in FILE_FIELDS:
            rec[f], rec[f + "_tbr"] = parse(m[f])
        rec["front_photo"], rec["side_photo"] = f"files/{d.name}/front_img.jpg", f"files/{d.name}/side_img.jpg"
        people.append(rec)
    return people


def boxplot_flags(people):
    """IQR 1.5x box-plot outliers per field (reported separately), plus robust-MAD z per gender."""
    flags = {}
    for f in FILE_FIELDS:
        vals = np.array([p[f] for p in people])
        q1, q3 = np.percentile(vals, [25, 75])
        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        for p in people:
            if p[f] < lo or p[f] > hi:
                flags.setdefault((p["person_id"], f), []).append(
                    f"boxplot_IQR_outlier (outside [{lo:.0f},{hi:.0f}] cm for {f})")
    return flags


def anatomical_flags(people):
    """Impossible / internally inconsistent values. Returns {(id, field): [reasons]}."""
    flags = {}
    def add(pid, field, why):
        flags.setdefault((pid, field), []).append(why)
    for p in people:
        pid, h = p["person_id"], p["height_cm"]
        for f, (lo, hi) in ABS_RANGE.items():
            if not lo <= p[f] <= hi:
                add(pid, f, f"anatomically implausible absolute value {p[f]:g} cm (plausible {lo}-{hi})")
        for f, (lo, hi) in RATIO_RANGE.items():
            r = p[f] / h
            if not lo <= r <= hi:
                add(pid, f, f"value/height = {r:.3f} outside plausible [{lo},{hi}]")
        if p["chest_circumference_cm"] < p["under_chest_circumference_cm"]:
            add(pid, "chest_circumference_cm", "chest < under-chest circumference")
        if p["chest_circumference_cm"] - p["under_chest_circumference_cm"] > 26:
            add(pid, "chest_circumference_cm", "chest - under-chest > 26 cm (re-check tape level)")
        d = p["pelvis_circumference_cm"] - p["hips_circumference_cm"]
        if d > 22:
            add(pid, "pelvis_circumference_cm", f"pelvis - hips_file = {d:.0f} cm (median gap is 9 cm; one of the two is wrong)")
            add(pid, "hips_circumference_cm", f"pelvis - hips_file = {d:.0f} cm (median gap is 9 cm; one of the two is wrong)")
        if p["pelvis_circumference_cm"] > p["chest_circumference_cm"] + 25 and p["gender"] == "female":
            add(pid, "pelvis_circumference_cm", "pelvis exceeds chest by >25 cm")
        if p["front_build_cm"] > p["shoulder_width_cm"] + 12:
            add(pid, "shoulder_width_cm", "shoulder width far below front chest width (front_build)")
            add(pid, "front_build_cm", "front_build far above shoulder width")
    return flags


# Fields that are anatomically impossible and must not be trained on (blank in the clean file).
HARD_QUARANTINE = {
    ("11", "shoulder_width_cm"),   # 15 cm on a 163 cm adult
    ("18", "hips_circumference_cm"),  # 50 cm on a 190 cm / 100 kg man (truncated value?)
    ("5", "pelvis_circumference_cm"),  # 133 cm vs chest 104 cm, hips_file 110 cm
}


def clean_row(p):
    def v(field):
        return "" if (p["person_id"], field) in HARD_QUARANTINE else p[field]
    tbr_frac = np.mean([p[f + "_tbr"] for f in FILE_FIELDS])
    return {
        "person_id": p["person_id"], "gender": p["gender"], "age": p["age"],
        "height_cm": p["height_cm"], "weight_kg": p["weight_kg"], "bmi": p["bmi"],
        "front_photo": p["front_photo"], "side_photo": p["side_photo"],
        # garment-oriented targets
        "chest_cm": v("chest_circumference_cm"), "underbust_cm": v("under_chest_circumference_cm"),
        "waist_cm": v("waist_circumference_cm"),
        "hip_cm": v("pelvis_circumference_cm"),                 # garment hip = pelvis level
        "hips_file_cm": v("hips_circumference_cm"),             # provenance only
        "shoulder_width_cm": v("shoulder_width_cm"), "front_build_width_cm": v("front_build_cm"),
        "neck_cm": v("neck_circumference_cm"), "thigh_cm": v("thigh_circumference_cm"),
        "sleeve_cm": v("arm_length_cm"), "outseam_cm": v("leg_length_cm"),
        "torso_front_cm": v("neck_waist_length_front_cm"),
        "tbr_fraction": round(float(tbr_frac), 2),
        # >= half the tape values were marked "to be reviewed": trust the row less, don't drop it
        "row_weight": round(float(1.0 - 0.65 * tbr_frac), 2),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    people = load_people()
    box, anat = boxplot_flags(people), anatomical_flags(people)

    outliers = []
    for (pid, field), reasons in sorted({**{k: box.get(k, []) + anat.get(k, []) for k in set(box) | set(anat)}}.items()):
        person = next(p for p in people if p["person_id"] == pid)
        hard = (pid, field) in HARD_QUARANTINE
        outliers.append({
            "person_id": pid, "gender": person["gender"], "height_cm": person["height_cm"],
            "weight_kg": person["weight_kg"], "field": field, "raw_value": person[field],
            "tbr_flagged": person[field + "_tbr"],
            "severity": "HARD_QUARANTINE_blanked_in_clean_file" if hard else "flagged_keep_with_caution",
            "reasons": " | ".join(dict.fromkeys(reasons)),
        })
    with open(OUT / "outliers.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(outliers[0].keys())); w.writeheader(); w.writerows(outliers)

    clean = [clean_row(p) for p in people]
    with open(OUT / "body_measurements_clean.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(clean[0].keys())); w.writeheader(); w.writerows(clean)

    lines = [
        "# Dataset audit — body_measurements_dataset (21 people)", "",
        f"People: {len(people)} ({sum(p['gender']=='male' for p in people)} male, "
        f"{sum(p['gender']=='female' for p in people)} female), ages {min(p['age'] for p in people)}-"
        f"{max(p['age'] for p in people)}, height {min(p['height_cm'] for p in people):.0f}-"
        f"{max(p['height_cm'] for p in people):.0f} cm, BMI {min(p['bmi'] for p in people):.1f}-"
        f"{max(p['bmi'] for p in people):.1f}.", "",
        "## Suspicious measurements (aggregates only)", "",
        f"{len(outliers)} person-field combinations flagged; "
        f"{sum(o['severity'].startswith('HARD') for o in outliers)} hard-quarantined (blanked in the clean file).", "",
        "Per-person details are in the local `outliers.csv` only (gitignored); this report "
        "carries counts only.", "",
        "| field | flagged | hard-quarantined |", "|---|---|---|",
    ]
    by_field = Counter(o["field"] for o in outliers)
    hard_by_field = Counter(o["field"] for o in outliers if o["severity"].startswith("HARD"))
    lines += [f"| `{f}` | {by_field[f]} | {hard_by_field.get(f, 0)} |" for f in sorted(by_field)]
    lines += ["", "## `_tbr` flags in the source JSON", ""]
    tbr_counts = {f: sum(p[f + "_tbr"] for p in people) for f in FILE_FIELDS}
    lines += [f"- `{f}`: {c}/21 values suffixed `_tbr`" for f, c in tbr_counts.items()]
    heavy_weights = [round(1.0 - 0.65 * (sum(p[f + "_tbr"] for f in FILE_FIELDS) / len(FILE_FIELDS)), 2)
                     for p in people
                     if sum(p[f + "_tbr"] for f in FILE_FIELDS) / len(FILE_FIELDS) >= 0.9]
    lines += ["", f"{len(heavy_weights)} rows are `_tbr` on >=90% of fields: they enter training with "
              f"`row_weight` {min(heavy_weights):.2f}-{max(heavy_weights):.2f} instead of 1.0, not excluded.", "",
              "## Definition harmonisation (applied in the clean file)", "",
              "- `hip_cm` = source `pelvis_circumference_cm` (garment seat hip). Source "
              "`hips_circumference_cm` kept as `hips_file_cm` for provenance: it runs a median "
              "9 cm smaller and matches neither the photo hip site nor the lookup table.",
              "- `outseam_cm` = source `leg_length_cm` (~57% of height; ~21 cm longer than inseam).",
              "- `front_build_width_cm` = source `front_build_cm`: front chest WIDTH at armpit level "
              "(see proofs/ tape photos), not a circumference.",
              "- `sleeve_cm` = `arm_length_cm`; `torso_front_cm` = `neck_waist_length_front_cm`.", "",
              "## Licence warning", "",
              "`data/body_measurements_dataset/README.md` states CC BY-NC-ND 4.0 and that commercial use "
              "requires purchasing the dataset from the vendor. Training a commercial product on these "
              "21 people without a licence is a legal risk — resolve it before production use.",
              "Calibration constants fitted here are derived from the data (ND = no-derivatives for the "
              "dataset itself); do not redistribute the cleaned CSV commercially without checking."]
    (OUT / "audit_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT/'body_measurements_clean.csv'} ({len(clean)} rows)")
    print(f"wrote {OUT/'outliers.csv'} ({len(outliers)} flagged person-fields, "
          f"{sum(o['severity'].startswith('HARD') for o in outliers)} hard-quarantined)")
    print(f"wrote {OUT/'audit_report.md'}")


if __name__ == "__main__":
    main()
