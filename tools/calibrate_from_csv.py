"""Refit the correction factors from real people (photos + tape measurements) and report honest errors.

    python tools/calibrate_from_csv.py my_people.csv            # report only
    python tools/calibrate_from_csv.py my_people.csv --write    # also save app/engine/calibration.json (old one is backed up)

CSV columns (header required; leave a value empty if you do not have it):
    person, front, side, height_cm, chest, underbust, waist, hip, shoulder_width, back_width
  person  : any id; several rows with the same id are the same human (they are held out together)
  front / side : photo paths. Measurements are tape measurements in cm (chest = bust for women).
Use 30+ different people (mixed sizes, ages, clothing) before trusting the result. See docs/SENIOR_AUDIT_AND_TRAINING.md and the Accuracy section of README.md.
"""
import argparse
import csv
import shutil
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from app.engine import calibrate as C
from app.engine.measure import measure
from app.engine.vision import analyse_view, check_full_body

COLS = {"chest": "chest", "underbust": "underbust", "waist": "waist", "hip": "hip",
        "shoulder": "shoulder_width", "back": "back_width"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.csv, newline="", encoding="utf-8")))
    names, persons, raws, refs = [], [], [], []
    for i, r in enumerate(rows):
        h = float(r["height_cm"])
        fv, sv = analyse_view(r["front"], h), analyse_view(r["side"], h)
        check_full_body(fv); check_full_body(sv)
        raws.append(C.raw_values(measure(fv, sv)))
        refs.append({k: float(r[c]) for k, c in COLS.items() if r.get(c) not in (None, "")})
        persons.append(r.get("person") or str(i)); names.append(f"{persons[-1]}#{i}")
        print(f"measured {names[-1]}", flush=True)
    if len(set(persons)) < 3:
        sys.exit("Need at least 3 different people.")
    k = C.fit_factors(raws, refs)
    print("\nFitted factors:", {q: round(v, 3) for q, v in k.items()})
    errs = {q: [] for q in COLS}
    for p in sorted(set(persons)):
        tr = [i for i, x in enumerate(persons) if x != p]
        kp = C.fit_factors([raws[i] for i in tr], [refs[i] for i in tr])
        for i, x in enumerate(persons):
            if x == p:
                pred = C.apply_factors(raws[i], kp)
                for q in COLS:
                    if q in refs[i]:
                        errs[q].append(abs(pred[q] - refs[i][q]))
    print("\nLeave-one-PERSON-out mean absolute error (cm):")
    for q, v in errs.items():
        if v:
            print(f"  {q:10s} {np.mean(v):5.2f}   worst {max(v):5.1f}   (n={len(v)})")
    if len(set(persons)) < 30:
        print(f"\nNOTE: only {len(set(persons))} people. Treat these numbers as indicative, not proven.")
    if a.write:
        dst = ROOT / "app" / "engine" / "calibration.json"
        shutil.copy(dst, dst.with_suffix(".json.bak"))
        C.save(k, dst)
        print(f"\nSaved {dst} (previous version: {dst.with_suffix('.json.bak').name}). Restart the app to use it.")
        print("Also update TYPICAL_ERR_CM in app/engine/pipeline.py with the errors above.")


if __name__ == "__main__":
    main()
