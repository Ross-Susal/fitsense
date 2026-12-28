"""Run the FitSense vision/measurement pipeline over the cleaned dataset and save
one feature row per person for training:  python tools/extract_features.py

Raw (uncalibrated) photo readings + pose/camera features + tape targets from
data/cleaned/body_measurements_clean.csv -> data/cleaned/features.csv
People whose photos fail are kept with an error note (never silently dropped).
"""
import csv
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.engine.measure import measure
from app.engine.pose_quality import assess
from app.engine.vision import analyse_view

CLEAN = ROOT / "data" / "cleaned" / "body_measurements_clean.csv"
OUT = ROOT / "data" / "cleaned" / "features.csv"
SRC = ROOT / "data" / "body_measurements_dataset"


def extract(person):
    h = float(person["height_cm"])
    fv = analyse_view(SRC / person["front_photo"], h)
    sv = analyse_view(SRC / person["side_photo"], h)
    m = measure(fv, sv)
    af, asd = assess(fv, "front"), assess(sv, "side")
    s = m["sites"]
    row = {k: person[k] for k in person}
    diag = m.get("diagnostics") or {}
    torso_d = diag.get("torso") or {}
    outfit_d = diag.get("outfit") or {}
    upper_d = diag.get("upper") or {}
    def _yc(site, key):
        v = s[site].get(key)
        return v
    row.update({
        "gender_f": 1 if person["gender"] == "female" else 0,
        # raw (pre-yaw-correction) readings - same source as learned.build_features
        "photo_chest": s["chest"]["ellipse_raw_cm"], "photo_chest_raw": s["chest"]["ellipse_raw_cm"],
        "photo_underbust": s["underbust"]["ellipse_raw_cm"],
        "photo_waist": s["waist"]["ellipse_raw_cm"], "photo_waist_raw": s["waist"]["ellipse_raw_cm"],
        "photo_trouser": s["trouser_waist"]["ellipse_raw_cm"],
        "photo_hip": s["hip"]["ellipse_raw_cm"], "photo_hip_raw": s["hip"]["ellipse_raw_cm"],
        "width_chest": s["chest"]["width_raw_cm"], "depth_chest": s["chest"]["depth_raw_cm"],
        "width_underbust": s["underbust"]["width_raw_cm"], "depth_underbust": s["underbust"]["depth_raw_cm"],
        "width_trouser": s["trouser_waist"]["width_raw_cm"], "depth_trouser": s["trouser_waist"]["depth_raw_cm"],
        # yaw-corrected (per-region, damped) counterparts + observed (pre-loose-shrink) widths
        "photo_chest_yawcorr": _yc("chest", "ellipse_yawcorr_cm"), "photo_underbust_yawcorr": _yc("underbust", "ellipse_yawcorr_cm"),
        "photo_waist_yawcorr": _yc("waist", "ellipse_yawcorr_cm"), "photo_trouser_yawcorr": _yc("trouser_waist", "ellipse_yawcorr_cm"),
        "photo_hip_yawcorr": _yc("hip", "ellipse_yawcorr_cm"),
        "width_chest_yawcorr": _yc("chest", "width_cm"), "depth_chest_yawcorr": _yc("chest", "depth_cm"),
        "width_underbust_yawcorr": _yc("underbust", "width_cm"), "depth_underbust_yawcorr": _yc("underbust", "depth_cm"),
        "width_trouser_yawcorr": _yc("trouser_waist", "width_cm"), "depth_trouser_yawcorr": _yc("trouser_waist", "depth_cm"),
        "width_waist_yawcorr": _yc("waist", "width_cm"), "depth_waist_yawcorr": _yc("waist", "depth_cm"),
        "width_hip_yawcorr": _yc("hip", "width_cm"), "depth_hip_yawcorr": _yc("hip", "depth_cm"),
        "width_chest_obs": _yc("chest", "width_obs_cm"), "width_waist_obs": _yc("waist", "width_obs_cm"),
        "frontbuild_yawcorr_cm": m.get("front_build_yawcorr_cm"),
        "width_waist": s["waist"]["width_raw_cm"], "depth_waist": s["waist"]["depth_raw_cm"],
        "width_hip": s["hip"]["width_raw_cm"], "depth_hip": s["hip"]["depth_raw_cm"],
        "torso_grad_frac": torso_d.get("grad_frac"), "torso_filled_frac": torso_d.get("filled_frac"),
        "hand_on_hip": 1 if (torso_d.get("pose") or {}).get("any_hand_on_hip") else 0,
        "loose_lower": 1 if outfit_d.get("loose_lower") else 0,
        "loose_upper": 1 if upper_d.get("loose_upper") else 0,
        "upper_excess_chest": upper_d.get("excess_chest"), "upper_excess_waist": upper_d.get("excess_waist"),
        "upper_sleeve_excess": upper_d.get("sleeve_excess"), "upper_taper_index": upper_d.get("taper_index"),
        "shoulder_drop_cm": upper_d.get("shoulder_drop_cm"),
        "top_hem_below_hip": 1 if upper_d.get("hem_below_hip") else 0,
        "thigh_reconstructed": 1 if m.get("thigh_reconstructed") else 0,
        "leg_ankle_ratio": outfit_d.get("ankle_ratio"),
        "shoulder_lm_cm": m["shoulder_width_cm"], "hip_lm_cm": m["hip_landmark_width_cm"],
        "neck_raw_cm": m["neck_raw_cm"], "upperarm_raw_cm": m["upper_arm_raw_cm"],
        "calf_raw_cm": m["calf_raw_cm"], "thigh_raw_cm": m["thigh_cm"],
        "sleeve_raw_cm": m["sleeve_length_cm"], "inseam_raw_cm": m["inseam_cm"],
        "inseam_estimated": 1 if m["inseam_estimated"] else 0,
        "outseam_raw_cm": m["outseam_raw_cm"], "torsofront_raw_cm": m["torso_front_raw_cm"],
        "frontbuild_raw_cm": m["front_build_raw_cm"],
        "arms_clear": 1 if m["arms_clear_at_chest"] else 0,
        "front_yaw_deg": af["yaw_deg"], "torso_yaw_deg": af.get("torso_yaw_deg"),
        "pelvis_yaw_deg": af.get("pelvis_yaw_deg"), "twist_deg": af.get("twist_deg"),
        "face_turn_deg": af.get("face_turn_deg"),
        "side_yaw_deg": asd["yaw_deg"],
        "side_deviation_deg": m["side_deviation_deg"], "spine_tilt_deg": af["spine_tilt_deg"],
        "shoulder_tilt_deg": af["shoulder_tilt_deg"], "arm_abduction_deg": af["arm_abduction_deg"],
        "elbow_flexion_deg": af["elbow_flexion_deg"], "knee_bend_deg": af["knee_bend_deg"],
        "quality_front": af["score"], "quality_side": asd["score"],
        "edge_front": af["edge_alignment"], "edge_side": asd["edge_alignment"],
        "head_fraction": af["head_fraction"], "fill_front": af["fill_ratio"], "fill_side": asd["fill_ratio"],
        "error": "",
    })
    return row


def main():
    people = list(csv.DictReader(open(CLEAN, encoding="utf-8")))
    rows = []
    for p in people:
        try:
            rows.append(extract(p))
            print(f"{p['person_id']:>3} ok  chest_raw={rows[-1]['photo_chest_raw']} tape={p['chest_cm']}", flush=True)
        except Exception as e:                     # keep the person, mark the failure
            r = {k: p.get(k, "") for k in p}; r["error"] = f"{type(e).__name__}: {e}"
            rows.append(r)
            print(f"{p['person_id']:>3} FAILED {e}", flush=True)
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    print(f"wrote {OUT} ({len(rows)} rows, {sum(1 for r in rows if r.get('error'))} failures)")


if __name__ == "__main__":
    main()
