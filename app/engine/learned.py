"""Runtime for the model trained by tools/train_model.py (app/engine/learned_model.json).

Per garment measurement the saved model contains sub-models (prior / photo / full /
full2), each a standardized ridge with its leave-one-person-out sigma. The chosen
combination kind comes from LOOCV selection. At runtime the photo-side sigma is
scaled by photo quality (yaw/tilt/edge/arm pose): the training photos were mostly
arms-down home photos, so for a clean A-pose photo the photo side earns more trust,
and for a turned/low-camera photo it earns less. A "loose clothing" guard inflates
the photo sigma when the photo reads far above the height+weight prior (the classic
baggy-clothes signature) — a camera cannot see through fabric, so the prior wins.
"""
import json
import math
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).with_name("learned_model.json")
_MODEL = None


def load_model(path=MODEL_PATH):
    global _MODEL
    if _MODEL is None:
        try:
            _MODEL = json.load(open(path, encoding="utf-8"))
        except (OSError, ValueError):
            _MODEL = {}
    return _MODEL


def available():
    return bool(load_model().get("targets"))


def build_features(height_cm, weight_kg, gender, m, assess_front, assess_side):
    """Feature dict (same names as data/cleaned/features.csv) from a measure() result.

    Photo features are the *raw* (pre-yaw-correction) ellipse/width/depth: on the 21
    tape-measured people the landmark-z yaw correction consistently made LOOCV worse
    (chest 10.8 vs 6.6 cm scaled MAE), so the ridge learns from raw readings plus the
    yaw/pose features instead. Reconstruction diagnostics (gradient-filled torso rows,
    hand-on-hip, loose lower garment, reconstructed thigh) are included so the model
    can discount photo readings exactly where the arm/outfit reconstruction was needed."""
    s = m["sites"]
    def ell(site):
        v = s[site].get("ellipse_raw_cm") or s[site].get("ellipse_circumference_cm")
        return float(v) if v else None
    def wd(site, key_raw, key_corr):
        v = s[site].get(key_raw)
        if v is None:
            v = s[site].get(key_corr)
        return float(v) if v else None
    diag = m.get("diagnostics") or {}
    torso_d = diag.get("torso") or {}
    pose_d = torso_d.get("pose") or {}
    outfit_d = diag.get("outfit") or m.get("outfit") or {}
    upper_d = diag.get("upper") or m.get("upper_outfit") or {}
    def ell_corr(site):
        v = s[site].get("ellipse_yawcorr_cm") or ell(site)
        return float(v) if v else None
    def wd_corr(site, key_corr, key_raw):
        v = s[site].get(key_corr)
        if v is None:
            v = s[site].get(key_raw)
        return float(v) if v else None
    feats = {
        "height_cm": float(height_cm), "weight_kg": float(weight_kg),
        "bmi": float(weight_kg) / (float(height_cm) / 100) ** 2,
        "gender_f": 1.0 if gender == "female" else 0.0,
        "photo_chest": ell("chest"), "photo_underbust": ell("underbust"),
        "photo_waist": ell("waist"), "photo_trouser": ell("trouser_waist"), "photo_hip": ell("hip"),
        # yaw-corrected (per-region, damped) counterparts: the ridge may learn to
        # prefer these for turned photos while keeping raw for square ones
        "photo_chest_yawcorr": ell_corr("chest"), "photo_underbust_yawcorr": ell_corr("underbust"),
        "photo_waist_yawcorr": ell_corr("waist"), "photo_trouser_yawcorr": ell_corr("trouser_waist"),
        "photo_hip_yawcorr": ell_corr("hip"),
        "width_chest": wd("chest", "width_raw_cm", "width_cm"), "depth_chest": wd("chest", "depth_raw_cm", "depth_cm"),
        "width_underbust": wd("underbust", "width_raw_cm", "width_cm"), "depth_underbust": wd("underbust", "depth_raw_cm", "depth_cm"),
        "width_waist": wd("waist", "width_raw_cm", "width_cm"), "depth_waist": wd("waist", "depth_raw_cm", "depth_cm"),
        "width_hip": wd("hip", "width_raw_cm", "width_cm"), "depth_hip": wd("hip", "depth_raw_cm", "depth_cm"),
        "width_chest_yawcorr": wd_corr("chest", "width_cm", "width_raw_cm"), "depth_chest_yawcorr": wd_corr("chest", "depth_cm", "depth_raw_cm"),
        "width_underbust_yawcorr": wd_corr("underbust", "width_cm", "width_raw_cm"), "depth_underbust_yawcorr": wd_corr("underbust", "depth_cm", "depth_raw_cm"),
        "width_waist_yawcorr": wd_corr("waist", "width_cm", "width_raw_cm"), "depth_waist_yawcorr": wd_corr("waist", "depth_cm", "depth_raw_cm"),
        "width_hip_yawcorr": wd_corr("hip", "width_cm", "width_raw_cm"), "depth_hip_yawcorr": wd_corr("hip", "depth_cm", "depth_raw_cm"),
        "shoulder_lm_cm": m["shoulder_width_cm"], "hip_lm_cm": m["hip_landmark_width_cm"],
        "neck_raw_cm": m["neck_raw_cm"], "upperarm_raw_cm": m["upper_arm_raw_cm"],
        "thigh_raw_cm": m["thigh_cm"], "sleeve_raw_cm": m["sleeve_length_cm"],
        "outseam_raw_cm": m["outseam_raw_cm"], "torsofront_raw_cm": m["torso_front_raw_cm"],
        "frontbuild_raw_cm": m["front_build_raw_cm"],
        "frontbuild_yawcorr_cm": m.get("front_build_yawcorr_cm"),
        "arms_clear": 1.0 if m["arms_clear_at_chest"] else 0.0,
        "front_yaw_deg": assess_front["yaw_deg"], "side_deviation_deg": m["side_deviation_deg"],
        "torso_yaw_deg": m.get("torso_yaw_deg", assess_front.get("torso_yaw_deg")),
        "pelvis_yaw_deg": m.get("pelvis_yaw_deg", assess_front.get("pelvis_yaw_deg")),
        "twist_deg": m.get("twist_deg", assess_front.get("twist_deg")),
        "loose_upper": 1.0 if (upper_d.get("loose_upper") or m.get("loose_upper")) else 0.0,
        "upper_excess_chest": upper_d.get("excess_chest"),
        "upper_excess_waist": upper_d.get("excess_waist"),
        "upper_sleeve_excess": upper_d.get("sleeve_excess"),
        "top_hem_below_hip": 1.0 if upper_d.get("hem_below_hip") else 0.0,
        "arm_abduction_deg": assess_front["arm_abduction_deg"] or 0.0,
        "quality_front": assess_front["score"], "quality_side": assess_side["score"],
        "spine_tilt_deg": m.get("spine_tilt_deg"),
        "torso_grad_frac": torso_d.get("grad_frac"),
        "torso_filled_frac": torso_d.get("filled_frac"),
        "hand_on_hip": 1.0 if pose_d.get("any_hand_on_hip") else 0.0,
        "loose_lower": 1.0 if outfit_d.get("loose_lower") else 0.0,
        "thigh_reconstructed": 1.0 if m.get("thigh_reconstructed") else 0.0,
        "leg_ankle_ratio": outfit_d.get("ankle_ratio"),
    }
    return {k: (float(v) if v is not None and np.isfinite(v) else None) for k, v in feats.items()}


def _predict(sub, feats):
    if sub is None:
        return None
    xs = []
    for f in sub["features"]:
        v = feats.get(f)
        if v is None or not np.isfinite(v):
            return None
        xs.append(v)
    x = (np.array(xs) - np.array(sub["mu"])) / np.array(sub["sd"])
    return float(sub["intercept"] + x @ np.array(sub["beta"]))


def _quality_factor(af, asd, m):
    q = min(af["score"], asd["score"])
    factor = 1.0 + (0.85 - q) * 1.2                    # training photos averaged q~0.85
    if m["arms_clear_at_chest"] and (af["arm_abduction_deg"] or 0) >= 25:
        factor *= 0.75                                  # clean A-pose: photo earns trust
    diag = m.get("diagnostics") or {}
    upper_d = diag.get("upper") or m.get("upper_outfit") or {}
    if upper_d.get("loose_upper") or m.get("loose_upper"):
        factor *= 1.25                                  # loose top: fabric width is not body width
    return float(min(max(factor, 0.6), 1.9))


def _blend(a, sa, b, sb):
    return (a / sa ** 2 + b / sb ** 2) / (1 / sa ** 2 + 1 / sb ** 2), 1.0 / math.sqrt(1 / sa ** 2 + 1 / sb ** 2)


def predict_target(target, feats, af, asd, m, use_prior=True):
    """Returns dict(final, photo, prior, sigma_cm, kind, loose) or None if unknown target."""
    model = load_model()
    t = model.get("targets", {}).get(target)
    if not t:
        return None
    prior = _predict(t.get("prior"), feats)
    photo = _predict(t.get("photo"), feats)
    full = _predict(t.get("full"), feats)
    full2 = _predict(t.get("full2"), feats)
    rmse = t["loocv_rmse_cm"]
    qf = _quality_factor(af, asd, m)
    loose = False
    # detected loose top (upper-body analogue of the loose-trouser flag): distrust the
    # photo side for the sites the garment covers, even if it agrees with the prior --
    # a loose tee over a slim person can sit near the prior by luck while still
    # hiding the real chest/waist shape.
    upper_d = (m.get("diagnostics") or {}).get("upper") or m.get("upper_outfit") or {}
    if target in ("chest", "underbust", "waist") and (upper_d.get("loose_upper") or m.get("loose_upper")):
        loose = True
        qf = min(qf * 1.25, 3.5)
    # loose-clothing guard: photo far above the height+weight prior is distrusted
    if photo is not None and prior is not None:
        excess = photo - prior
        lim = 1.5 * max(rmse.get("prior", 5.0), 0.5)
        if excess > lim:
            loose = True
            qf = min(qf * (1.0 + (excess / lim - 1.0)), 3.5)
    kind = t["chosen"]
    photo_best = full2 if (full2 is not None and kind in ("full2", "blend2")) else (photo if photo is not None else full)
    sig_photo = max(rmse.get("photo", 8.0), 0.5) * qf
    sig_full2 = max(rmse.get("full2", rmse.get("photo", 8.0)), 0.5) * (qf ** 0.5)
    if not use_prior:
        final, sigma = photo_best, (sig_photo if kind not in ("full2", "blend2") else sig_full2)
        if final is None:
            final, sigma = prior, max(rmse.get("prior", 5.0), 0.5)
    elif kind == "prior" or prior is None:
        final, sigma = prior, max(rmse.get("prior", 5.0), 0.5)
    elif kind == "photo" or photo is None and kind != "blend2":
        final, sigma = (photo, sig_photo) if photo is not None else (prior, max(rmse.get("prior", 5.0), 0.5))
    elif kind == "full":
        final, sigma = (full, sig_photo) if full is not None else (prior, max(rmse.get("prior", 5.0), 0.5))
    elif kind == "full2":
        final, sigma = (full2, sig_full2) if full2 is not None else (prior, max(rmse.get("prior", 5.0), 0.5))
    elif kind == "blend2" and full2 is not None:
        final, sigma = _blend(prior, max(rmse.get("prior", 5.0), 0.5), full2, sig_full2)
    else:  # blend (or fallbacks)
        if photo is not None:
            final, sigma = _blend(prior, max(rmse.get("prior", 5.0), 0.5), photo, sig_photo)
        else:
            final, sigma = prior, max(rmse.get("prior", 5.0), 0.5)
    if final is None:
        return None
    return {"final": float(final), "photo": photo, "prior": prior,
            "sigma_cm": float(max(sigma, 1.0)), "kind": kind, "loose": loose,
            "photo_feature": t["photo_feature"]}


def predict_all(feats, af, asd, m, use_prior=True):
    return {t: predict_target(t, feats, af, asd, m, use_prior=use_prior)
            for t in load_model().get("targets", {})}


def model_info():
    model = load_model()
    return {"version": model.get("version"), "trained_on": model.get("trained_on"),
            "n_people": model.get("n_people"),
            "targets": {k: {"chosen": v["chosen"], "sigma_cm": v["sigma_cm"],
                            "loocv_mae_cm": v["loocv_mae_cm"]} for k, v in model.get("targets", {}).items()}}
