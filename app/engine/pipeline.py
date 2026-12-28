"""photos + height + weight + gender  ->  measurements, body shape, quality warnings, pictures.

Two estimation paths:
  * LEARNED (default when app/engine/learned_model.json exists): per-measurement ridge
    models trained on tape-measured people (tools/train_model.py), combining the photo
    reading with a height+weight prior, with trust scaled by photo/pose quality and a
    loose-clothing guard. Errors shown are leave-one-person-out sigmas.
  * LEGACY fallback: silhouette ellipses x calibration factors (photo only) —
    kept for when the learned model file is absent.

No Excel/lookup table is used anywhere: the height+weight side, when used, is
the learned prior from tape-measured people; body shape comes from the final
chest/waist/hip ratios only (app/engine/fusion.py), and measurements with no
tape labels (upper arm, calf) are labelled unvalidated photo estimates.
"""
from pathlib import Path

import numpy as np

from . import calibrate as C
from . import learned
from .fusion import classify_body_shape
from .gradients import edge_picture_b64
from .measure import measure
from .overlay import frontalised_front, lines_picture, normalized_person
from .pose_quality import assess
from .vision import (PhotoError, analyse_bgr, check_full_body, edge_alignment,
                     load_image, L_SH, R_SH)

CALIBRATION = C.load(Path(__file__).with_name("calibration.json"))
MODEL = learned.load_model()

LEGACY_TYPICAL_ERR_CM = {"shoulder_width": 2.4, "chest": 6.9, "underbust": 2.1, "waist": 2.8, "trouser_waist": 2.8,
                         "hip": 2.1, "back_width": 3.0, "inseam": None, "thigh": None, "sleeve_length": None,
                         "neck": None, "upper_arm": None, "calf": None, "torso_length": None}


def _typical_errors():
    """Per-measurement sigma for size recommendation: learned LOOCV sigmas when available."""
    if MODEL.get("targets"):
        err = {k: v["sigma_cm"] for k, v in MODEL["targets"].items()}
        err["shoulder_width"] = MODEL["targets"]["shoulder_width"]["sigma_cm"]
        err["trouser_waist"] = MODEL["targets"]["waist"]["sigma_cm"]
        err["inseam"] = 5.0
        err["torso_length"] = err.get("torso_front_length")
        return err
    return dict(LEGACY_TYPICAL_ERR_CM)


TYPICAL_ERR_CM = _typical_errors()


class InputError(ValueError):
    """Bad height / weight / gender typed by the user (message is shown to them)."""


def validate_inputs(height_cm, weight_kg, sex):
    try:
        height_cm, weight_kg = float(height_cm), float(weight_kg)
    except (TypeError, ValueError):
        raise InputError("Height and weight must be numbers.")
    sex = (sex or "").strip().lower()
    if sex not in ("male", "female"):
        raise InputError("Please choose male or female (it selects the size chart and products).")
    if not 120 <= height_cm <= 220:
        raise InputError("Height must be between 120 and 220 cm.")
    if not 30 <= weight_kg <= 250:
        raise InputError("Weight must be between 30 and 250 kg.")
    bmi = weight_kg / (height_cm / 100) ** 2
    if not 11 <= bmi <= 70:
        raise InputError("That height and weight combination is not possible. Please check both values.")
    return height_cm, weight_kg, sex, bmi


def _shoulder_ratio(v):
    return float(np.linalg.norm(v.lm[L_SH][:2] - v.lm[R_SH][:2]) / (v.bottom - v.top))


def _fill_ratio(v):
    ys, xs = np.where(v.mask > 0)
    return float((v.mask > 0).sum() / ((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1)))


GROUPS = {"shoulder_width": "tops", "chest": "tops", "underbust": "tops", "waist": "tops",
          "neck": "tops", "upper_arm": "tops", "front_build_width": "tops", "back_width": "tops",
          "trouser_waist": "trousers", "hip": "trousers", "thigh": "trousers", "calf": "trousers",
          "inseam": "lengths", "outseam": "lengths", "sleeve_length": "lengths", "torso_length": "lengths"}


def measure_person(front_img, side_img, height_cm, weight_kg, sex, overlays=True, use_prior=True):
    """front_img/side_img: path, or raw bytes. Raises PhotoError / InputError with user-facing messages."""
    height_cm, weight_kg, sex, bmi = validate_inputs(height_cm, weight_kg, sex)
    fv = analyse_bgr(load_image(front_img), height_cm)
    sv = analyse_bgr(load_image(side_img), height_cm)
    check_full_body(fv)
    check_full_body(sv)
    af, asd = assess(fv, "front"), assess(sv, "side")
    if _shoulder_ratio(fv) < 0.12 or af["yaw_deg"] > 55 or (af.get("torso_yaw_deg") or 0) > 50:
        raise PhotoError("The front photo looks like a side view. Please upload the photo where you face the camera as the FRONT photo.")
    if _shoulder_ratio(sv) > 0.10 or asd["yaw_deg"] < 35:
        raise PhotoError("The side photo looks like a front view. Please upload the photo where you stand sideways to the camera as the SIDE photo.")
    for name, v in (("front", fv), ("side", sv)):
        if edge_alignment(v) < 0.80:      # was 0.93 for GrabCut on plain walls; the neural mask
            raise PhotoError(f"We could not trace the outline of your body reliably in the {name} photo (busy background, or "
                             "clothes the same colour as the wall). Please retake it against a plain wall, wearing something "
                             "that contrasts with it.")

    warnings, notes = [], []
    for a in (af, asd):
        for issue in a["issues"]:
            if issue not in warnings:
                warnings.append(issue)
    if bmi < 16 or bmi > 40:
        notes.append("Your height/weight give a BMI outside the typical range. Please make sure both values are correct.")

    m = measure(fv, sv)
    lv = m["levels_nu"]
    diag = m.get("diagnostics") or {}
    outfit = diag.get("outfit") or {}
    if (diag.get("torso", {}).get("pose") or {}).get("any_hand_on_hip"):
        notes.append("A bent arm / hand on the hip was detected in the front photo. The shoulder was still read "
                     "from the landmarks first; for chest, waist and hip the covered side was then rebuilt from "
                     "the torso curve of the visible rows (gradient arm/torso edge where present), so the hand "
                     "does not widen those readings.")
    if outfit.get("loose_lower"):
        notes.append("Your trousers look straight and loose from hip to ankle, so the thigh was reconstructed "
                     "with a body-shaped leg profile instead of reading the fabric width.")
    upper = diag.get("upper") or m.get("upper_outfit") or {}
    if upper.get("loose_upper"):
        notes.append("Your top looks loose/baggy (wide straight torso and sleeves relative to your shoulder "
                     "joints), so chest/waist widths were shrunk toward a fitted-top profile anchored on "
                     "your shoulder landmarks instead of reading the fabric width. A fitted top would "
                     "sharpen these readings a lot.")
    elif upper.get("garment") == "long_top" and outfit.get("garment") == "trousers_or_leggings":
        # (a hem line below the hip over shorts/a skirt is that garment's hem, not the top's)
        notes.append("Your top hangs below your hips, so the hip was read above its hem instead of "
                     "through the fabric.")
    _tyaw, _pyaw = m.get("torso_yaw_deg"), m.get("pelvis_yaw_deg")
    if _tyaw is not None and _pyaw is not None and max(_tyaw, _pyaw) > 12:
        notes.append(f"You are turned about {max(_tyaw, _pyaw):.0f}° from square-on in the front photo "
                     f"(shoulders {_tyaw:.0f}°, hips {_pyaw:.0f}°). Each measurement was corrected for its "
                     "own angle (chest by the shoulders, hip by the pelvis) and the 'Frontalised' picture "
                     "shows you straightened square-on; facing the camera straight on would still give "
                     "the cleanest readings.")
    elif outfit.get("garment") == "skirt_or_dress_or_long_top":
        notes.append("A skirt/dress-like lower garment was detected: the hip was read above its hem and the "
                     "thigh reconstructed from the visible legs below it.")
    if m.get("thigh_reconstructed") and outfit.get("recon_source") not in ("loose_trouser_template",):
        notes.append("The thigh could not be read directly through the clothing, so it was estimated from the "
                     "visible leg below the hem using a body-shaped leg profile for your height.")
    if not m["arms_clear_at_chest"]:
        notes.append("Your arms are close to your body in the front photo. The model was trained largely on such "
                     "photos, but holding your arms slightly away (A-pose) still gives the cleanest chest reading.")

    # legacy calibration (photo only); the learned path below supersedes it when available
    cal = C.apply_factors(C.raw_values(m), CALIBRATION)
    trouser_photo_leg = (m["sites"]["trouser_waist"].get("ellipse_raw_cm")
                         or m["sites"]["trouser_waist"]["ellipse_circumference_cm"]) * CALIBRATION["waist"]
    chest_label = "Chest" if sex == "male" else "Bust"

    final_vals, photo_vals, prior_vals, err_vals, status_vals = {}, {}, {}, {}, {}
    learned_used = bool(MODEL.get("targets"))
    prior_ok = use_prior and 16.0 <= bmi <= 45.0 and 140.0 <= height_cm <= 205.0
    if use_prior and not prior_ok:
        notes.append("Height/weight are outside the range of the trained people (BMI about 16-45), "
                     "so only the photo reading is used, without the height+weight prior.")
    if learned_used:
        feats = learned.build_features(height_cm, weight_kg, sex, m, af, asd)
        preds = learned.predict_all(feats, af, asd, m, use_prior=prior_ok)

        def take(key, target):
            p = preds.get(target)
            if not p or p["final"] is None:
                return False
            final_vals[key] = p["final"]; photo_vals[key] = p["photo"]; prior_vals[key] = p["prior"]
            err_vals[key] = p["sigma_cm"]
            status_vals[key] = f"learned {p['kind']}" + (" · loose-clothing guard" if p["loose"] else "")
            return True

        take("shoulder_width", "shoulder_width")
        take("chest", "chest"); take("underbust", "underbust"); take("waist", "waist")
        # trouser waist: no tape labels exist for it — derive from the natural waist using the
        # photo's own waist->trouser-level offset (scaled by the waist calibration ratio)
        if "waist" in final_vals:
            wr = m["sites"]["waist"].get("ellipse_raw_cm") or m["sites"]["waist"]["ellipse_circumference_cm"]
            tr = m["sites"]["trouser_waist"].get("ellipse_raw_cm") or m["sites"]["trouser_waist"]["ellipse_circumference_cm"]
            ratio = (photo_vals["waist"] / wr) if (photo_vals.get("waist") and wr) else 1.0
            delta = float(np.clip((tr - wr) * ratio, -3, 12)) if (tr and wr) else 3.0
            trouser_photo = tr * ratio if tr else None
            final_vals["trouser_waist"] = final_vals["waist"] + delta
            photo_vals["trouser_waist"] = trouser_photo
            prior_vals["trouser_waist"] = (prior_vals["waist"] + delta) if prior_vals.get("waist") else None
            err_vals["trouser_waist"] = err_vals.get("waist")
            status_vals["trouser_waist"] = "derived from waist + photo level offset"
        take("hip", "hip"); take("thigh", "thigh"); take("neck", "neck")
        take("sleeve_length", "sleeve_length"); take("torso_length", "torso_front_length")
        take("outseam", "outseam"); take("front_build_width", "front_build_width")
        # inseam: photo crotch when visible, else from the learned outseam via the fixed inseam/outseam ratio
        if final_vals.get("outseam") and m["outseam_raw_cm"]:
            ratio_out = final_vals["outseam"] / m["outseam_raw_cm"]
            prior_ins = final_vals["outseam"] * MODEL.get("inseam_to_outseam_ratio", 0.78)
            if not m["inseam_estimated"]:
                photo_ins = m["inseam_cm"] * ratio_out
                final_vals["inseam"] = 0.65 * photo_ins + 0.35 * prior_ins
                photo_vals["inseam"] = photo_ins; status_vals["inseam"] = "photo crotch + outseam prior"
            else:
                final_vals["inseam"] = prior_ins; photo_vals["inseam"] = m["inseam_cm"] * ratio_out
                status_vals["inseam"] = "from outseam (clothing hides the crotch)"
            prior_vals["inseam"] = prior_ins; err_vals["inseam"] = 5.0
        if any(p and p["loose"] for p in preds.values()):
            warnings.append("Some photo measurements are much larger than expected for your height and weight — "
                            "loose clothing is the usual cause. Those values have been pulled towards the "
                            "height+weight estimate; fitted clothes would sharpen them.")
        if min(af["score"], asd["score"]) < 0.6:
            notes.append("Photo quality is low (pose/camera/background), so the results lean heavily on "
                         "height and weight. Retaking with the guide below will sharpen the photo side.")
    else:
        # LEGACY fallback (no learned model file): calibrated photo readings only.
        photo_vals = {"shoulder_width": cal["shoulder"], "chest": cal["chest"], "underbust": cal["underbust"], "waist": cal["waist"],
                      "trouser_waist": trouser_photo_leg, "hip": cal["hip"], "back_width": cal["back"], "inseam": m["inseam_cm"],
                      "thigh": m["thigh_cm"], "sleeve_length": m["sleeve_length_cm"],
                      "outseam": m["outseam_raw_cm"], "front_build_width": m["front_build_raw_cm"],
                      "neck": m["neck_raw_cm"], "torso_length": m["torso_front_raw_cm"]}
        final_vals = dict(photo_vals)
        for k in final_vals:
            err_vals[k] = LEGACY_TYPICAL_ERR_CM.get(k)
            status_vals[k] = "photo"

    # measurements with no tape labels anywhere: unvalidated photo estimates (labelled honestly)
    for k, photo_raw in (("upper_arm", m["upper_arm_raw_cm"]), ("calf", m["calf_raw_cm"])):
        if k not in final_vals and photo_raw:
            final_vals[k] = photo_raw; photo_vals[k] = photo_raw; prior_vals[k] = None
            err_vals[k] = None; status_vals[k] = "photo estimate, unvalidated"
    if "back_width" not in final_vals:
        bw = m["shoulder_width_cm"] * CALIBRATION["back_from_shoulder"]
        final_vals["back_width"] = bw; photo_vals["back_width"] = bw; prior_vals["back_width"] = None
        err_vals["back_width"] = 3.0; status_vals["back_width"] = "estimated from shoulder width"

    meta = {"shoulder_width": "Shoulder width", "chest": chest_label, "underbust": "Underbust",
            "waist": "Waist (natural)", "trouser_waist": "Trouser waist", "hip": "Hip (garment seat)",
            "front_build_width": "Front build (chest width)", "back_width": "Back width",
            "inseam": "Inseam", "outseam": "Outseam (waist to floor)", "thigh": "Thigh",
            "sleeve_length": "Sleeve length", "neck": "Neck", "upper_arm": "Upper arm",
            "calf": "Calf", "torso_length": "Torso front (neck to waist)"}
    if learned_used:
        status_vals.setdefault("neck", "learned prior (photo too weak)")
    out = {}
    for k in meta:
        if k not in final_vals or final_vals[k] is None:
            continue
        pv, tv = photo_vals.get(k), prior_vals.get(k)
        out[k] = {"label": meta[k], "cm": round(float(final_vals[k]), 1),
                  "photo_cm": None if pv is None else round(float(pv), 1),
                  "prior_cm": None if tv is None else round(float(tv), 1),
                  "error_cm": (None if err_vals.get(k) is None else round(float(err_vals[k]), 1)),
                  "status": status_vals.get(k, "photo"), "group": GROUPS.get(k, "tops")}

    shape = classify_body_shape(sex, final_vals.get("chest"), final_vals.get("waist"), final_vals.get("hip"))
    if shape and not shape["certain"]:
        notes.append("Your body shape is not clear-cut from the photos (several shapes are plausible).")

    result = {"input": {"height_cm": height_cm, "weight_kg": weight_kg, "gender": sex, "bmi": round(bmi, 1)},
              "measurements": out, "values_cm": {k: v["cm"] for k, v in out.items()},
              "photo_values_cm": {k: round(float(v), 1) for k, v in photo_vals.items() if v is not None},
              "body_shape": shape, "prior_applied": bool(learned_used and prior_ok),
              "arms_clear_at_chest": m["arms_clear_at_chest"],
              "quality": {"front": af, "side": asd},
              "pose": {"front_yaw_deg": af["yaw_deg"], "torso_yaw_deg": af.get("torso_yaw_deg"),
                       "pelvis_yaw_deg": af.get("pelvis_yaw_deg"), "twist_deg": af.get("twist_deg"),
                       "side_deviation_deg": m["side_deviation_deg"],
                       "arm_abduction_deg": af["arm_abduction_deg"]},
              "analysis": {"outfit": outfit.get("garment"), "loose_lower": bool(outfit.get("loose_lower")),
                           "upper_outfit": upper.get("garment"), "loose_upper": bool(upper.get("loose_upper")),
                           "upper_excess_chest": upper.get("excess_chest"),
                           "upper_excess_waist": upper.get("excess_waist"),
                           "hand_on_hip": bool((diag.get("torso", {}).get("pose") or {}).get("any_hand_on_hip")),
                           "torso_gradient_frac": (diag.get("torso") or {}).get("grad_frac"),
                           "torso_filled_frac": (diag.get("torso") or {}).get("filled_frac"),
                           "chest_grid": diag.get("chest_grid"),
                           "site_methods": diag.get("site_methods"),
                           "thigh_reconstructed": bool(m.get("thigh_reconstructed"))},
              "model": ({"version": MODEL.get("version"), "trained_on": MODEL.get("trained_on"),
                         "n_people": MODEL.get("n_people")} if learned_used else {"version": "legacy-calibration"}),
              "warnings": warnings, "notes": notes,
              "disclaimer": "Estimates from two photos plus a model trained on tape-measured people "
                            "(leave-one-person-out error typically 2-5 cm per measurement). Measurements may vary "
                            "and can be noticeably less accurate if your clothes are loose or baggy rather than "
                            "close-fitting, or the camera was turned/low. Wear close-fitting clothes and use the "
                            "suggested sizes as a starting point."}
    if overlays:
        lines_f = [("shoulder", lv["shoulder"], False), (chest_label.lower(), lv["chest"], False), ("waist", lv["waist"], False),
                   ("hip", lv["hip"], False)]
        if lv.get("armpit") is not None:
            lines_f.insert(1, ("armpit", lv["armpit"], True))
        cg = m.get("chest_grid") or {}
        grid_spans = {}
        for key, label in (("chest", chest_label.lower()), ("underbust", "underbust")):
            g = cg.get(key) or {}
            if g.get("band"):
                grid_spans[label] = g
        result["overlays"] = {
            "person_front": normalized_person(fv), "person_side": normalized_person(sv),
            "edges_front": edge_picture_b64(fv), "edges_side": edge_picture_b64(sv),
            "lines_front": lines_picture(fv, lines_f, "FRONT", shoulder=(lv["shoulder"], cal["shoulder"]),
                                         torso_curves=m.get("torso_curves"), grid_spans=grid_spans),
            "lines_side": lines_picture(sv, [(chest_label.lower(), lv["chest"], False), ("waist", lv["waist"], False),
                                             ("hip", lv["hip"], False)], "SIDE"),
            "frontal_front": frontalised_front(fv, af.get("torso_yaw_deg") or 0.0, af.get("pelvis_yaw_deg") or 0.0)}
    return result
