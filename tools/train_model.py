"""Train the FitSense measurement model from data/cleaned/features.csv.

    python tools/train_model.py

With 21 tape-measured people a deep network cannot be trained honestly, so the
model is per-measurement weighted RIDGE regression with model selection by
leave-one-person-out cross-validation (LOOCV) — every reported error is on a
person the fit never saw:

  prior : height + weight + BMI + gender          (no photo)
  photo : the raw photo reading (+ arms-clear)     (pure photo calibration)
  full  : photo + anthropometry + pose features    (learned pose/clothing correction)
  blend : inverse-variance blend of prior and photo predictions

The winner per measurement (lowest LOOCV MAE) is saved, with its LOOCV sigma, to
app/engine/learned_model.json; both sub-models are always saved so the website can
show photo / prior / final. Rows flagged in the audit enter with their row_weight
(_tbr-tainted rows count less). The full LOOCV table is written to
data/cleaned/training_report.md.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FEATS = ROOT / "data" / "cleaned" / "features.csv"
MODEL_OUT = ROOT / "app" / "engine" / "learned_model.json"
REPORT = ROOT / "data" / "cleaned" / "training_report.md"
LAMBDAS = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]

# target -> (tape column, photo feature, landmark feature, (width feature, depth feature) or None)
TARGETS = {
    "chest":         ("chest_cm", "photo_chest", "shoulder_lm_cm", ("width_chest", "depth_chest")),
    "underbust":     ("underbust_cm", "photo_underbust", "shoulder_lm_cm", ("width_underbust", "depth_underbust")),
    "waist":         ("waist_cm", "photo_waist", "hip_lm_cm", ("width_waist", "depth_waist")),
    "hip":           ("hip_cm", "photo_hip", "hip_lm_cm", ("width_hip", "depth_hip")),
    "shoulder_width": ("shoulder_width_cm", "shoulder_lm_cm", "hip_lm_cm", None),
    "neck":          ("neck_cm", "neck_raw_cm", None, None),
    "thigh":         ("thigh_cm", "thigh_raw_cm", None, None),
    "sleeve_length": ("sleeve_cm", "sleeve_raw_cm", None, None),
    "torso_front_length": ("torso_front_cm", "torsofront_raw_cm", None, None),
    "outseam":       ("outseam_cm", "outseam_raw_cm", None, None),
    "front_build_width": ("front_build_width_cm", "frontbuild_raw_cm", "shoulder_lm_cm", None),
}
PRIOR_FEATS = ["height_cm", "weight_kg", "bmi", "gender_f"]
POSE_FEATS = ["arms_clear", "front_yaw_deg", "arm_abduction_deg", "quality_front", "side_deviation_deg",
              "spine_tilt_deg", "torso_grad_frac", "torso_filled_frac", "hand_on_hip",
              "loose_lower", "thigh_reconstructed", "leg_ankle_ratio",
              # body angle (torso vs pelvis yaw, twist) + loose-top detection: the ridge
              # (chosen by LOOCV) decides how much these should discount a turned/loose photo
              "torso_yaw_deg", "pelvis_yaw_deg", "twist_deg",
              "loose_upper", "upper_excess_chest", "upper_excess_waist", "upper_sleeve_excess",
              "shoulder_drop_cm", "top_hem_below_hip"]


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def load():
    rows = list(csv.DictReader(open(FEATS, encoding="utf-8")))
    rows = [r for r in rows if not r.get("error")]
    data = {}
    for col in set().union(*[r.keys() for r in rows]):
        data[col] = np.array([fnum(r.get(col)) for r in rows], dtype=float)
    data["_ids"] = [r["person_id"] for r in rows]
    return data


def ridge_fit(X, y, w, lam):
    """Weighted ridge on standardized X, intercept unpenalised. Returns model dict."""
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Xs = (X - mu) / sd
    ybar = float(np.average(y, weights=w))
    Xw = Xs * np.sqrt(w)[:, None]
    yw = (y - ybar) * np.sqrt(w)
    beta = np.linalg.solve(Xw.T @ Xw + lam * np.eye(X.shape[1]), Xw.T @ yw)
    return {"mu": mu.tolist(), "sd": sd.tolist(), "beta": beta.tolist(), "intercept": ybar, "lam": lam}


def ridge_predict(model, X):
    Xs = (X - np.array(model["mu"])) / np.array(model["sd"])
    return model["intercept"] + Xs @ np.array(model["beta"])


def fit_predict_loocv(X, y, w, idx):
    """LOOCV predictions with lambda chosen by inner LOOCV on each training fold."""
    n = len(idx)
    preds = np.full(n, np.nan)
    for i in range(n):
        tr = [j for j in range(n) if j != i]
        best_lam, best_mae = LAMBDAS[0], np.inf
        for lam in LAMBDAS:
            inner = np.full(len(tr), np.nan)
            for k in range(len(tr)):
                itr = [t for t in tr if t != tr[k]]
                mdl = ridge_fit(X[idx[itr]], y[idx[itr]], w[idx[itr]], lam)
                inner[k] = ridge_predict(mdl, X[idx[[tr[k]]]])[0]
            mae = float(np.average(np.abs(inner - y[idx[tr]]), weights=w[idx[tr]]))
            if mae < best_mae:
                best_mae, best_lam = mae, lam
        mdl = ridge_fit(X[idx[tr]], y[idx[tr]], w[idx[tr]], best_lam)
        preds[i] = ridge_predict(mdl, X[idx[[i]]])[0]
    return preds


def eval_preds(pred, y, w):
    ok = np.isfinite(pred) & np.isfinite(y)
    mae = float(np.average(np.abs(pred[ok] - y[ok]), weights=w[ok]))
    rmse = float(np.sqrt(np.average((pred[ok] - y[ok]) ** 2, weights=w[ok])))
    return mae, rmse, int(ok.sum())


def submodel(data, feats, y, w, idx):
    """Final-fit model on all rows + its LOOCV predictions."""
    X = np.column_stack([data[f] for f in feats])
    # lambda by LOOCV on the full set (for the saved final fit)
    best_lam, best_mae = LAMBDAS[0], np.inf
    for lam in LAMBDAS:
        pr = np.full(len(idx), np.nan)
        for i in range(len(idx)):
            tr = [j for j in range(len(idx)) if j != i]
            mdl = ridge_fit(X[idx[tr]], y[idx[tr]], w[idx[tr]], lam)
            pr[i] = ridge_predict(mdl, X[idx[[i]]])[0]
        mae, _, _ = eval_preds(pr, y[idx], w[idx])
        if mae < best_mae:
            best_mae, best_lam = mae, lam
    final = ridge_fit(X[idx], y[idx], w[idx], best_lam)
    loocv = fit_predict_loocv(X, y, w, idx)
    mae, rmse, n = eval_preds(loocv, y[idx], w[idx])
    saved = {"features": feats, "mu": final["mu"], "sd": final["sd"], "beta": final["beta"],
             "intercept": final["intercept"], "lambda": final["lam"]}
    return saved, loocv, mae, rmse, n


def main():
    data = load()
    w = np.nan_to_num(data["row_weight"], nan=1.0)
    ids = data["_ids"]
    out_targets, report = {}, [
        "# Training report — leave-one-person-out cross-validation (21 people)", "",
        "Every error below is on a person the model never saw in that fold. "
        "`prior` uses height+weight+BMI+gender only (the learned replacement for the "
        "synthetic Excel table); `photo` is the raw silhouette reading calibrated; "
        "`full` adds pose features; `blend` inverse-variance blends prior+photo.", "",
        "| measurement | n | prior MAE | photo MAE | full MAE | blend MAE | chosen | chosen sigma | full2 MAE |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for target, (tape_col, photo_feat, lm_feat, wd_feats) in TARGETS.items():
        y = data[tape_col]
        idx = np.where(np.isfinite(y))[0]
        prior_feats = PRIOR_FEATS
        photo_feats = [photo_feat] + (["arms_clear"] if target in ("chest", "underbust", "waist", "hip") else [])
        full_feats = [photo_feat, "height_cm", "weight_kg", "gender_f"] + \
                     ([lm_feat] if lm_feat else []) + [f for f in POSE_FEATS if f != "quality_front" or True]
        # pose features only where they can matter; drop any that are constant in-sample
        # (or absent because features.csv predates them -- re-run extract_features.py)
        full_feats = [f for f in dict.fromkeys(full_feats)
                      if f in data and np.isfinite(data[f][idx]).any() and np.nanstd(data[f][idx]) > 1e-9]
        prior_m, prior_pr, prior_mae, prior_rmse, n = submodel(data, prior_feats, y, w, idx)
        photo_idx = idx[np.isfinite(data[photo_feat][idx])]
        photo_m, photo_pr_full, photo_mae, photo_rmse, _ = submodel(data, photo_feats, y, w, photo_idx)
        photo_pr = np.full(len(idx), np.nan)
        pos = {row: k for k, row in enumerate(idx)}
        for j, row in enumerate(photo_idx):
            photo_pr[pos[row]] = photo_pr_full[j]
        full_m, full_pr_full, full_mae, full_rmse, _ = submodel(data, full_feats, y, w, photo_idx)
        full_pr = np.full(len(idx), np.nan)
        for j, row in enumerate(photo_idx):
            full_pr[pos[row]] = full_pr_full[j]
        # blend of prior + photo with LOOCV sigmas
        sp, sq = max(prior_rmse, 0.5), max(photo_rmse, 0.5)
        blend_pr = (prior_pr / sp ** 2 + photo_pr / sq ** 2) / (1 / sp ** 2 + 1 / sq ** 2)
        blend_mae, blend_rmse, _ = eval_preds(blend_pr, y[idx], w[idx])
        # full2: width and depth as SEPARATE features (the ellipse forces a bad,
        # arm-contaminated depth in with weight 1; ridge can learn to down-weight it)
        full2_m, full2_mae, full2_rmse = None, np.inf, np.inf
        cands = {"prior": (prior_mae, prior_rmse), "photo": (photo_mae, photo_rmse),
                 "full": (full_mae, full_rmse), "blend": (blend_mae, blend_rmse)}
        if wd_feats:
            f2_feats = [wd_feats[0], wd_feats[1]] + ([lm_feat] if lm_feat else []) + \
                       ["height_cm", "weight_kg", "gender_f"]
            # damped per-region yaw-corrected width/depth as extra candidates (only
            # when extract_features.py has produced them): LOOCV picks whether the
            # turned-photo correction earns its place, per measurement
            for base in wd_feats:
                yc = f"{base}_yawcorr"
                if yc in data and np.isfinite(data[yc]).any():
                    f2_feats.append(yc)
            f2_idx = idx[np.all(np.isfinite(np.column_stack([data[f][idx] for f in f2_feats])), axis=1)]
            full2_m, f2_pr_full, full2_mae, full2_rmse, _ = submodel(data, f2_feats, y, w, f2_idx)
            f2_pr = np.full(len(idx), np.nan)
            for j, row in enumerate(f2_idx):
                f2_pr[pos[row]] = f2_pr_full[j]
            sp2 = max(full2_rmse, 0.5)
            blend2_pr = (prior_pr / max(prior_rmse, 0.5) ** 2 + f2_pr / sp2 ** 2) / \
                        (1 / max(prior_rmse, 0.5) ** 2 + 1 / sp2 ** 2)
            blend2_mae, blend2_rmse, _ = eval_preds(blend2_pr, y[idx], w[idx])
            cands["full2"] = (full2_mae, full2_rmse)
            cands["blend2"] = (blend2_mae, blend2_rmse)
        chosen = min(cands, key=lambda k: cands[k][0])
        sigma = cands[chosen][1]
        out_targets[target] = {
            "tape_column": tape_col, "photo_feature": photo_feat, "chosen": chosen,
            "sigma_cm": round(float(sigma), 2),
            "loocv_mae_cm": {k: round(v[0], 2) for k, v in cands.items()},
            "loocv_rmse_cm": {k: round(v[1], 2) for k, v in cands.items()},
            "prior": prior_m, "photo": photo_m, "full": full_m, "full2": full2_m,
            "n_training": int(n),
        }
        extra = f" full2={full2_mae:.2f}" if wd_feats else ""
        report.append(f"| {target} | {n} | {prior_mae:.2f} | {photo_mae:.2f} | {full_mae:.2f} | "
                      f"{blend_mae:.2f} | **{chosen}** | {sigma:.2f} |{extra} |")
        print(f"{target:20s} n={n} prior={prior_mae:.2f} photo={photo_mae:.2f} full={full_mae:.2f}{extra} "
              f"blend={blend_mae:.2f} -> {chosen}", flush=True)

    # inseam/outseam relationship (no inseam tape labels exist): fixed anatomical
    # ratio, the same value previously derived offline and baked into the model file
    inseam_ratio = 0.782

    model = {
        "version": "fitsense-learned-v1",
        "trained_on": f"{len(ids)} tape-measured people (data/cleaned/features.csv), weighted ridge, LOOCV-selected",
        "n_people": len(ids), "person_ids": ids,
        "targets": out_targets,
        "inseam_to_outseam_ratio": round(inseam_ratio, 3),
        "note": "Errors are LOOCV on 21 people from one dataset (home photos, arms mostly down). "
                "Re-run tools/extract_features.py + tools/train_model.py as more people are collected.",
    }
    MODEL_OUT.write_text(json.dumps(model, indent=2), encoding="utf-8")
    report += ["", f"Inseam/outseam ratio (fixed): {inseam_ratio:.3f} "
                     "(no inseam tape labels exist in the dataset; inseam stays a derived estimate).", "",
               "Caution: n=21, one source, mostly arms-down home photos, several `_tbr` rows. "
               "These LOOCV numbers are the honest expectation for similar photos, not a guarantee "
               "for studio A-pose photos (see docs/SENIOR_AUDIT_AND_TRAINING.md)."]
    REPORT.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"wrote {MODEL_OUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
