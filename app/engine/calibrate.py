"""Per-site correction factors (+ back-width estimate).

Raw silhouette ellipses are biased. One multiplicative factor per site, fitted on people with known tape
measurements, removes the average bias. The CHEST has two factors: when the arms hang against the torso at chest
level the torso edge is hidden behind them (factor about 1.15); when the arms are clear of the torso the edge is visible
and only the ellipse bias remains (probably lower). With fewer than 3 people per group the two factors are kept equal,
because a split cannot be validated (it made the worst-case chest error worse on the 5-person test set).
`tools/calibrate_from_csv.py` refits everything from real people.
"""
import json
import numpy as np

SITES = ("chest", "underbust", "waist", "hip")


def raw_values(m):
    # raw (pre-yaw-correction) ellipses: better LOOCV predictors on the tape-measured
    # people than the corrected ones (see learned.build_features); factors refit accordingly
    r = {s: (m["sites"][s].get("ellipse_raw_cm") or m["sites"][s]["ellipse_circumference_cm"]) for s in SITES}
    r["shoulder"] = m["shoulder_width_cm"]
    r["arms_clear"] = bool(m.get("arms_clear_at_chest", False))
    return r


def fit_factors(raws, refs):
    """raws/refs: lists of dicts. median(ref/raw) per site; chest split by arms_clear."""
    k = {}
    for q in ("underbust", "waist", "hip", "shoulder"):
        k[q] = float(np.median([r[q] / w[q] for w, r in zip(raws, refs) if w.get(q) and r.get(q)]))
    touching = [r["chest"] / w["chest"] for w, r in zip(raws, refs) if r.get("chest") and not w.get("arms_clear")]
    clear = [r["chest"] / w["chest"] for w, r in zip(raws, refs) if r.get("chest") and w.get("arms_clear")]
    everything = touching + clear
    if len(clear) >= 3 and len(touching) >= 3:           # split only when each group can be validated
        k["chest_touching"], k["chest_clear"] = float(np.median(touching)), float(np.median(clear))
    else:
        k["chest_touching"] = k["chest_clear"] = float(np.median(everything))
    k["chest"] = k["chest_touching"]                      # kept for older callers
    k["back_from_shoulder"] = float(np.median([r["back"] / w["shoulder"] for w, r in zip(raws, refs)
                                               if w.get("shoulder") and r.get("back")]))
    return k


def apply_factors(raw, k):
    out = {q: raw[q] * k[q] for q in ("underbust", "waist", "hip", "shoulder")}
    chest_k = k.get("chest_clear", k["chest"]) if raw.get("arms_clear") else k.get("chest_touching", k["chest"])
    out["chest"] = raw["chest"] * chest_k
    out["back"] = raw["shoulder"] * k["back_from_shoulder"]
    return out


def save(k, path):
    json.dump(k, open(path, "w"), indent=2)


def load(path):
    return json.load(open(path))
