"""Pose/outfit-aware torso and leg reconstruction (gradient-guided, curve-filled).

Why this exists: the silhouette alone cannot tell where the torso ends and a hanging
arm begins, and a hand on the hip covers the waist/hip edge outright. This module builds,
*per measurement region and only after the shoulder reading (landmarks) is taken*, a
reconstructed torso mask curve L(y)/R(y) (front) and front/back depth curve (side) by
choosing per row between three edge sources, in confidence order:

  1. ``gap``     - a background gap separates arm from torso: the silhouette edge is exact.
  2. ``grad``    - the strongest vertical gradient wall near the expected torso edge
                   (the arm|shirt interface; user's pick_torso_wall, see gradients.py).
  3. ``mirror``  - the arm's inner edge mirrored about its centre line (old fallback).

Rows whose arm occludes the torso (bent forearm / hand-on-hip, or an arm carried in
front of the torso in landmark depth z) are marked low-confidence and *filled from the
curve* of reliable rows above/below - no gaps are left, and the back/front depth and the
opposite side keep their own readings (removing an arm never deletes the torso).

The lower body is classified first (shorts / trousers / leggings / skirt-dress, fitted vs
loose) from the leg-width profile, hem gradient lines and the centre gap; loose straight
trousers (the hip->ankle "triangle") are replaced by a body-shaped leg template anchored
on whatever skin is actually visible (below a shorts/skirt hem) or on the hip landmarks.

No monocular depth network is used (none is available offline, and it would show the
clothing surface anyway). "Depth" evidence here is real: the side photo's front-to-back
profile, plus MediaPipe landmark z for arm-in-front-of-torso occlusion.
"""
import math

import numpy as np

from .gradients import (CHEST_LEVEL_FRAC, UNDERBUST_LEVEL_FRAC, find_gradient_wall)
from .vision import (L_ANK, L_EL, L_HIP, L_KNEE, L_SH, L_WR, NOSE, R_ANK, R_EL,
                     R_HIP, R_KNEE, R_SH, R_WR)


# ---------------------------------------------------------------- helpers
def segments(row):
    d = np.diff(np.concatenate([[0], (row > 0).astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def lm(v, i):
    return v.lm[i][:2]


def shoulder_hip_y(v):
    sy = (v.lm[L_SH][1] + v.lm[R_SH][1]) / 2
    hy = (v.lm[L_HIP][1] + v.lm[R_HIP][1]) / 2
    return sy, hy


def torso_center_x(v, y):
    sy, hy = shoulder_hip_y(v)
    cx0 = (v.lm[L_SH][0] + v.lm[R_SH][0]) / 2
    cx1 = (v.lm[L_HIP][0] + v.lm[R_HIP][0]) / 2
    t = min(1.0, max(0.0, (y - sy) / max(1.0, hy - sy)))
    return cx0 + t * (cx1 - cx0)


def arm_center_x(v, side, y):
    sh, el, wr = ((L_SH, L_EL, L_WR) if side == "L" else (R_SH, R_EL, R_WR))
    pts = [lm(v, sh), lm(v, el), lm(v, wr)]
    for a, b in zip(pts[:-1], pts[1:]):
        lo, hi = sorted((a[1], b[1]))
        if lo <= y <= hi and hi > lo:
            t = (y - a[1]) / (b[1] - a[1])
            return a[0] + t * (b[0] - a[0])
    return pts[-1][0] if y > pts[-1][1] else pts[0][0]


def _angle_deg(at, p, q):
    a, b = p - at, q - at
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        return 180.0
    return float(np.degrees(np.arccos(np.clip(a @ b / (na * nb), -1, 1))))


def _median_smooth(vals, win):
    if win < 3 or len(vals) < 3:
        return vals.copy()
    win = int(win) | 1                     # odd
    pad = win // 2
    p = np.pad(vals, pad, mode="edge")
    return np.array([np.median(p[i:i + win]) for i in range(len(vals))])


def _box_smooth(vals, win=5):
    if win < 2 or len(vals) < 3:
        return vals.copy()
    k = np.ones(win) / win
    return np.convolve(np.pad(vals, win // 2, mode="edge"), k, mode="valid")[:len(vals)]


def robust_curve(ys, vals, conf, reliable_conf=0.70, smooth_win=None, soft_weight=0.0, soft_conf=0.45):
    """Fill low-confidence rows from the curve of reliable rows (no gaps left).

    Interpolates reliable points only, median+box smooths, then measured rows keep a
    blend of measurement and curve (denoising without flattening real shape). Rows with
    ``soft_weight`` (the mirror estimate, conf~0.5) keep a partial weight of their own
    smoothed measurement: biased, but their *shape* (e.g. hips widening below the waist)
    is information the reliable-only interpolation would erase."""
    ys = np.asarray(ys, float); vals = np.asarray(vals, float); conf = np.asarray(conf, float)
    if len(ys) == 0:
        return vals.copy()
    if smooth_win is None:
        smooth_win = max(5, int(round(0.06 * (ys[-1] - ys[0]) / max(1.0, np.median(np.diff(ys)) if len(ys) > 1 else 1))))
    rel = conf >= reliable_conf
    if rel.sum() >= 2:
        base = np.interp(ys, ys[rel], vals[rel])
    else:
        base = vals.copy()
    sm = _box_smooth(_median_smooth(base, smooth_win), 5)
    out = np.where(rel, 0.65 * sm + 0.35 * vals, sm)
    if soft_weight > 0:
        soft = (~rel) & (conf >= soft_conf)
        if soft.any():
            vals_sm = _box_smooth(_median_smooth(vals, smooth_win), 5)
            out = np.where(soft, (1.0 - soft_weight) * sm + soft_weight * vals_sm, out)
    return out


def _interp_at(ys, vals, y):
    if len(ys) == 0:
        return None
    return float(np.interp(y, ys, vals))


# ---------------------------------------------------------------- arm pose / occlusion
def arm_pose_analysis(v):
    """Per-arm pose flags from landmarks (+ depth z). MediaPipe z: negative = nearer camera."""
    sy, hy = shoulder_hip_y(v)
    span = float(np.linalg.norm(lm(v, L_SH) - lm(v, R_SH))) or 1.0
    hip_z = float(np.mean([v.lm[L_HIP][2], v.lm[R_HIP][2]])) if v.lm.shape[1] > 2 else 0.0
    out = {}
    # image-left arm is whichever shoulder has smaller x (person may face either way in file)
    sides = [("L", L_SH, L_EL, L_WR, L_HIP), ("R", R_SH, R_EL, R_WR, R_HIP)]
    img_left = min(sides, key=lambda s: lm(v, s[1])[0])
    for name, sh, el, wr, hip in sides:
        flex = _angle_deg(lm(v, el), lm(v, sh), lm(v, wr))
        wrist_hip = float(np.linalg.norm(lm(v, wr)[:2] - lm(v, hip)[:2]))
        elbow_forward = hip_z - float(v.lm[el][2]) if v.lm.shape[1] > 2 else 0.0
        out[name] = {
            "image_side": "left" if (name, sh, el, wr, hip) is img_left or sh is img_left[1] else "right",
            "flexion_deg": round(flex, 1),
            "wrist_hip_dist_span": round(wrist_hip / span, 3),
            "elbow_forward_span": round(elbow_forward / span, 3),
            # bent forearm bringing the hand back to the hip: classic hand-on-hip occlusion
            "hand_on_hip": bool(flex < 125.0 and wrist_hip < 0.85 * span),
            "forearm_folded": bool(flex < 125.0),
        }
    out["any_hand_on_hip"] = bool(out["L"]["hand_on_hip"] or out["R"]["hand_on_hip"])
    return out


def _arm_occludes_row(v, side_name, y, pose):
    """True when this arm's forearm/hand covers the torso edge at row y."""
    p = pose[side_name]
    sh, el, wr = ((L_SH, L_EL, L_WR) if side_name == "L" else (R_SH, R_EL, R_WR))
    ey, wy = float(lm(v, el)[1]), float(lm(v, wr)[1])
    if p["forearm_folded"] and min(ey, wy) - 2 <= y <= max(ey, wy) + 2:
        return True
    # arm carried well in front of the torso plane (landmark depth): silhouette there is arm, not torso
    if p["elbow_forward_span"] > 0.22 and lm(v, sh)[1] <= y <= ey:
        return True
    return False


# ---------------------------------------------------------------- front torso reconstruction
def reconstruct_torso_front(v, fields):
    """Reconstructed left/right torso edge curves from shoulder line to below the hips.

    Returns dict(ys, left, right, conf_left, conf_right, method_left, method_right, diag).
    Method per row/side: 'gap' | 'grad' | 'mirror' | 'filled' (curve-filled)."""
    sy, hy = shoulder_hip_y(v)
    torso_h = max(1.0, hy - sy)
    ys = np.arange(int(sy + 0.04 * torso_h), int(hy + 0.20 * torso_h), 2)
    pose = arm_pose_analysis(v)
    sh_l, sh_r = sorted([L_SH, R_SH], key=lambda i: lm(v, i)[0])
    hip_l, hip_r = sorted([L_HIP, R_HIP], key=lambda i: lm(v, i)[0])
    span = max(1.0, abs(lm(v, sh_r)[0] - lm(v, sh_l)[0]))
    side_of_shoulder = {sh_l: ("L" if pose["L"]["image_side"] == "left" else "R"),
                        sh_r: ("R" if sh_l == L_SH or pose["R"]["image_side"] == "left" else "L")}
    # map image side -> anatomical arm key for occlusion lookups
    arm_key_for_image = {}
    for key in ("L", "R"):
        arm_key_for_image[pose[key]["image_side"]] = key

    L0, R0, confL, confR = [], [], [], []
    methL, methR = [], []
    for y in ys:
        segs = segments(v.mask[int(y)])
        cx = torso_center_x(v, y)
        t = min(1.0, max(0.0, (y - sy) / torso_h))
        joint_l = lm(v, sh_l)[0] + t * (lm(v, hip_l)[0] - lm(v, sh_l)[0])
        joint_r = lm(v, sh_r)[0] + t * (lm(v, hip_r)[0] - lm(v, sh_r)[0])
        if not segs:
            L0.append(cx - 0.3 * span); R0.append(cx + 0.3 * span); confL.append(0.0); confR.append(0.0)
            methL.append("filled"); methR.append("filled"); continue
        cl, cr = min(segs, key=lambda s: 0 if s[0] <= cx <= s[1] else min(abs(s[0] - cx), abs(s[1] - cx)))
        out_l, out_r = segs[0][0], segs[-1][1]
        vals = {}
        for img_side, (seg_edge, outer, joint, is_left) in {
            "left": (cl, out_l, joint_l, True), "right": (cr, out_r, joint_r, False)}.items():
            sgn = -1.0 if is_left else 1.0
            cen = cl if is_left else cr
            o = out_l if is_left else out_r
            gap = (cen > o + 2) if is_left else (cen < o - 2)
            arm_key = arm_key_for_image[img_side]
            ac = arm_center_x(v, arm_key, y)
            mirror = float(np.clip(2 * ac - o, min(o, cx), max(o, cx))) if not gap else float(cen)
            if is_left:
                mirror = float(max(o, min(mirror, cx - 1)))
            else:
                mirror = float(min(o, max(mirror, cx + 1)))
            occ = (not gap) and _arm_occludes_row(v, arm_key, y, pose)
            edge, conf, meth = mirror, 0.50, "mirror"
            if gap:
                edge, conf, meth = float(cen), 1.0, "gap"
            elif not occ:
                # User's window (centre offset ~0.25..0.60*span, clamped near the
                # shoulder->hip joint line), intersected with a band around the mirror
                # estimate. The mirror estimate is biased *medially* (the shoulder joint
                # sits inside the arm's centre line), so the true arm|torso gradient wall
                # must lie lateral to it - a strong edge medial to the mirror is a sleeve
                # hem or fold, not the torso wall, and is rejected.
                if is_left:
                    x0 = max(out_l + 3, int(cx - 0.66 * span), int(joint - 0.16 * span), int(mirror - 0.17 * span))
                    x1 = min(int(cx - 3), int(cx - 0.18 * span), int(joint + 0.16 * span), int(mirror + 0.03 * span))
                else:
                    x0 = max(int(cx + 3), int(cx + 0.18 * span), int(joint - 0.16 * span), int(mirror - 0.03 * span))
                    x1 = min(out_r - 3, int(cx + 0.66 * span), int(joint + 0.16 * span), int(mirror + 0.17 * span))
                gx_wall, score = find_gradient_wall(fields, y, x0, x1)
                if gx_wall is not None and score >= 55.0:
                    edge, conf, meth = float(gx_wall), 0.85, "grad"
                elif gx_wall is not None and score >= 38.0 and abs(gx_wall - mirror) <= 0.08 * span:
                    edge, conf, meth = float(gx_wall), 0.72, "grad"
            if occ:
                conf = min(conf, 0.25)
                meth = "filled"
            vals[img_side] = (edge, conf, meth)
        L0.append(vals["left"][0]); R0.append(vals["right"][0])
        confL.append(vals["left"][1]); confR.append(vals["right"][1])
        methL.append(vals["left"][2]); methR.append(vals["right"][2])

    # Symmetry fill: where one side is reliably read (gap/grad) and the other is occluded
    # (hand on hip, sleeve merged with the shirt...), the torso is near-symmetric about
    # its centre line, so mirror the reliable half-width across. This anchors the curve
    # interpolation instead of leaving the occluded side to drift to mirror extremes.
    L0 = np.array(L0, float); R0 = np.array(R0, float)
    confL = np.array(confL, float); confR = np.array(confR, float)
    for i, y in enumerate(ys):
        cx = torso_center_x(v, y)
        if confL[i] >= 0.72 and confR[i] <= 0.30:
            R0[i] = 2 * cx - L0[i]; confR[i] = 0.65; methR[i] = "filled"
        elif confR[i] >= 0.72 and confL[i] <= 0.30:
            L0[i] = 2 * cx - R0[i]; confL[i] = 0.65; methL[i] = "filled"
    left = robust_curve(ys, L0, confL, reliable_conf=0.60, soft_weight=0.45)
    right = robust_curve(ys, R0, confR, reliable_conf=0.60, soft_weight=0.45)
    # torso centre sanity: edges must straddle the landmark centre line
    for i, y in enumerate(ys):
        cx = torso_center_x(v, y)
        left[i] = min(left[i], cx - 2); right[i] = max(right[i], cx + 2)
    methL = ["filled" if c < 0.70 and m == "mirror" else m for c, m in zip(confL, methL)]
    methR = ["filled" if c < 0.70 and m == "mirror" else m for c, m in zip(confR, methR)]
    diag = {
        "pose": {k: pose[k] for k in ("L", "R", "any_hand_on_hip")},
        "grad_frac": round(float(np.mean([m == "grad" for m in methL + methR])), 3),
        "gap_frac": round(float(np.mean([m == "gap" for m in methL + methR])), 3),
        "filled_frac": round(float(np.mean([m in ("filled", "mirror") for m in methL + methR])), 3),
        "shoulder_span_px": round(float(span), 1),
    }
    return {"ys": ys, "left": left, "right": right,
            "conf_left": np.array(confL), "conf_right": np.array(confR),
            "method_left": methL, "method_right": methR, "diag": diag}


def torso_width_at(torso, y):
    return _interp_at(torso["ys"], torso["right"] - torso["left"], y)


def torso_edges_at(torso, y):
    l = _interp_at(torso["ys"], torso["left"], y); r = _interp_at(torso["ys"], torso["right"], y)
    return (l, r) if l is not None else None


def torso_method_at(torso, y):
    i = int(np.argmin(np.abs(torso["ys"] - y)))
    return torso["method_left"][i], torso["method_right"][i]


# ---------------------------------------------------------------- side depth reconstruction
def reconstruct_side_depth(v, fields):
    """Front-to-back depth curve (side photo). Gradient inner edges trim a hanging arm
    that protrudes in front of / behind the torso (user's side-chest code); low-confidence
    rows are curve-filled. Also returns raw leg segment widths below the hip for thigh."""
    sy, hy = shoulder_hip_y(v)
    ank_y = float(np.mean([lm(v, L_ANK)[1], lm(v, R_ANK)[1]]))
    knees_y = float(np.mean([lm(v, L_KNEE)[1], lm(v, R_KNEE)[1]]))
    ys = np.arange(int(sy), int(knees_y + 0.05 * (ank_y - sy)), 2)
    facing_right = lm(v, NOSE)[0] >= (lm(v, L_SH)[0] + lm(v, R_SH)[0]) / 2
    dep, conf, meth = [], [], []
    for y in ys:
        segs = segments(v.mask[int(y)])
        if not segs:
            dep.append(0.0); conf.append(0.0); meth.append("filled"); continue
        if y <= hy + 0.06 * (hy - sy):      # torso: segment nearest the torso axis
            cx = torso_center_x(v, y)
            lo, hi = min(segs, key=lambda s: 0 if s[0] <= cx <= s[1] else min(abs(s[0] - cx), abs(s[1] - cx)))
            w = hi - lo
            edge_lo, edge_hi, c, m = float(lo), float(hi), 0.55, "silhouette"
            if w > 10:
                # User's side rule, back edge only: a hanging arm protruding behind the
                # back is trimmed at the strong inner gradient just inside the silhouette
                # back. The front is NOT trimmed: a hanging arm overlaps the mid-depth of
                # the torso in profile, so an inner front gradient is the arm's own front
                # edge inside the torso - trimming to it would shrink the true depth.
                if facing_right:   # back = left edge
                    gx_b, gs_b = find_gradient_wall(fields, y, int(lo + 0.025 * w), int(lo + 0.115 * w))
                    if gx_b is not None and gs_b >= 55.0:
                        edge_lo, c, m = float(gx_b), 0.85, "grad_back"
                else:              # back = right edge
                    gx_b, gs_b = find_gradient_wall(fields, y, int(hi - 0.115 * w), int(hi - 0.025 * w))
                    if gx_b is not None and gs_b >= 55.0:
                        edge_hi, c, m = float(gx_b), 0.85, "grad_back"
            dep.append(edge_hi - edge_lo); conf.append(c); meth.append(m)
        else:                               # legs in profile: segment containing the leg centre line
            clx = (lm(v, L_HIP)[0] + lm(v, R_HIP)[0]) / 2 + (y - hy) / max(1.0, ank_y - hy) * \
                  (((lm(v, L_ANK)[0] + lm(v, R_ANK)[0]) / 2) - (lm(v, L_HIP)[0] + lm(v, R_HIP)[0]) / 2)
            lo, hi = min(segs, key=lambda s: 0 if s[0] <= clx <= s[1] else min(abs(s[0] - clx), abs(s[1] - clx)))
            dep.append(float(hi - lo)); conf.append(0.6); meth.append("silhouette")
    dep = np.array(dep, float); conf = np.array(conf, float)
    torso_rows = ys <= hy + 0.06 * (hy - sy)
    if torso_rows.sum() > 4:
        dep[torso_rows] = robust_curve(ys[torso_rows], dep[torso_rows], conf[torso_rows],
                                       reliable_conf=0.50)
    diag = {"grad_frac": round(float(np.mean([m == "grad_back" for m in meth])) if meth else 0.0, 3),
            "facing_right": bool(facing_right)}
    return {"ys": ys, "depth": dep, "conf": conf, "method": meth, "diag": diag}


def side_depth_at(sdepth, y):
    return _interp_at(sdepth["ys"], sdepth["depth"], y)


# ---------------------------------------------------------------- lower body / outfit
# Per-leg width template as a fraction of the top-thigh width, hip->ankle fractions.
# (knee dip, calf bulge, ankle taper - the body-shaped leg the user asked to draw.)
LEG_TEMPLATE_T = np.array([0.0, 0.12, 0.25, 0.38, 0.50, 0.65, 0.80, 0.92, 1.0])
LEG_TEMPLATE_W = np.array([1.00, 0.97, 0.80, 0.73, 0.80, 0.75, 0.64, 0.54, 0.48])


def _leg_center_x(v, side, y):
    hip, knee, ank = ((L_HIP, L_KNEE, L_ANK) if side == "L" else (R_HIP, R_KNEE, R_ANK))
    pts = [lm(v, hip), lm(v, knee), lm(v, ank)]
    for a, b in zip(pts[:-1], pts[1:]):
        if min(a[1], b[1]) <= y <= max(a[1], b[1]) and abs(b[1] - a[1]) > 1e-6:
            t = (y - a[1]) / (b[1] - a[1])
            return a[0] + t * (b[0] - a[0])
    return pts[-1][0] if y > pts[-1][1] else pts[0][0]


def analyse_lower_body(v, fields):
    """Classify the lower garment and reconstruct body-shaped leg widths.

    Returns dict with garment class, loose flag, hem row, observed/reconstructed per-leg
    width curves (px), reconstructed thigh width (cm), and template diagnostics."""
    sy, hy = shoulder_hip_y(v)
    knee_y = float(np.mean([lm(v, L_KNEE)[1], lm(v, R_KNEE)[1]]))
    ank_y = float(np.mean([lm(v, L_ANK)[1], lm(v, R_ANK)[1]]))
    leg_len = max(1.0, ank_y - hy)
    ys = np.arange(int(hy), int(ank_y) + 1, 3)
    hip_lm_w = float(np.linalg.norm(lm(v, L_HIP) - lm(v, R_HIP)))
    img_left_key = "L" if lm(v, L_HIP)[0] < lm(v, R_HIP)[0] else "R"
    obs_l, obs_r, gap, total_w = [], [], [], []
    for y in ys:
        segs = segments(v.mask[int(y)])
        cx = torso_center_x(v, y) if y <= hy else (lm(v, L_HIP)[0] + lm(v, R_HIP)[0]) / 2
        if not segs:
            obs_l.append(0.0); obs_r.append(0.0); gap.append(False); total_w.append(0.0); continue
        total_w.append(float(segs[-1][1] - segs[0][0]))
        widths = {}
        for key in ("L", "R"):
            lx = _leg_center_x(v, key, y)
            seg = next((s for s in segs if s[0] <= lx <= s[1]), None)
            if seg is None:
                seg = min(segs, key=lambda s: min(abs(s[0] - lx), abs(s[1] - lx)))
            widths[key] = seg
        seg_l, seg_r = widths[img_left_key], widths["R" if img_left_key == "L" else "L"]
        if seg_l == seg_r:                  # legs touching / inside one garment block: split at centre
            mid = (seg_l[0] + seg_l[1]) / 2 if img_left_key == "L" else cx
            lw = max(0.0, cx - seg_l[0]); rw = max(0.0, seg_l[1] - cx)
            obs_l.append(lw); obs_r.append(rw); gap.append(False)
        else:
            obs_l.append(float(seg_l[1] - seg_l[0])); obs_r.append(float(seg_r[1] - seg_r[0]))
            gap.append(bool(seg_r[0] - seg_l[1] > 3))
    obs = (np.array(obs_l) + np.array(obs_r)) / 2.0
    obs_sm = _median_smooth(obs, 5)
    total_sm = _median_smooth(np.array(total_w, float), 5)
    t = (ys - hy) / leg_len
    template = np.interp(t, LEG_TEMPLATE_T, LEG_TEMPLATE_W)

    # centre gap start (legs first separate) - crotch proxy, and whether it happens above the knee
    gap_idx = [i for i, g in enumerate(gap) if g]
    gap_start_y = float(ys[gap_idx[0]]) if gap_idx else None

    # hem: strongest total-width drop between hip and knee (over a +-3% of leg window),
    # corroborated by a horizontal-gradient line at the same row. Total width (not per-leg)
    # is used so a hem still registers when the legs touch each other.
    gy_row = np.zeros(len(ys))
    if fields is not None:
        gy = fields["gy"]
        for i, y in enumerate(ys):
            rowm = v.mask[int(y)] > 0
            gy_row[i] = float(np.mean(gy[int(y), rowm])) if rowm.any() else 0.0
    hem_y, hem_strength = None, 0.0
    k = max(2, int(round(0.03 * leg_len / 3.0)))
    cand = [i for i in range(k, len(ys) - k) if hy + 0.15 * leg_len <= ys[i] <= knee_y + 0.02 * leg_len]
    if cand:
        drops = {i: (total_sm[i - k] - total_sm[i + k]) / max(1.0, total_sm[i - k]) for i in cand}
        bi = max(drops, key=drops.get)
        gy_peak = float(np.percentile(gy_row[cand], 90)) if cand else 0.0
        gy_near = float(np.max(gy_row[max(0, bi - 1):bi + 2])) if len(gy_row) else 0.0
        if drops[bi] > 0.12 and (gy_near >= 0.75 * gy_peak or drops[bi] > 0.25):
            hem_y, hem_strength = float(ys[bi]), float(drops[bi])
        elif cand:
            # shorts often barely narrow at the hem (already two legs): the hem line
            # itself - a strong horizontal gradient across the legs - is the signal
            gi = max(cand, key=lambda i: gy_row[i])
            gy_med = float(np.median(gy_row[cand])) if cand else 0.0
            if gy_row[gi] > max(60.0, 2.2 * gy_med) and drops.get(gi, 0.0) > 0.04:
                hem_y, hem_strength = float(ys[gi]), float(drops.get(gi, 0.0))

    def width_at_frac(f):
        return _interp_at(ys, obs_sm, hy + f * leg_len) or 0.0

    w_thigh_top = width_at_frac(0.06)
    w_ankle = width_at_frac(0.92)
    ankle_ratio = (w_ankle / w_thigh_top) if w_thigh_top > 0 else 0.0
    # triangle (cone) check: mid-leg width vs the straight hip->ankle interpolation,
    # and excess over the body-shaped template scaled to the observed thigh width
    w_mid = width_at_frac(0.50)
    cone_mid = 0.5 * (w_thigh_top + w_ankle)
    triangle_index = (w_mid / cone_mid) if cone_mid > 0 else 0.0
    templ_excess = []
    for f in (0.35, 0.55, 0.75, 0.92):
        exp_w = w_thigh_top * float(np.interp(f, LEG_TEMPLATE_T, LEG_TEMPLATE_W)) / \
            float(np.interp(0.06, LEG_TEMPLATE_T, LEG_TEMPLATE_W))
        if exp_w > 0:
            templ_excess.append(width_at_frac(f) / exp_w - 1.0)
    template_excess = float(np.median(templ_excess)) if templ_excess else 0.0

    reaches_ankle = bool(obs_sm[-3:].size and np.median(obs_sm[-3:]) > 0.25 * max(1.0, w_thigh_top))
    # skirt/dress: one filled block above the hem (no centre gap above it) that is much
    # wider than the two legs it reveals below - unlike shorts, whose two legs already
    # separate above their hem. (Legs touching inside leggings also show no gap, but
    # they taper to the ankle with no hem, so they never reach this branch.)
    skirt_like = False
    if hem_y is not None:
        w_above = _interp_at(ys, total_sm, hem_y - 0.03 * leg_len) or 0.0
        w_below = _interp_at(ys, total_sm, hem_y + 0.10 * leg_len) or 0.0
        gap_above_hem = gap_start_y is not None and gap_start_y < hem_y - 0.02 * leg_len
        skirt_like = bool(not gap_above_hem and w_below > 0 and w_above > 1.25 * w_below)
    if skirt_like:
        garment = "skirt_or_dress_or_long_top"
    elif hem_y is not None and hem_y < knee_y + 0.03 * leg_len:
        garment = "shorts"
    elif reaches_ankle:
        garment = "trousers_or_leggings"
    elif gap_start_y is None or gap_start_y > knee_y:
        garment = "skirt_or_dress_or_long_top"
    else:
        garment = "trousers_or_leggings"
    loose_score = (ankle_ratio - 0.62) * 2.0 + template_excess + max(0.0, triangle_index - 0.85)
    loose_lower = bool(garment == "trousers_or_leggings" and ankle_ratio > 0.68 and loose_score > 0.25)

    # --- reconstruct body-shaped leg widths -------------------------------------
    if hem_y is not None and garment in ("shorts", "skirt_or_dress_or_long_top"):
        # skin below the hem shows the real leg: anchor the template there
        skin = (ys > hem_y + 0.02 * leg_len) & (t > 0.30) & (t < 0.92) & (obs_sm > 0)
        scale = float(np.median(obs_sm[skin] / template[skin])) if skin.sum() >= 3 else 0.0
        recon = template * scale if scale > 0 else obs_sm.copy()
        recon_src = "skin_below_hem_template"
    elif loose_lower:
        # Straight loose trousers: fabric width is roughly constant thigh->ankle, so the
        # observed top-thigh width (where fabric still hugs from the hip) anchors the
        # body-shaped template; below that the template draws the leg the fabric hides.
        # (The hip landmarks were tried as anchor and rejected: MediaPipe places them
        # unreliably under baggy trousers - person 13 reads 13 cm where ~20 cm are expected.)
        scale = w_thigh_top / max(1e-6, float(np.interp(0.06, LEG_TEMPLATE_T, LEG_TEMPLATE_W)))
        recon = template * scale
        recon_src = "loose_trouser_template"
    else:
        recon = obs_sm.copy(); recon_src = "observed"
    # Anatomical thigh level for every outfit (~22% hip->ankle, where the tape sits).
    # The old silhouette-crotch level put the reading at the shin whenever the legs
    # touched (leggings/trousers) because the centre gap only opens far below the thigh.
    thigh_y = hy + 0.22 * leg_len
    thigh_w_obs_cm = (_interp_at(ys, obs_sm, thigh_y) or 0.0) * v.cm_per_px
    w_recon_thigh = (_interp_at(ys, recon, thigh_y) or 0.0) * v.cm_per_px
    if recon_src == "loose_trouser_template":
        # Straight loose fabric still partly follows the leg at this level, so blend
        # the fabric width with the body-shaped template drawn from the top width.
        thigh_w_recon_cm = 0.5 * (thigh_w_obs_cm + w_recon_thigh)
    elif recon_src == "skin_below_hem_template" and (hem_y is None or thigh_y <= hem_y + 0.02 * leg_len):
        thigh_w_recon_cm = w_recon_thigh      # level still under the garment: template leg
    else:
        thigh_w_recon_cm = thigh_w_obs_cm     # skin / fitted fabric visible here: read directly
    return {
        "garment": garment, "loose_lower": loose_lower,
        "hem_y": hem_y, "hem_strength": round(hem_strength, 3),
        "gap_start_y": gap_start_y, "reaches_ankle": reaches_ankle,
        "ankle_ratio": round(float(ankle_ratio), 3),
        "triangle_index": round(float(triangle_index), 3),
        "template_excess": round(float(template_excess), 3),
        "recon_source": recon_src,
        "ys": ys, "width_obs_px": obs_sm, "width_recon_px": recon,
        "thigh_y": float(thigh_y), "thigh_width_recon_cm": round(float(thigh_w_recon_cm), 2),
        "thigh_width_obs_cm": round(float(thigh_w_obs_cm), 2),
        "hip_lm_width_cm": round(float(hip_lm_w * v.cm_per_px), 2),
    }


# ---------------------------------------------------------------- upper body / outfit
# Fitted-top template widths as multiples of the shoulder-joint landmark span
# (medians on the 21 tape-measured people wearing ordinary clothes:
# chest 1.03, underbust ~1.00, waist 1.07, hip 1.19). The landmark span is inside
# the body, so a loose tee -- whose fabric hangs from the neck in a near-straight
# column, with dropped/wide sleeves -- reads well above these multiples, while a
# fitted top follows them. Same idea as the leg template above, anchored on what
# loose fabric cannot fake: the shoulder joints.
UPPER_TEMPLATE_RATIO = {"chest": 1.04, "underbust": 1.00, "waist": 1.06,
                        "trouser_waist": 1.10, "hip": 1.16}
UPPER_SHRINK_CAP = {"chest": 0.15, "underbust": 0.15, "waist": 0.20,
                    "trouser_waist": 0.15, "hip": 0.10}
SLEEVE_FITTED_RATIO = 0.34     # fitted sleeve width / shoulder-joint span (arm + ease;
                               # muscular arms alone reach ~0.34, baggy sleeves exceed it)


def _lm3d_dist_px(v, a, b):
    if v.lm.shape[1] > 2:
        return float(np.linalg.norm(v.lm[b][:3] - v.lm[a][:3]))
    return float(np.linalg.norm(lm(v, b) - lm(v, a)))


def _sleeve_widths_px(v):
    """Silhouette width of each upper arm at its midpoint (sleeve + arm).

    When the arm hangs merged against the torso the containing segment is the whole
    torso+arm block, so (as in measure.upper_arm_circumference_cm) the width is
    twice the centre-to-outer-edge distance instead of the segment width."""
    widths = []
    s_px = _lm3d_dist_px(v, L_SH, R_SH) or 1.0
    span_cx = (lm(v, L_SH)[0] + lm(v, R_SH)[0]) / 2
    for key, sh, el in (("L", L_SH, L_EL), ("R", R_SH, R_EL)):
        p, q = lm(v, sh), lm(v, el)
        arm_ws = []
        # sample inside the sleeve (30% down) and at mid-arm (50%): a short wide
        # sleeve may already have ended by the midpoint, a long loose one has not
        for frac in (0.30, 0.50):
            pt = p + frac * (q - p)
            y = int(round(pt[1]))
            if not (0 <= y < v.mask.shape[0]):
                continue
            ac = arm_center_x(v, key, float(y))
            segs = segments(v.mask[y])
            seg = next((s for s in segs if s[0] <= ac <= s[1]), None)
            if seg is None or not segs:
                continue
            w = float(seg[1] - seg[0])
            if w > 0.55 * s_px:      # merged with torso: mirror about the arm centre line
                outer = segs[0][0] if ac < span_cx else segs[-1][1]
                w = 2.0 * abs(ac - outer)
            if 0 < w <= 0.48 * s_px:   # wider than this is the mirrored torso block, not a sleeve
                arm_ws.append(w)
        if arm_ws:
            widths.append(max(arm_ws))
    return widths


def analyse_upper_body(v, fields, torso):
    """Classify the top garment (fitted / loose / long) and size the loose excess.

    Mirrors analyse_lower_body: signals are (a) arm-removed torso width at chest /
    waist vs the shoulder-joint template, (b) chest->waist taper (a hanging tee is a
    straight column, waist almost as wide as chest), (c) sleeve width at mid-arm vs
    the fitted-sleeve ratio, (d) silhouette width at the shoulder row (dropped/wide
    sleeve caps extend past the shoulder joints), and (e) a top hem line (horizontal
    gradient + width drop) at/below the hip. Thresholds are deliberately conservative:
    the 21 training people (ordinary clothes) must rarely trigger it.

    Returns dict with garment class, loose flag/score, blend alpha for the template
    shrink, per-site template widths (cm), excess fractions and the hem row."""
    sy, hy = shoulder_hip_y(v)
    torso_h = max(1.0, hy - sy)
    s_px = _lm3d_dist_px(v, L_SH, R_SH) or 1.0
    s_cm = s_px * v.cm_per_px
    chest_y = sy + CHEST_LEVEL_FRAC * torso_h
    under_y = sy + UNDERBUST_LEVEL_FRAC * torso_h
    waist_y = hy - 0.28 * torso_h

    def torso_w_cm(y):
        if torso is not None and len(torso["ys"]):
            w = _interp_at(torso["ys"], torso["right"] - torso["left"], y)
            if w is not None:
                return float(w * v.cm_per_px)
        segs = segments(v.mask[int(round(y))]) if 0 <= int(round(y)) < v.mask.shape[0] else []
        return float((segs[-1][1] - segs[0][0]) * v.cm_per_px) if segs else 0.0

    w_chest, w_under, w_waist = torso_w_cm(chest_y), torso_w_cm(under_y), torso_w_cm(waist_y)
    templ = {site: ratio * s_cm for site, ratio in UPPER_TEMPLATE_RATIO.items()}
    excess_chest = (w_chest / templ["chest"] - 1.0) if w_chest and templ["chest"] else 0.0
    excess_waist = (w_waist / templ["waist"] - 1.0) if w_waist and templ["waist"] else 0.0
    taper = (w_waist / w_chest) if w_chest else 0.0

    sleeve_ws = _sleeve_widths_px(v)
    sleeve_w_cm = float(np.median(sleeve_ws) * v.cm_per_px) if sleeve_ws else 0.0
    sleeve_excess = (sleeve_w_cm / (SLEEVE_FITTED_RATIO * s_cm) - 1.0) if sleeve_w_cm and s_cm else 0.0

    # silhouette width on the shoulder-joint row: fitted sleeve caps sit ~8% of the
    # joint span outside each joint (deltoid); dropped/loose caps sit much further.
    sh_row = int(round(sy))
    sh_segs = segments(v.mask[sh_row]) if 0 <= sh_row < v.mask.shape[0] else []
    sh_sil_w = float(sh_segs[-1][1] - sh_segs[0][0]) if sh_segs else 0.0
    shoulder_ratio = (sh_sil_w / s_px) if s_px else 0.0
    shoulder_excess = max(0.0, shoulder_ratio / 1.20 - 1.0)
    shoulder_drop_cm = max(0.0, (sh_sil_w - s_px) / 2.0 * v.cm_per_px - 0.08 * s_cm) if sh_sil_w else 0.0

    # top hem: horizontal-gradient line + total-width drop, waist -> below the hip
    hem_y, hem_strength = None, 0.0
    ys_h = np.arange(int(waist_y), int(min(v.bottom - 1, hy + 0.60 * torso_h)) + 1, 3)
    if len(ys_h) > 6:
        tot = []
        gy_row = np.zeros(len(ys_h))
        gy = fields["gy"] if fields is not None else None
        for i, y in enumerate(ys_h):
            segs = segments(v.mask[int(y)])
            tot.append(float(segs[-1][1] - segs[0][0]) if segs else 0.0)
            if gy is not None and segs:
                # hem edge spans the garment's centre, not the arms at its sides:
                # average |gy| over the central part of the row only
                lo, hi = segs[0][0], segs[-1][1]
                cxm = 0.5 * (lo + hi); half = 0.30 * (hi - lo)
                rowm = np.zeros(v.mask.shape[1], bool)
                rowm[int(cxm - half):int(cxm + half) + 1] = True
                rowm &= v.mask[int(y)] > 0
                gy_row[i] = float(np.mean(gy[int(y), rowm])) if rowm.any() else 0.0
        tot_sm = _median_smooth(np.array(tot, float), 5)
        k = max(2, int(round(0.03 * torso_h / 3.0)))
        cand = [i for i in range(k, len(ys_h) - k)]
        if cand:
            drops = {i: (tot_sm[i - k] - tot_sm[i + k]) / max(1.0, tot_sm[i - k]) for i in cand}
            bi = max(drops, key=drops.get)
            gy_peak = float(np.percentile(gy_row[cand], 90)) if cand else 0.0
            gy_near = float(np.max(gy_row[max(0, bi - 1):bi + 2])) if len(gy_row) else 0.0
            if drops[bi] > 0.12 and (gy_near >= 0.75 * gy_peak or drops[bi] > 0.25):
                hem_y, hem_strength = float(ys_h[bi]), float(drops[bi])
            else:
                gi = max(cand, key=lambda i: gy_row[i])
                gy_med = float(np.median(gy_row[cand])) if cand else 0.0
                if gy_row[gi] > max(60.0, 2.2 * gy_med) and drops.get(gi, 0.0) > 0.04:
                    hem_y, hem_strength = float(ys_h[gi]), float(drops.get(gi, 0.0))
    # a top only "covers the hip" (and can inflate the hip reading) if its hem ends
    # well below the hip joint -- ordinary tees end AT the hip and are not long tops
    hem_below_hip = bool(hem_y is not None and hem_y >= hy + 0.10 * torso_h)

    # Tuned against the 21 training photos (inspected visually): sleeve width alone
    # is noisy (muscular arms, mirror estimates) and waist excess alone confounds
    # body shape (a fitted tee on a pear-shaped body has a wide waist), so the flag
    # requires torso excess, or a straight hanging column (taper ~1.3+: waist as
    # wide as chest) together with wide sleeves, or a long hem with excess.
    score = (2.4 * max(0.0, excess_chest - 0.07)
             + 2.0 * max(0.0, excess_waist - 0.10)
             + 1.0 * max(0.0, sleeve_excess - 0.25)
             + 1.6 * max(0.0, shoulder_excess - 0.05)
             + 0.7 * max(0.0, taper - 1.06))
    if hem_below_hip:
        score += 0.15 + 0.8 * max(0.0, excess_waist - 0.05)
    loose_upper = bool(score >= 0.30 and (
        excess_chest >= 0.14
        or (excess_waist >= 0.22 and taper >= 1.08)
        or (taper >= 1.30 and sleeve_excess >= 0.30)
        or (hem_below_hip and excess_chest >= 0.08 and sleeve_excess >= 0.25)
        or (sleeve_excess >= 0.65 and shoulder_excess >= 0.15)))
    if loose_upper and hem_below_hip:
        garment = "loose_long_top"
    elif loose_upper:
        garment = "loose_top"
    elif hem_below_hip:
        garment = "long_top"
    else:
        garment = "fitted_top"
    blend_alpha = float(min(0.80, max(0.35, score * 0.7))) if loose_upper else 0.0
    return {
        "garment": garment, "loose_upper": loose_upper,
        "loose_score": round(float(score), 3), "blend_alpha": round(blend_alpha, 3),
        "hem_y": hem_y, "hem_strength": round(float(hem_strength), 3),
        "hem_below_hip": hem_below_hip,
        "hip_covered_by_top": bool(hem_below_hip),
        "excess_chest": round(float(excess_chest), 3), "excess_waist": round(float(excess_waist), 3),
        "taper_index": round(float(taper), 3),
        "sleeve_excess": round(float(sleeve_excess), 3), "sleeve_width_cm": round(float(sleeve_w_cm), 2),
        "shoulder_silhouette_ratio": round(float(shoulder_ratio), 3),
        "shoulder_drop_cm": round(float(shoulder_drop_cm), 2),
        "width_chest_obs_cm": round(float(w_chest), 2), "width_waist_obs_cm": round(float(w_waist), 2),
        "template_widths_cm": {k: round(float(x), 2) for k, x in templ.items()},
        "shoulder_lm_cm": round(float(s_cm), 2),
    }


def upper_template_width_cm(upper, site):
    if not upper:
        return None
    return (upper.get("template_widths_cm") or {}).get(site)


def loose_adjusted_width(w_obs, site, upper):
    """Shrink a loose-top width toward its landmark-anchored template (never widen,
    capped shrink per site). Returns (width, adjusted?). Mirrors the loose-trouser
    50/50 template blend, generalised by the loose score."""
    if not w_obs or not upper or not upper.get("loose_upper"):
        return w_obs, False
    if site == "hip" and not upper.get("hip_covered_by_top"):
        return w_obs, False
    templ = upper_template_width_cm(upper, site)
    if not templ or w_obs <= templ:
        return w_obs, False
    alpha = float(upper.get("blend_alpha", 0.0))
    shrunk = w_obs - alpha * (w_obs - templ)
    cap = UPPER_SHRINK_CAP.get(site, 0.15)
    shrunk = max(shrunk, w_obs * (1.0 - cap))
    return float(shrunk), bool(shrunk < w_obs - 1e-9)


def loose_adjusted_depth(d_obs, site, upper):
    """Loose fabric billows in the side view too: blend the side depth toward the
    fitted depth/width ratio (~0.80) of the site's template width, capped."""
    if not d_obs or not upper or not upper.get("loose_upper"):
        return d_obs, False
    templ = upper_template_width_cm(upper, site)
    if not templ:
        return d_obs, False
    templ_d = 0.80 * templ
    if d_obs <= templ_d:
        return d_obs, False
    alpha = 0.6 * float(upper.get("blend_alpha", 0.0))
    shrunk = max(d_obs - alpha * (d_obs - templ_d), d_obs * 0.85)
    return float(shrunk), bool(shrunk < d_obs - 1e-9)
