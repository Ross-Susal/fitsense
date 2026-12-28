"""Pose + camera quality analysis from pose landmarks (including depth z).

Real user photos are not studio photos: the camera is rarely square-on, the person
leans, one shoulder drops, arms hang against the body, the camera sits at knee or
ceiling height. This module quantifies that from the landmarks so the measurement
stage can (a) geometrically correct widths/depths for body yaw, (b) down-weight
trust in a bad view instead of rejecting the photo outright, and (c) tell the user
exactly what to fix on a retake.

Yaw geometry: for a shoulder/hip pair, the 3-D separation vector projects to a 2-D
separation of L*cos(yaw) and a depth difference of L*sin(yaw), where yaw=0 means the
pair is square to the camera. Hence yaw = atan2(|dz|, dist2d). MediaPipe z is stored
x-scaled (pixels) in column 2 of the landmark array (see vision.detect_person).
"""
import math

import numpy as np

from .vision import (L_EL, L_HEEL, L_HIP, L_KNEE, L_SH, L_WR, NOSE, R_EL, R_HIP,
                     R_KNEE, R_SH, R_WR, edge_alignment)

MAX_CORRECT_DEG = 40.0        # beyond this a "front" photo is really a 3/4 view: correct no more, penalise


def _pair_yaw(v, a, b):
    pa, pb = v.lm[a], v.lm[b]
    d2 = float(np.linalg.norm(pb[:2] - pa[:2]))
    dz = abs(float(pb[2] - pa[2])) if v.lm.shape[1] > 2 else 0.0
    return math.degrees(math.atan2(dz, max(d2, 1e-6))), d2


def _pair_yaw_signed(v, a, b):
    """Signed pair yaw (deg): sign of (b.z - a.z), magnitude as in _pair_yaw.
    Both pairs use the same anatomical left->right order, so the signs are
    comparable: torso_yaw - pelvis_yaw is the stance twist."""
    pa, pb = v.lm[a], v.lm[b]
    d2 = float(np.linalg.norm(pb[:2] - pa[:2]))
    dz = float(pb[2] - pa[2]) if v.lm.shape[1] > 2 else 0.0
    return math.degrees(math.atan2(dz, max(d2, 1e-6)))


def yaw_deg(v):
    """Body yaw from shoulders + hips (0 = square to camera, 90 = side-on)."""
    ys, ds = _pair_yaw(v, L_SH, R_SH)
    yh, dh = _pair_yaw(v, L_HIP, R_HIP)
    # weight by pair separation: the wider pair (shoulders front-on, hips side-on) is the reliable one
    return (ys * ds + yh * dh) / max(ds + dh, 1e-6)


def torso_yaw_deg(v):
    """Shoulder-pair yaw (0 = shoulders square to camera). Governs chest/underbust."""
    return abs(_pair_yaw_signed(v, L_SH, R_SH))


def pelvis_yaw_deg(v):
    """Hip-pair yaw (0 = pelvis square to camera). Governs trouser waist/hip."""
    return abs(_pair_yaw_signed(v, L_HIP, R_HIP))


def twist_deg(v):
    """Absolute stance twist: shoulders turned relative to the pelvis (signed yaws compared)."""
    return abs(_pair_yaw_signed(v, L_SH, R_SH) - _pair_yaw_signed(v, L_HIP, R_HIP))


def region_yaw_deg(v, nu, nu_shoulder, nu_hip):
    """Yaw at normalised height ``nu``: signed torso/pelvis yaws interpolated between
    the shoulder line and the hip line, so a twisted stance corrects the chest by the
    shoulder angle and the hip by the pelvis angle instead of one blended number."""
    if nu_shoulder is None or nu_hip is None or abs(nu_shoulder - nu_hip) < 1e-6:
        return yaw_deg(v)
    t = min(1.0, max(0.0, (nu_shoulder - nu) / (nu_shoulder - nu_hip)))
    signed = (1.0 - t) * _pair_yaw_signed(v, L_SH, R_SH) + t * _pair_yaw_signed(v, L_HIP, R_HIP)
    return abs(signed)


def face_turn_deg(v):
    """Head-turn proxy (deg, diagnostic only): nose offset from the ear midpoint.
    A square body with a turned head must not be penalised as a turned body."""
    ear_mid_x = float((v.lm[7][0] + v.lm[8][0]) / 2)
    ear_span = float(np.linalg.norm(v.lm[8][:2] - v.lm[7][:2]))
    if ear_span < 1e-6:
        return 0.0
    ratio = min(1.0, max(-1.0, 2.0 * (float(v.lm[0][0]) - ear_mid_x) / ear_span))
    return round(math.degrees(math.asin(ratio)), 1)


def yaw_damping(site_yaw, torso_yaw=None, pelvis_yaw=None):
    """How much of the geometric yaw correction to apply (0..1).

    MediaPipe landmark-z yaw is noisy, and on the 21 tape-measured people the FULL
    correction made leave-one-out error worse (chest 10.8 vs 6.6 cm scaled MAE), so the
    correction is damped: 0.65 when the stance is coherent, 0.45 when the torso is
    twisted against the pelvis (per-region yaws then disagree), tapering to 0 beyond
    ~65 degrees where a 'front' photo is really a three-quarter view and no correction
    is honest. Below 6 degrees there is nothing to correct."""
    ay = abs(site_yaw)
    if ay < 6.0:
        return 0.0
    d = 0.65
    if torso_yaw is not None and pelvis_yaw is not None and abs(torso_yaw - pelvis_yaw) > 18.0:
        d = 0.45
    if ay > MAX_CORRECT_DEG:
        d *= max(0.0, 1.0 - (ay - MAX_CORRECT_DEG) / 25.0)
    return float(d)


def frontal_stretch(yaw):
    """Horizontal stretch that makes a yawed torso square-on: 1/cos(yaw), capped.
    Used only for the frontalised schematic picture; measurements use the analytic
    correct_width/correct_depth, never pixels from the warped image."""
    ay = min(abs(yaw), MAX_CORRECT_DEG)
    if ay < 6.0:
        return 1.0
    return float(min(1.0 / math.cos(math.radians(ay)), 1.35))


def shoulder_tilt_deg(v):
    a, b = v.lm[L_SH][:2], v.lm[R_SH][:2]
    return math.degrees(math.atan2(abs(b[1] - a[1]), abs(b[0] - a[0]) + 1e-6))


def spine_tilt_deg(v):
    top = (v.lm[L_SH][:2] + v.lm[R_SH][:2]) / 2
    bot = (v.lm[L_HIP][:2] + v.lm[R_HIP][:2]) / 2
    return math.degrees(math.atan2(abs(bot[0] - top[0]), abs(bot[1] - top[1]) + 1e-6))


def _angle_deg(at, p, q):
    a, b = p - at, q - at
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return math.degrees(math.acos(float(np.clip((a @ b) / (na * nb), -1, 1))))


def arm_abduction_deg(v):
    """0 = arm hanging by the side, 90 = arm horizontal. Mean of both arms,
    measured shoulder->elbow against straight-down. A-pose (arms 30-40 cm out) ~25-45."""
    vals = []
    for sh, el in ((L_SH, L_EL), (R_SH, R_EL)):
        p, q = v.lm[sh][:2], v.lm[el][:2]
        vals.append(math.degrees(math.atan2(abs(q[0] - p[0]), abs(q[1] - p[1]) + 1e-6))
                      if q[1] >= p[1] else 180.0 - math.degrees(
                          math.atan2(abs(q[0] - p[0]), abs(p[1] - q[1]) + 1e-6)))
    return float(np.mean(vals))


def elbow_flexion_deg(v):
    return float(np.mean([_angle_deg(v.lm[el][:2], v.lm[sh][:2], v.lm[wr][:2])
                          for sh, el, wr in ((L_SH, L_EL, L_WR), (R_SH, R_EL, R_WR))]))


def knee_bend_deg(v):
    # 180 = leg straight; deviation from straight is the bend
    straight = []
    from .vision import L_ANK, R_ANK
    for hip, knee, ank in ((L_HIP, L_KNEE, L_ANK), (R_HIP, R_KNEE, R_ANK)):
        straight.append(_angle_deg(v.lm[knee][:2], v.lm[hip][:2], v.lm[ank][:2]))
    return float(180.0 - np.max(straight)) if straight else 0.0


def fill_ratio(v):
    ys, xs = np.where(v.mask > 0)
    if len(ys) == 0:
        return 0.0
    return float((v.mask > 0).sum() / ((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1)))


def head_fraction(v):
    """(shoulder-line to head-top) / total height in px. Camera very low/high or close
    wide-angle distorts this away from the usual ~0.15-0.21 (perspective proxy feature)."""
    sy = float(np.mean([v.lm[L_SH][1], v.lm[R_SH][1]]))
    return float((sy - v.top) / max(v.bottom - v.top, 1))


def assess(v, kind):
    """kind: 'front' or 'side'. Returns feature dict + quality score 0..1 + fix-it issues."""
    yaw = yaw_deg(v)
    t_yaw, p_yaw, tw = torso_yaw_deg(v), pelvis_yaw_deg(v), twist_deg(v)
    tilt, spine = shoulder_tilt_deg(v), spine_tilt_deg(v)
    ea = edge_alignment(v)
    fill = fill_ratio(v)
    feats = {
        "yaw_deg": round(yaw, 1), "torso_yaw_deg": round(t_yaw, 1), "pelvis_yaw_deg": round(p_yaw, 1),
        "twist_deg": round(tw, 1), "face_turn_deg": face_turn_deg(v),
        "shoulder_tilt_deg": round(tilt, 1), "spine_tilt_deg": round(spine, 1),
        "arm_abduction_deg": round(arm_abduction_deg(v), 1) if kind == "front" else None,
        "elbow_flexion_deg": round(elbow_flexion_deg(v), 1),
        "knee_bend_deg": round(knee_bend_deg(v), 1),
        "edge_alignment": round(ea, 3), "fill_ratio": round(fill, 3),
        "head_fraction": round(head_fraction(v), 3), "mask_source": v.mask_source,
    }
    score, issues = 1.0, []
    if kind == "front":
        if yaw > 12:
            score -= min(0.45, (yaw - 12) / 70.0)
            issues.append("Turn your body square to the camera (shoulders level with the lens) — "
                          "a turned torso inflates the width readings." if yaw <= MAX_CORRECT_DEG else
                          "Your front photo is a three-quarter view. Please face the camera straight on.")
        if tw > 12:
            score -= min(0.25, (tw - 12) / 70.0)
            issues.append("Your shoulders are turned relative to your hips (twisted stance, "
                          f"about {tw:.0f}°). Chest was corrected by the shoulder angle and hip by "
                          "the pelvis angle, but facing the camera squarely is still far better.")
        elif yaw > 12:
            issues.append("The turned stance was corrected geometrically (widths were "
                          "un-mixed from the side depth) and the 'Frontalised' picture shows "
                          "you square-on; a straight retake would still be sharper.")
        if tilt > 7:
            score -= min(0.25, (tilt - 7) / 60.0)
            issues.append("Drop both shoulders level — one shoulder is raised in the photo.")
        ab = feats["arm_abduction_deg"] or 0
        if ab < 18:
            score -= 0.12
            issues.append("Your arms hang against your torso, hiding the chest edge. "
                          "Hold them slightly away from your sides (A-pose, about 30 cm out) if you can; "
                          "the model has been trained on arms-down photos too, so this is a soft warning.")
        elif ab > 75:
            issues.append("Arms are raised high in the front photo. The chest width is read from the "
                          "gradient arm/torso edge between the arms, so this still measures cleanly.")
    else:
        dev = abs(yaw - 90.0)          # side view should be a true side profile
        if dev > 18:
            score -= min(0.45, (dev - 18) / 80.0)
            issues.append("In the side photo, turn fully sideways (one shoulder pointing at the camera).")
        if tilt > 14:
            score -= 0.1
            issues.append("Stand upright in the side photo (do not lean).")
    if ea < 0.93:
        score -= min(0.35, (0.93 - ea) * 1.6)
        if ea < 0.88:
            issues.append("The outline does not follow your body's edge well (busy background or "
                          "clothes the same colour as the wall). A plain wall behind you helps a lot.")
    if not 0.22 <= fill <= 0.78:
        score -= 0.1
        issues.append("The body outline looks unusual — check for loose clothing covering the torso, "
                     "or another object touching you in the frame.")
    hf = feats["head_fraction"]
    if hf < 0.11 or hf > 0.26:
        score -= 0.12
        issues.append("The camera looks very high, very low, or very close. Put it at chest height, "
                     "about 3 m away — perspective distorts head vs. feet size.")
    return {**feats, "score": round(float(max(0.05, min(1.0, score))), 3), "issues": issues}


def correct_width(w_obs, depth_cm, yaw, damping=1.0):
    """Undo yaw mixing: W_obs = W*cos(yaw) + D*sin(|yaw|)  =>  W = (W_obs - D*sin)/cos.
    ``damping`` (0..1, see yaw_damping) blends toward the observed width: landmark-z
    yaw is noisy, so the full geometric correction over-shoots on real photos."""
    if not w_obs or not depth_cm or depth_cm <= 0:
        return w_obs
    th = math.radians(min(abs(yaw), MAX_CORRECT_DEG))
    if th < math.radians(6):
        return w_obs
    w = (w_obs - depth_cm * math.sin(th)) / math.cos(th)
    w = float(min(max(w, 0.55 * w_obs), 1.5 * w_obs))
    return float(w_obs + min(1.0, max(0.0, damping)) * (w - w_obs))


def correct_depth(d_obs, width_cm, side_deviation_deg, damping=1.0):
    """Side-photo equivalent: deviation from a true side profile mixes width into depth."""
    if not d_obs or not width_cm or width_cm <= 0:
        return d_obs
    th = math.radians(min(abs(side_deviation_deg), MAX_CORRECT_DEG))
    if th < math.radians(6):
        return d_obs
    d = (d_obs - width_cm * math.sin(th)) / math.cos(th)
    d = float(min(max(d, 0.55 * d_obs), 1.5 * d_obs))
    return float(d_obs + min(1.0, max(0.0, damping)) * (d - d_obs))
