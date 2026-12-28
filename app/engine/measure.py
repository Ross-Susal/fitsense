"""Silhouette-based body measurements from a front + side photo.

Scale comes from the person's known height (top of head -> floor in each view).
Chest/underbust widths come from the gradient-grid walls (see gradient_grid_band),
the other widths from the front silhouette, depths from the side silhouette, all read
at the same normalised height (nu = 0 floor .. 1 head top). Circumference = ellipse of
(width, depth) times a calibration factor per site (see calibrate.py).
"""
import math
import numpy as np
from .gradients import (CHEST_BAND, CHEST_LEVEL_FRAC, UNDERBUST_BAND,
                        UNDERBUST_LEVEL_FRAC, find_chest_edges, gradient_fields)
from .pose_quality import (correct_depth, correct_width, pelvis_yaw_deg,
                           region_yaw_deg, spine_tilt_deg, torso_yaw_deg,
                           twist_deg, yaw_damping, yaw_deg)
from .reconstruct import (SLEEVE_FITTED_RATIO, analyse_lower_body, analyse_upper_body,
                          loose_adjusted_depth, loose_adjusted_width,
                          reconstruct_side_depth, reconstruct_torso_front,
                          side_depth_at, torso_edges_at, torso_method_at,
                          torso_width_at, upper_template_width_cm)
from .vision import (View, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP,
                     L_KNEE, R_KNEE, L_ANK, R_ANK)


# ---------------------------------------------------------------- helpers
def _segments(row):
    d = np.diff(np.concatenate([[0], (row > 0).astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def ellipse_circumference(width_cm, depth_cm):
    a, b = width_cm / 2.0, depth_cm / 2.0
    return math.pi * (3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b)))


def _lm(v, i):
    return v.lm[i][:2]


def _shoulder_hip_y(v):
    sy = (v.lm[L_SH][1] + v.lm[R_SH][1]) / 2
    hy = (v.lm[L_HIP][1] + v.lm[R_HIP][1]) / 2
    return sy, hy


def _torso_center_x(v, y):
    sy, hy = _shoulder_hip_y(v)
    cx0 = (v.lm[L_SH][0] + v.lm[R_SH][0]) / 2
    cx1 = (v.lm[L_HIP][0] + v.lm[R_HIP][0]) / 2
    t = min(1.0, max(0.0, (y - sy) / max(1.0, hy - sy)))
    return cx0 + t * (cx1 - cx0)


def _arm_center_x(v, side, y):
    """x of the arm centre line at row y (shoulder -> elbow -> wrist polyline)."""
    sh, el, wr = ((L_SH, L_EL, L_WR) if side == "L" else (R_SH, R_EL, R_WR))
    pts = [_lm(v, sh), _lm(v, el), _lm(v, wr)]
    for a, b in zip(pts[:-1], pts[1:]):
        lo, hi = sorted((a[1], b[1]))
        if lo <= y <= hi and hi > lo:
            t = (y - a[1]) / (b[1] - a[1])
            return a[0] + t * (b[0] - a[0])
    return pts[-1][0] if y > pts[-1][1] else pts[0][0]


# ---------------------------------------------------------------- front view
def torso_edges_front(v, y):
    """Left/right torso edges (px) at row y, arms removed.

    If a gap separates an arm from the torso at this row the torso edge is exact.
    If the arm is merged with the torso, the edge is the arm's inner edge, derived from the
    arm centre line and the arm's thickness on its outer side.
    """
    y = int(round(y))
    segs = _segments(v.mask[y])
    if not segs:
        return None
    cx = _torso_center_x(v, y)
    cen = [s for s in segs if s[0] <= cx <= s[1]]
    if not cen:
        return None
    cl, cr = cen[0]
    out_l, out_r = segs[0][0], segs[-1][1]
    left_gap = cl > out_l + 2 and any(s[1] < cl for s in segs)
    right_gap = cr < out_r - 2 and any(s[0] > cr for s in segs)
    if left_gap:
        left = float(cl)
    else:
        ac = _arm_center_x(v, "L" if _lm(v, L_SH)[0] < _lm(v, R_SH)[0] else "R", y)
        left = float(max(out_l, 2 * ac - out_l))           # mirror outer edge about arm centre
    if right_gap:
        right = float(cr)
    else:
        ac = _arm_center_x(v, "R" if _lm(v, L_SH)[0] < _lm(v, R_SH)[0] else "L", y)
        right = float(min(out_r, 2 * ac - out_r))
    left, right = min(left, cx - 1), max(right, cx + 1)
    return left, right, left_gap, right_gap


def front_width_cm(v, y):
    e = torso_edges_front(v, y)
    return None if e is None else (e[1] - e[0]) * v.cm_per_px


def silhouette_width_cm(v, y):
    segs = _segments(v.mask[int(round(y))])
    return 0.0 if not segs else (segs[-1][1] - segs[0][0]) * v.cm_per_px


def gradient_grid_band(v, fields, frac_lo, frac_hi, n_samples):
    """Scan a torso band row by row for the gradient torso walls (the user's
    ``scan_band`` in chest_measurement.md): rows span ``frac_lo..frac_hi`` of the
    shoulder->hip height, the centre line and the shoulder->hip joint limits are
    interpolated per row, and each row's walls come from ``find_chest_edges``.
    Returns [{'row', 'left', 'right', 'width'}] in px for the rows with a wall."""
    sy, hy = _shoulder_hip_y(v)
    torso_h = max(1.0, hy - sy)
    sh_l, sh_r = sorted((L_SH, R_SH), key=lambda i: v.lm[i][0])
    hip_l, hip_r = sorted((L_HIP, R_HIP), key=lambda i: v.lm[i][0])
    sh_cx = (v.lm[sh_l][0] + v.lm[sh_r][0]) / 2.0
    hip_cx = (v.lm[hip_l][0] + v.lm[hip_r][0]) / 2.0
    span = max(1.0, abs(v.lm[sh_r][0] - v.lm[sh_l][0]))
    pad = max(4, int(round(span * 0.025)))
    results = []
    for row in np.linspace(sy + frac_lo * torso_h, sy + frac_hi * torso_h, n_samples):
        row = int(row)
        t = min(1.0, max(0.0, (row - sy) / torso_h))
        center_x = sh_cx + t * (hip_cx - sh_cx)
        left_limit = v.lm[sh_l][0] + t * (v.lm[hip_l][0] - v.lm[sh_l][0])
        right_limit = v.lm[sh_r][0] + t * (v.lm[hip_r][0] - v.lm[sh_r][0])
        res = find_chest_edges(fields, row, center_x, span,
                               torso_left_limit=left_limit, torso_right_limit=right_limit,
                               outer_clamp_pad=pad)
        if res is not None:
            results.append({"row": row, "left": int(res[0]), "right": int(res[1]),
                            "width": int(res[1] - res[0])})
    return results


def _grid_rep(band):
    """Representative (row, left, right) of a scanned band, as in the user's code:
    the median row of the first samples (chest) / of the band (underbust)."""
    if not band:
        return None
    rep_row = float(np.median([b["row"] for b in band[:4]])) if len(band) > 1 else float(band[0]["row"])
    nearest = min(band, key=lambda b: abs(b["row"] - rep_row))
    return {"row": int(nearest["row"]), "left": int(nearest["left"]), "right": int(nearest["right"])}


# ---------------------------------------------------------------- side view
def side_depth_cm(v, y):
    """Front-to-back depth at row y: the silhouette segment nearest the torso axis."""
    y = int(round(y))
    segs = _segments(v.mask[y])
    if not segs:
        return None
    cx = _torso_center_x(v, y)
    cen = min(segs, key=lambda s: 0 if s[0] <= cx <= s[1] else min(abs(s[0] - cx), abs(s[1] - cx)))
    return (cen[1] - cen[0]) * v.cm_per_px


def _smooth(fn, v, y, half=6):
    vals = [fn(v, y + d) for d in range(-half, half + 1, 2)]
    vals = [x for x in vals if x is not None]
    return float(np.median(vals)) if vals else None


# ---------------------------------------------------------------- landmarks -> levels
def levels(front, width_at=None, outfit=None, torso=None, top_hem_y=None):
    """Normalised heights (nu) of measurement sites, from front landmarks + silhouette.

    ``width_at(y_px) -> torso width in cm`` is the reconstructed, arm-removed torso curve
    when available (see reconstruct.py); otherwise the legacy silhouette width is used."""
    sy, hy = _shoulder_hip_y(front)
    nu_sh, nu_hip = front.nu(sy), front.nu(hy)
    span = nu_sh - nu_hip

    def wf(y):
        if width_at is not None:
            w = width_at(y)
            return w
        return front_width_cm(front, y)

    # Chest/underbust levels from the user's gradient chest code (chest_measurement.md):
    # chest band 20-35% and underbust band 38-48% of the shoulder->hip span. The old
    # fixed 0.36 chest sat below that band (near the elbows on arms-down photos).
    chest = nu_sh - CHEST_LEVEL_FRAC * span
    under = nu_sh - UNDERBUST_LEVEL_FRAC * span
    # natural waist: landmark-anchored prior (about 28% of the shoulder->hip span above
    # the hip joint, i.e. ~7% of height), refined by the narrowest torso width only
    # within +/-3% of height of that prior. The old wide search (45-80% of the span)
    # systematically picked the TOP of its window on arms-down men, because the
    # silhouette widens monotonically downwards when the arms merge with the torso,
    # putting the "waist" at the lower ribs (verified against tape-measured people).
    waist_prior = nu_hip + 0.28 * span
    cand = np.linspace(waist_prior + 0.03, waist_prior - 0.03, 13)
    widths = [wf(front.y_at(n)) or 1e9 for n in cand]
    waist = float(cand[int(np.argmin(np.convolve(widths, np.ones(3) / 3, mode="same")))])
    # hip: widest point within +-8% of the way around the hip landmark; a skirt/dress
    # flare below its hem must not win, so candidates at/below the hem are excluded there.
    cand_h = np.linspace(nu_hip - 0.10 * span, nu_hip + 0.12 * span, 25)
    if outfit and outfit.get("garment") == "skirt_or_dress_or_long_top" and outfit.get("hem_y"):
        above = [n for n in cand_h if front.y_at(n) < outfit["hem_y"] - 0.01 * (front.bottom - front.top)]
        if above:
            cand_h = np.array(above)
    if top_hem_y:      # a long top covering the hip: its flare below the hem must not win the hip search
        above = [n for n in cand_h if front.y_at(n) < top_hem_y - 0.01 * (front.bottom - front.top)]
        if above:
            cand_h = np.array(above)
    hw = [wf(front.y_at(n)) or 0 for n in cand_h]
    hip = float(cand_h[int(np.argmax(hw))])
    # trousers sit below the natural waist: a quarter of the way down towards the hip
    trouser = waist - 0.25 * (waist - hip)
    # armpit: first row below the shoulders where both arms are separated from the torso (None if they touch it all the way)
    armpit = None
    if torso is not None:
        for y in torso["ys"]:
            ml, mr = torso_method_at(torso, float(y))
            if ml == "gap" and mr == "gap":
                armpit = front.nu(float(y))
                break
    else:
        for y in range(int(sy), int(hy)):
            e = torso_edges_front(front, y)
            if e and e[2] and e[3]:
                armpit = front.nu(y)
                break
    return dict(shoulder=nu_sh, chest=chest, underbust=under, waist=waist, trouser_waist=trouser,
                hip=hip, hip_landmark=nu_hip, armpit=armpit)


def shoulder_width_cm(front):
    """Distance between the two shoulder joints (pose landmarks) in cm.

    Unlike the silhouette width at shoulder height, this does not change when the arms are raised
    or the sleeves flare. calibrate.py scales it to edge-to-edge shoulder width.
    Uses the 3-D distance (x, y, z) when depth is available, so a body yawed towards the
    camera does not shrink the apparent shoulder span.
    """
    a, b = front.lm[L_SH], front.lm[R_SH]
    if front.lm.shape[1] > 2:
        d = float(np.linalg.norm(b[:3] - a[:3]))
    else:
        d = float(np.linalg.norm(b[:2] - a[:2]))
    return float(d * front.cm_per_px)


def crotch_row(front):
    """Row where the legs separate (None if the legs touch all the way down).

    Only a gap at the body's centre line counts: a gap between an arm and the torso is not a crotch.
    """
    start = int((front.lm[L_HIP][1] + front.lm[R_HIP][1]) / 2)
    for y in range(start, front.bottom):
        segs = _segments(front.mask[y])
        cx = _torso_center_x(front, y)
        if any(s0 <= cx <= s1 for s0, s1 in segs):
            continue
        left = [s_ for s_ in segs if s_[1] < cx]
        right = [s_ for s_ in segs if s_[0] > cx]
        if left and right and right[0][0] - left[-1][1] > 3:
            return y
    return None


INSEAM_RATIO_RANGE = (0.40, 0.50)   # inseam / height for real adults (measured 0.43-0.45 on the test people)
INSEAM_RATIO_FALLBACK = 0.45        # population average, used when clothing hides the crotch


def crotch_y(front):
    """(row, estimated). The silhouette crotch is only trusted if it gives a plausible inseam.

    A long top (kurti) or baggy shorts hide the real crotch; the gap then starts at the garment hem,
    which would give a far too short inseam. In that case use the population-average ratio.
    """
    y = crotch_row(front)
    h_px = front.bottom - front.top
    if y is not None and INSEAM_RATIO_RANGE[0] <= (front.bottom - y) / h_px <= INSEAM_RATIO_RANGE[1]:
        return y, False
    return int(front.bottom - INSEAM_RATIO_FALLBACK * h_px), True


def inseam_cm(front):
    y, est = crotch_y(front)
    return (front.bottom - y) * front.cm_per_px, est


def thigh_circumference_cm(front, side):
    """Thigh just below the crotch: width of one leg (front) x depth (side) as an ellipse."""
    yc, estimated = crotch_y(front)
    if estimated:                      # clothing hides the crotch: a thigh reading would be a guess
        return None
    y = int(yc + 0.03 * (front.bottom - front.top))
    segs = _segments(front.mask[y])
    cx = _torso_center_x(front, y)
    centre = [s_ for s_ in segs if s_[0] <= cx <= s_[1]]
    if centre:                                   # legs touching: split the merged leg block in two
        w = (centre[0][1] - centre[0][0]) / 2.0
    else:
        left = [s_ for s_ in segs if s_[1] < cx]
        right = [s_ for s_ in segs if s_[0] > cx]
        if not left or not right:
            return None
        w = ((left[-1][1] - left[-1][0]) + (right[0][1] - right[0][0])) / 2.0
    d = _smooth(side_depth_cm, side, side.y_at(front.nu(y)))
    return ellipse_circumference(w * front.cm_per_px, d) if d else None


def sleeve_length_cm(front):
    """Shoulder joint -> elbow -> wrist along the pose landmarks, averaged over both arms (arms hanging)."""
    lens = []
    for sh, el, wr in ((L_SH, L_EL, L_WR), (R_SH, R_EL, R_WR)):
        p = [front.lm[i][:3] if front.lm.shape[1] > 2 else front.lm[i][:2] for i in (sh, el, wr)]
        lens.append(np.linalg.norm(p[0] - p[1]) + np.linalg.norm(p[1] - p[2]))
    return float(np.mean(lens) * front.cm_per_px)


def _segment_containing(v, y, x):
    segs = _segments(v.mask[int(round(y))])
    for s in segs:
        if s[0] <= x <= s[1]:
            return (s[1] - s[0]) * v.cm_per_px
    return None


L_EAR, R_EAR = 7, 8


def neck_circumference_cm(front, side, lv):
    """Ellipse of front neck width x side neck depth at the NARROWEST neck row
    (searched between ear level and the shoulder line; a fixed offset row lands
    on jaw or trapezius on many people and over-reads by 10-25 cm)."""
    sy, _ = _shoulder_hip_y(front)
    ear_y = float(np.mean([front.lm[L_EAR][1], front.lm[R_EAR][1]]))
    best = None
    for y in np.linspace(ear_y + 0.01 * (front.bottom - front.top), sy, 12):
        cx = _torso_center_x(front, y)
        w = _segment_containing(front, y, cx)
        if w and (best is None or w < best[0]):
            best = (w, float(y))
    if best is None:
        return None
    w, y = best
    # side neck depth: search the side view's OWN ear->shoulder band for its narrowest
    # neck row (mapping the front level across views lands on the head, ~25 cm deep)
    ssy, _ = _shoulder_hip_y(side)
    sear_y = float(np.mean([side.lm[L_EAR][1], side.lm[R_EAR][1]]))
    d = None
    for yy in np.linspace(sear_y + 0.01 * (side.bottom - side.top), ssy, 12):
        dd = _segment_containing(side, yy, _torso_center_x(side, yy))
        if dd and (d is None or dd < d):
            d = dd
    if d:
        return ellipse_circumference(w, d)
    return float(w * math.pi)


def upper_arm_circumference_cm(front):
    """Arm width at mid upper-arm (front), as a circle circumference feature.
    If the arm is separated from the torso its segment width is exact; if it hangs
    merged against the torso, twice the centre-to-outer-edge distance is used
    (the naive segment width then reads the whole torso, ~35 cm, as an "arm")."""
    vals = []
    for sh, el, side in ((L_SH, L_EL, "L"), (R_SH, R_EL, "R")):
        mid = (front.lm[sh][:2] + front.lm[el][:2]) / 2
        ac = _arm_center_x(front, side, mid[1])
        segs = _segments(front.mask[int(round(mid[1]))])
        if not segs:
            continue
        containing = [s for s in segs if s[0] <= ac <= s[1]]
        w = None
        if containing and (containing[0][1] - containing[0][0]) * front.cm_per_px <= 20:
            w = (containing[0][1] - containing[0][0]) * front.cm_per_px
        else:
            outer = segs[0][0] if ac < _torso_center_x(front, mid[1]) else segs[-1][1]
            w = 2 * abs(ac - outer) * front.cm_per_px
        if w and 4 <= w <= 22:
            vals.append(w)
    return float(np.median(vals) * math.pi) if vals else None


def calf_circumference_cm(front, side):
    """Ellipse at upper calf (1/4 of the way from ankle to knee), front width x side depth."""
    def leg_point(v, hip, knee, ank):
        y = v.lm[ank][1] + 0.22 * (v.lm[knee][1] - v.lm[ank][1])
        x = v.lm[ank][0] + 0.22 * (v.lm[knee][0] - v.lm[ank][0])
        return y, x
    vals = []
    for hip, knee, ank in ((L_HIP, L_KNEE, L_ANK), (R_HIP, R_KNEE, R_ANK)):
        y, x = leg_point(front, hip, knee, ank)
        w = _segment_containing(front, y, x)
        # side calf centre: same fractional height between side ankle/knee landmarks
        s_ank = (side.lm[L_ANK][:2] + side.lm[R_ANK][:2]) / 2
        s_knee = (side.lm[L_KNEE][:2] + side.lm[R_KNEE][:2]) / 2
        d = _segment_containing(side, s_ank[1] + 0.22 * (s_knee[1] - s_ank[1]), s_ank[0] + 0.22 * (s_knee[0] - s_ank[0]))
        if w and d:
            vals.append(ellipse_circumference(w, d))
    return float(np.median(vals)) if vals else None


def torso_front_length_cm(front, lv):
    """Shoulder line -> natural waist along the torso centre line (photo feature for
    the neck-to-waist front length; the constant neck-base offset is learned)."""
    sy, _ = _shoulder_hip_y(front)
    wy = front.y_at(lv["waist"])
    return float(abs(wy - sy) * front.cm_per_px)


def outseam_cm(front, lv):
    """Trouser-waist level down the side of the leg to the floor (front silhouette)."""
    return float((front.bottom - front.y_at(lv["trouser_waist"])) * front.cm_per_px)


def thigh_from_outfit(front, side, outfit, sdepth):
    """Thigh girth from the reconstructed (body-shaped) leg width and the side leg depth.

    Produced when the leg is genuinely visible (silhouette crotch) or reconstructed from
    visible skin below a hem / from the hip-landmark template for loose trousers; the
    caller keeps the ``thigh_reconstructed`` flag so the learned model can distrust it
    appropriately instead of silently dropping the measurement."""
    if not outfit or not outfit.get("thigh_width_recon_cm"):
        return None
    allowed = (outfit.get("recon_source") in ("skin_below_hem_template", "loose_trouser_template")
               or outfit.get("gap_start_y") is not None)
    if not allowed:
        return None
    y = outfit["thigh_y"]
    d_px = side_depth_at(sdepth, side.y_at(front.nu(y))) if sdepth else None
    if not d_px:
        d = _smooth(side_depth_cm, side, side.y_at(front.nu(y)))
    else:
        d = d_px * side.cm_per_px
    w = outfit["thigh_width_recon_cm"]
    if not d or w <= 0:
        return None
    # The side segment at thigh level often spans pelvis/hand front-to-back, not the leg;
    # a thigh cross-section is never much deeper than it is wide, so bound the depth.
    d = min(max(d, 0.7 * w), 1.25 * w)
    return ellipse_circumference(w, d)


# ---------------------------------------------------------------- top level
def measure(front: View, side: View):
    # Gradient fields + outfit first: the reconstruction method per site depends on the
    # pose/outfit obstacles (arms merged, hand on hip, skirt hem, loose trousers...).
    # Shoulder width is NOT part of this - it comes from the landmarks alone, before any
    # arm removal, so removing arms for chest/waist/hip can never corrupt it.
    fields_f = gradient_fields(front)
    fields_s = gradient_fields(side)
    torso = reconstruct_torso_front(front, fields_f)
    sdepth = reconstruct_side_depth(side, fields_s)
    outfit = analyse_lower_body(front, fields_f)
    upper = analyse_upper_body(front, fields_f, torso)
    # A horizontal line below the hip is a TOP hem only if the legs have not already
    # separated above it: if the centre gap opens above the line, the line is the
    # hem of shorts/a skirt (the legs were separate inside that garment), not the
    # top's hem. (A long top over trousers shows the opposite order.)
    if upper.get("hem_below_hip") and outfit.get("gap_start_y") is not None \
            and outfit["gap_start_y"] < upper["hem_y"] - 0.02 * (front.bottom - front.top):
        upper["hem_below_hip"] = False
        upper["hip_covered_by_top"] = False
        if upper.get("garment") == "long_top":
            upper["garment"] = "fitted_top"
        elif upper.get("garment") == "loose_long_top":
            upper["garment"] = "loose_top"

    # Chest/underbust widths from the gradient grid (user's chest code): walls scanned
    # across the chest band 20-35% / underbust band 38-48% of shoulder->hip, width =
    # 75th percentile (chest) / median (underbust) of the valid rows. When fewer than
    # 2 rows carry a wall (e.g. sleeve and shirt the same colour), the reconstructed
    # torso curve below remains the fallback.
    chest_grid_band = gradient_grid_band(front, fields_f, *CHEST_BAND, 10)
    under_grid_band = gradient_grid_band(front, fields_f, *UNDERBUST_BAND, 8)
    grid_widths = {}
    if len(chest_grid_band) >= 2:
        grid_widths["chest"] = float(np.percentile([b["width"] for b in chest_grid_band], 75)) * front.cm_per_px
    if len(under_grid_band) >= 2:
        grid_widths["underbust"] = float(np.median([b["width"] for b in under_grid_band])) * front.cm_per_px

    def width_cm_at(y):
        w = torso_width_at(torso, y)
        return None if w is None else w * front.cm_per_px

    def depth_cm_at(y):
        d = side_depth_at(sdepth, y)
        return None if d is None else d * side.cm_per_px

    def smooth_at(fn, y, half=6):
        vals = [fn(y + d) for d in range(-half, half + 1, 2)]
        vals = [x for x in vals if x]
        return float(np.median(vals)) if vals else None

    lv = levels(front, width_at=width_cm_at, outfit=outfit, torso=torso,
                top_hem_y=(upper.get("hem_y") if upper.get("hem_below_hip") else None))
    out = {"levels_nu": {k: (None if v is None else round(float(v), 3)) for k, v in lv.items()}, "sites": {}}
    chest_y = front.y_at(lv["chest"])
    ml, mr = torso_method_at(torso, chest_y)
    out["arms_clear_at_chest"] = bool(ml == "gap" and mr == "gap")
    # --- camera/pose geometry corrections -------------------------------------
    # Front yaw mixes depth into every front width; side-view deviation from a true
    # profile mixes width into every depth. Undo both (bounded, damped), and remove
    # the horizontal-slice inflation of a leaning spine (width across a tilted torso
    # measured on a horizontal row is W_perp / cos(tilt)). Yaw is PER REGION: chest
    # is corrected by the shoulder (torso) yaw, hip by the pelvis yaw, waist between
    # them -- a twisted stance then still gets each site corrected by its own angle.
    # The corrected values are also what the frontalised schematic picture shows
    # (see overlay.frontalised_front); measurements never read pixels from that warp.
    f_yaw, s_yaw = yaw_deg(front), yaw_deg(side)
    t_yaw, p_yaw = torso_yaw_deg(front), pelvis_yaw_deg(front)
    s_dev = abs(90.0 - s_yaw)
    spine = spine_tilt_deg(front)
    cos_spine = math.cos(math.radians(min(spine, 25.0)))
    out["front_yaw_deg"], out["side_yaw_deg"] = round(f_yaw, 1), round(s_yaw, 1)
    out["torso_yaw_deg"], out["pelvis_yaw_deg"] = round(t_yaw, 1), round(p_yaw, 1)
    out["twist_deg"] = round(twist_deg(front), 1)
    out["side_deviation_deg"], out["spine_tilt_deg"] = round(s_dev, 1), round(spine, 1)
    for site in ("chest", "underbust", "waist", "trouser_waist", "hip"):
        nu = lv[site]
        # reconstructed torso width (arms removed, occluded rows curve-filled) and
        # reconstructed side depth (inner gradient edges, curve-filled)
        w_obs = smooth_at(width_cm_at, front.y_at(nu))
        if w_obs is None:      # reconstruction unavailable at this row: legacy silhouette
            w_obs = _smooth(front_width_cm, front, front.y_at(nu))
        width_source = "torso_curve"
        if site in grid_widths:   # gradient-grid band reading (user's chest method)
            w_obs = grid_widths[site]
            width_source = "gradient_grid"
        if site == "hip":      # depth: widest of a small window (buttock / abdomen)
            ds = [d for d in (smooth_at(depth_cm_at, side.y_at(nu + k)) for k in np.linspace(-0.03, 0.03, 7)) if d]
            d_obs = max(ds) if ds else None
        else:
            d_obs = smooth_at(depth_cm_at, side.y_at(nu))
        if d_obs is None:
            d_obs = _smooth(side_depth_cm, side, side.y_at(nu))
        # loose top: shrink fabric widths/depths toward the landmark-anchored fitted
        # template (chest/waist; hip only when the top actually covers it)
        w_raw, w_loose_adj = loose_adjusted_width(w_obs, site, upper)
        d_raw, d_loose_adj = loose_adjusted_depth(d_obs, site, upper)
        if w_raw and d_raw:
            # Depth-vs-width sanity: at chest/waist/hip the front-back depth never
            # exceeds the (arm-removed) width in adults. A larger side reading is the
            # hanging arm/hand/pelvis extending the profile segment, not the torso.
            d_raw = min(d_raw, 1.02 * w_raw)
        site_yaw = region_yaw_deg(front, nu, lv["shoulder"], lv["hip_landmark"])
        damp = yaw_damping(site_yaw, t_yaw, p_yaw)
        w = correct_width(w_raw, d_raw, site_yaw, damping=damp) if w_raw else None
        if w:
            w = w * cos_spine
        d = correct_depth(d_raw, w, s_dev, damping=yaw_damping(s_dev)) if d_raw else None
        out["sites"][site] = {"width_cm": w, "depth_cm": d, "width_source": width_source,
                              "width_raw_cm": w_raw, "depth_raw_cm": d_raw,
                              "width_obs_cm": w_obs, "depth_obs_cm": d_obs,
                              "width_template_cm": upper_template_width_cm(upper, site),
                              "loose_adjusted": bool(w_loose_adj or d_loose_adj),
                              "yaw_deg_region": round(float(site_yaw), 1),
                              "yaw_damping": round(float(damp), 3),
                              "ellipse_circumference_cm": ellipse_circumference(w, d) if w and d else None,
                              "ellipse_yawcorr_cm": ellipse_circumference(w, d) if w and d else None,
                              "ellipse_raw_cm": ellipse_circumference(w_raw, d_raw) if w_raw and d_raw else None}
    out["shoulder_width_cm"] = shoulder_width_cm(front)
    _a, _b = front.lm[L_HIP], front.lm[R_HIP]
    out["hip_landmark_width_cm"] = float(
        np.linalg.norm(_b[:3] - _a[:3] if front.lm.shape[1] > 2 else _b[:2] - _a[:2])) * front.cm_per_px
    out["inseam_cm"], out["inseam_estimated"] = inseam_cm(front)
    out["thigh_cm"] = thigh_from_outfit(front, side, outfit, sdepth)
    if out["thigh_cm"] is None:
        out["thigh_cm"] = thigh_circumference_cm(front, side)
    out["thigh_reconstructed"] = bool(outfit.get("recon_source") != "observed")
    out["sleeve_length_cm"] = sleeve_length_cm(front)
    out["neck_raw_cm"] = neck_circumference_cm(front, side, lv)
    out["upper_arm_raw_cm"] = upper_arm_circumference_cm(front)
    out["upper_arm_obs_cm"] = out["upper_arm_raw_cm"]
    if out["upper_arm_raw_cm"] and upper.get("loose_upper"):
        # a baggy sleeve reads as a fat arm: blend its width toward the fitted-sleeve
        # template width (0.28 x shoulder-joint span), capped at a 20% shrink
        templ_w = SLEEVE_FITTED_RATIO * out["shoulder_width_cm"]
        w_arm = out["upper_arm_raw_cm"] / math.pi
        if w_arm > templ_w:
            w_new = max(w_arm - 0.5 * float(upper.get("blend_alpha", 0.0)) * (w_arm - templ_w), 0.80 * w_arm)
            out["upper_arm_raw_cm"] = float(w_new * math.pi)
    out["calf_raw_cm"] = calf_circumference_cm(front, side)
    out["torso_front_raw_cm"] = torso_front_length_cm(front, lv)
    out["outseam_raw_cm"] = outseam_cm(front, lv)
    # raw (pre-yaw-correction, loose-top-adjusted) chest width: on the 21 tape-measured
    # people it predicts the front-build tape better than the yaw-corrected width
    # (LOOCV 3.5 vs 5.1 cm), because MediaPipe landmark-z yaw is noisy and the full
    # correction amplifies width errors -- hence the damped correction above, kept as
    # its own feature (front_build_yawcorr_cm) for the model to weight as it learns fit.
    out["front_build_raw_cm"] = out["sites"]["chest"]["width_raw_cm"]
    out["front_build_yawcorr_cm"] = out["sites"]["chest"]["width_cm"]
    out["height_cm"] = front.height_cm
    # ---- diagnostics: which method produced each site (shown in the UI / used as features)
    site_methods = {}
    for site in ("chest", "underbust", "waist", "trouser_waist", "hip"):
        a, b = torso_method_at(torso, front.y_at(lv[site]))
        site_methods[site] = {"left": a, "right": b}
    outfit_summary = {k: outfit.get(k) for k in
                      ("garment", "loose_lower", "hem_y", "ankle_ratio", "triangle_index",
                       "template_excess", "recon_source", "thigh_width_recon_cm", "thigh_width_obs_cm")}
    outfit_summary["hem_nu"] = (round(float(front.nu(outfit["hem_y"])), 3) if outfit.get("hem_y") else None)
    out["outfit"] = outfit_summary
    upper_summary = {k: upper.get(k) for k in
                     ("garment", "loose_upper", "loose_score", "blend_alpha", "hem_strength",
                      "hem_below_hip", "hip_covered_by_top", "excess_chest", "excess_waist",
                      "taper_index", "sleeve_excess", "sleeve_width_cm",
                      "shoulder_silhouette_ratio", "shoulder_drop_cm",
                      "width_chest_obs_cm", "width_waist_obs_cm", "template_widths_cm", "shoulder_lm_cm")}
    upper_summary["hem_nu"] = (round(float(front.nu(upper["hem_y"])), 3) if upper.get("hem_y") else None)
    out["upper_outfit"] = upper_summary
    out["loose_upper"] = bool(upper.get("loose_upper"))
    out["diagnostics"] = {
        "torso": torso["diag"],
        "side_depth": sdepth["diag"],
        "site_methods": site_methods,
        "outfit": outfit_summary,
        "upper": upper_summary,
        "thigh_reconstructed": out["thigh_reconstructed"],
        "angle": {"front_yaw_deg": out["front_yaw_deg"], "torso_yaw_deg": out["torso_yaw_deg"],
                  "pelvis_yaw_deg": out["pelvis_yaw_deg"], "twist_deg": out["twist_deg"],
                  "side_deviation_deg": out["side_deviation_deg"],
                  "site_yaw_deg": {s: out["sites"][s]["yaw_deg_region"] for s in out["sites"]}},
    }
    # downsampled torso curve for the overlay picture (arms removed / filled torso)
    step = max(1, len(torso["ys"]) // 160)
    idx = range(0, len(torso["ys"]), step)
    out["torso_curves"] = {
        "ys": [int(torso["ys"][i]) for i in idx],
        "left": [int(round(torso["left"][i])) for i in idx],
        "right": [int(round(torso["right"][i])) for i in idx],
    }
    # gradient-grid chest bands (for the measurement-lines picture + diagnostics):
    # every scanned row's walls, the representative row, and the band width used.
    out["chest_grid"] = {
        "chest": {"band": chest_grid_band, "rep": _grid_rep(chest_grid_band),
                  "width_cm": grid_widths.get("chest")},
        "underbust": {"band": under_grid_band, "rep": _grid_rep(under_grid_band),
                      "width_cm": grid_widths.get("underbust")},
    }
    out["diagnostics"]["chest_grid"] = {
        "chest_rows": len(chest_grid_band), "underbust_rows": len(under_grid_band),
        "chest_width_cm": grid_widths.get("chest"), "underbust_width_cm": grid_widths.get("underbust"),
        "chest_source": out["sites"]["chest"]["width_source"],
        "underbust_source": out["sites"]["underbust"]["width_source"],
    }
    return out
