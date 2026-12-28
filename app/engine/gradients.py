"""Gradient (edge) maps of the person: what the system 'sees' at the body outline and clothing folds.

Used for (1) the outline-quality gate in vision.edge_alignment, (2) the picture shown to the user — built with
the reference recipe in gradients_measurements/ (Sobel horizontal gradient + Canny edges, which separate the
arm|torso wall from the outer silhouette far better than a magnitude map), and (3) the chest/underbust widths,
read from the gradient walls in the user's chest band (see find_chest_edges).
"""
import base64
import cv2
import numpy as np


def gradient_maps(view):
    """Scharr gradient magnitude (0..1) and direction (radians) of the grey photo."""
    g = cv2.cvtColor(cv2.GaussianBlur(view.image, (0, 0), 1.2), cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx, gy = cv2.Scharr(g, cv2.CV_32F, 1, 0), cv2.Scharr(g, cv2.CV_32F, 0, 1)
    mag = cv2.magnitude(gx, gy)
    return mag / max(1e-6, float(np.percentile(mag, 99.5))), np.arctan2(gy, gx)


def gradient_fields(view):
    """User's gradient recipe (gradients_measurements/gradient_analysis.md): Sobel x/y and
    Canny on a 5x5-blurred grey photo, kept in the 0..255 ``convertScaleAbs`` scale the
    chest code was tuned on, so its score thresholds (wall >= ~28, edge bonus at gx>=20)
    carry over. Returns dict(gx, gy, mag, mag_norm, edges) as 2-D arrays (gx/gy/mag/
    mag_norm 0..255 float32, edges bool). ``mag_norm`` is the full-image NORM_MINMAX
    magnitude the reference ``*_gradient_magnitude.png`` (and the chest code) uses."""
    gray = cv2.cvtColor(view.image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    return {
        "gx": np.clip(np.abs(gx), 0, 255).astype(np.float32),
        "gy": np.clip(np.abs(gy), 0, 255).astype(np.float32),
        "mag": np.clip(mag, 0, 255).astype(np.float32),
        "mag_norm": cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.float32),
        "edges": cv2.Canny(blurred, 40, 120) > 0,
    }


# Chest level + scan bands from gradients_measurements/chest_measurement.md: the chest
# band is 20-35% of the shoulder->hip torso height (its reported row is the median of
# the first samples, ~0.225) and the underbust band is 38-48% (centre ~0.43). The old
# fixed 0.36 chest level sat well below that band, toward the elbows.
CHEST_BAND = (0.20, 0.35)
UNDERBUST_BAND = (0.38, 0.48)
CHEST_LEVEL_FRAC = 0.225
UNDERBUST_LEVEL_FRAC = 0.43


def find_chest_edges(fields, row, center_x, shoulder_span, torso_left_limit=None,
                     torso_right_limit=None, min_offset_ratio=0.25,
                     max_offset_ratio=0.60, outer_clamp_pad=8):
    """Torso left/right walls at ``row`` — a faithful port of the user's
    ``find_chest_edges``/``pick_torso_wall`` (chest_measurement.md): strongly vertical
    gradient walls (score 0.7*|Gx| + 0.3*magnitude, +45 where a Canny edge coincides
    with |Gx| >= 20, best score must reach 28), searched 0.25-0.60 shoulder spans
    either side of the torso centre and clamped just outside the shoulder->hip joint
    line, so the wall found is the arm|torso edge, not the arm's outer silhouette.
    Returns (left_x, right_x) in px, or None."""
    gx_img, mag_img, edges = fields["gx"], fields.get("mag_norm", fields["mag"]), fields["edges"]
    h, w = gx_img.shape
    row = int(round(row))
    minimum_offset = int(shoulder_span * min_offset_ratio)
    maximum_offset = int(shoulder_span * max_offset_ratio)
    left_start = max(0, int(center_x - maximum_offset))
    left_end = min(w, int(center_x - minimum_offset))
    right_start = max(0, int(center_x + minimum_offset))
    right_end = min(w, int(center_x + maximum_offset))
    if torso_left_limit is not None:
        left_start = max(left_start, int(torso_left_limit - outer_clamp_pad))
    if torso_right_limit is not None:
        right_end = min(right_end, int(torso_right_limit + outer_clamp_pad))
    if not (0 <= row < h) or left_end <= left_start or right_end <= right_start:
        return None
    r0, r1 = max(0, row - 1), min(h, row + 2)

    def pick_torso_wall(x_start, x_end):
        gx_strip = np.mean(gx_img[r0:r1, x_start:x_end].astype(np.float32), axis=0)
        mag_strip = np.mean(mag_img[r0:r1, x_start:x_end].astype(np.float32), axis=0)
        score = 0.7 * gx_strip + 0.3 * mag_strip
        score = score + np.where(edges[row, x_start:x_end] & (gx_strip >= 20.0), 45.0, 0.0)
        if score.size == 0 or np.max(score) < 28.0:
            return None
        return int(x_start + int(np.argmax(score)))

    left_edge = pick_torso_wall(left_start, left_end)
    right_edge = pick_torso_wall(right_start, right_end)
    if left_edge is None or right_edge is None or right_edge <= left_edge:
        return None
    return left_edge, right_edge


def find_gradient_wall(fields, row, x0, x1):
    """Strongest vertical gradient wall in row ``row`` between x0..x1 (the user's
    ``pick_torso_wall`` from chest_measurement.md): score = 0.7*|Gx| + 0.3*magnitude,
    +45 where a Canny edge coincides with |Gx| >= 20. Rows row-1..row+1 are averaged.
    Returns (x, best_score); x is None when the best score is below the user's 28."""
    h, w = fields["gx"].shape
    row = int(round(row)); x0 = max(0, int(x0)); x1 = min(w, int(x1))
    if not (0 <= row < h) or x1 - x0 < 3:
        return None, 0.0
    r0, r1 = max(0, row - 1), min(h, row + 2)
    gx = np.mean(fields["gx"][r0:r1, x0:x1], axis=0)
    mag = np.mean(fields["mag"][r0:r1, x0:x1], axis=0)
    score = 0.7 * gx + 0.3 * mag
    edge_strip = np.any(fields["edges"][r0:r1, x0:x1], axis=0)
    score = score + np.where(edge_strip & (gx >= 20.0), 45.0, 0.0)
    best = int(np.argmax(score))
    return (x0 + best, float(score[best])) if score[best] >= 28.0 else (None, float(score[best]))


def edge_picture_b64(view, height_px=800):
    """Reference-style gradient picture (gradients_measurements/front_gradient_*.png):
    two panels of the person — left, the horizontal Sobel gradient |Gx| (vertical edges
    bright: outer silhouette AND the inner arm|torso wall the chest is read from);
    right, the Canny edges. Both black-background/white-edge like the reference images,
    cropped to the silhouette, with the silhouette outline in green so the outer edge
    can be told from the inner torso wall."""
    fields = gradient_fields(view)
    near = cv2.dilate(view.mask, np.ones((9, 9), np.uint8)) > 0
    ys, xs = np.where(near)
    pad = 20
    y0, y1 = max(0, ys.min() - pad), min(near.shape[0], ys.max() + pad)
    x0, x1 = max(0, xs.min() - pad), min(near.shape[1], xs.max() + pad)

    def panel(gray_u8, label):
        p = cv2.cvtColor(gray_u8[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
        p[~near[y0:y1, x0:x1]] = (24, 24, 24)
        cnts, _ = cv2.findContours(view.mask[y0:y1, x0:x1], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(p, cnts, -1, (80, 220, 80), 2)
        f = height_px / p.shape[0]
        p = cv2.resize(p, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        header = np.full((34, p.shape[1], 3), 24, np.uint8)
        cv2.putText(header, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
        return np.vstack([header, p])

    left = panel(np.clip(fields["gx"], 0, 255).astype(np.uint8), "Horizontal gradient |Gx|")
    right = panel((fields["edges"] * 255).astype(np.uint8), "Canny edges")
    sep = np.full((left.shape[0], 6, 3), 255, np.uint8)
    vis = np.hstack([left, sep, right])
    return base64.b64encode(cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()).decode("ascii")
