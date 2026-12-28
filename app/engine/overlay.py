"""Pictures for the page: the person isolated and scaled to their height, gradient edges, and measurement lines."""
import base64
import cv2
import numpy as np


def _b64(img, q=80):
    return base64.b64encode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()).decode("ascii")


def normalized_person(view, out_h=900):
    """Step 1 picture: only the person (background removed), cropped and scaled so the body is `out_h` px tall,
    with a ruler in real centimetres (the scale comes from the entered height)."""
    ys, xs = np.where(view.mask > 0)
    pad = int(0.04 * (view.bottom - view.top))
    y0, y1 = max(0, view.top - pad), min(view.mask.shape[0], view.bottom + pad)
    x0, x1 = max(0, xs.min() - pad), min(view.mask.shape[1], xs.max() + pad)
    img = np.full((y1 - y0, x1 - x0, 3), 58, np.uint8)
    m = view.mask[y0:y1, x0:x1] > 0
    img[m] = view.image[y0:y1, x0:x1][m]
    f = out_h / float(view.bottom - view.top)
    img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    top, bottom = int((view.top - y0) * f), int((view.bottom - y0) * f)
    cm_px = view.height_cm / float(bottom - top)
    for cm in range(0, int(view.height_cm) + 1, 10):                  # ruler: floor = 0 cm
        y = int(bottom - cm / cm_px)
        cv2.line(img, (0, y), (18 if cm % 50 else 34, y), (255, 255, 255), 2)
        if cm % 50 == 0:
            cv2.putText(img, str(cm), (38, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return _b64(img)


def lines_picture(view, levels, title, shoulder=None, height_px=800, torso_curves=None, grid_spans=None):
    """levels: list of (label, nu, dashed). shoulder: (row_nu, width_cm) draws the shoulder-width bar.
    torso_curves: optional reconstructed arm-removed torso outline (magenta); level lines then
    span the reconstructed torso edges actually measured, not the full arm-to-arm silhouette.
    grid_spans: optional {label: {'band': [(row,left,right),...], 'rep': (row,left,right)}}
    for sites read from the gradient grid (chest/underbust): the scanned band rows are
    drawn thin and the representative row thick green with red end dots, like the
    reference chest_edge_measurement.png, instead of spanning the torso curve."""
    img = view.image.copy()
    cnts, _ = cv2.findContours(view.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cnts, -1, (80, 220, 80), 3)
    if torso_curves and torso_curves.get("ys"):
        ys_c = torso_curves["ys"]
        for key in ("left", "right"):
            pts = np.array([[x, y] for x, y in zip(torso_curves[key], ys_c)], np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [pts], False, (255, 0, 255), 3)
    colours = [(0, 200, 255), (255, 160, 0), (255, 80, 200), (60, 130, 255), (200, 200, 0)]
    grid_spans = grid_spans or {}
    for g in grid_spans.values():
        for row, lx, rx in [(b["row"], b["left"], b["right"]) for b in g.get("band", [])]:
            cv2.line(img, (int(lx), int(row)), (int(rx), int(row)), (0, 170, 0), 1)
        if g.get("rep"):
            r = g["rep"]
            cv2.line(img, (int(r["left"]), int(r["row"])), (int(r["right"]), int(r["row"])), (0, 255, 0), 3)
            cv2.circle(img, (int(r["left"]), int(r["row"])), 5, (0, 0, 255), -1)
            cv2.circle(img, (int(r["right"]), int(r["row"])), 5, (0, 0, 255), -1)
    for i, (label, nu, dashed) in enumerate(levels):
        y = int(round(view.y_at(nu)))
        if label in grid_spans and grid_spans[label].get("rep"):
            r = grid_spans[label]["rep"]
            cv2.putText(img, label, (max(5, int(r["left"])), int(r["row"]) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)
            continue
        xs = np.where(view.mask[y] > 0)[0]
        if len(xs) == 0:
            continue
        c = colours[i % len(colours)]
        if torso_curves and torso_curves.get("ys"):
            j = int(np.argmin(np.abs(np.array(torso_curves["ys"]) - y)))
            x_a, x_b = int(torso_curves["left"][j]), int(torso_curves["right"][j])
        else:
            x_a, x_b = int(xs[0]) - 25, int(xs[-1]) + 25
        if dashed:
            for x in range(x_a, x_b, 24):
                cv2.line(img, (x, y), (min(x + 12, x_b), y), c, 3)
        else:
            cv2.line(img, (x_a, y), (x_b, y), c, 3)
        cv2.putText(img, label, (max(5, x_a), y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, c, 2, cv2.LINE_AA)
    if shoulder is not None:
        y = int(round(view.y_at(shoulder[0])))
        cx = int(np.mean(np.where(view.mask[y] > 0)[0])) if (view.mask[y] > 0).any() else img.shape[1] // 2
        half = int(shoulder[1] / view.cm_per_px / 2)
        cv2.line(img, (cx - half, y), (cx + half, y), (255, 255, 255), 4)
        cv2.circle(img, (cx - half, y), 8, (255, 255, 255), -1)
        cv2.circle(img, (cx + half, y), 8, (255, 255, 255), -1)
    cv2.line(img, (8, view.top), (8, view.bottom), (255, 255, 255), 3)
    cv2.putText(img, f"{view.height_cm:.0f} cm", (14, view.top + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, title, (14, img.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    f = height_px / img.shape[0]
    return _b64(cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), 78)


def frontalised_front(view, torso_yaw_deg=0.0, pelvis_yaw_deg=0.0, out_w=1000):
    """Square-on schematic of a turned front photo: spine deskewed upright, then each
    row stretched horizontally about the torso centre line by 1/cos(yaw) -- torso yaw
    at the shoulders tapering to pelvis yaw at the hips and back to 1.0 at the ankles.
    This UNDOES the foreshortening a turn causes, for visual checking only: a single
    photo cannot recover the hidden far side, so this is a warp, not a generated
    photo, and no measurement is read from these pixels (the analytic per-region
    yaw correction in measure.py does that job)."""
    from .pose_quality import frontal_stretch
    from .vision import L_ANK, L_HIP, L_SH, R_ANK, R_HIP, R_SH
    H, W = view.image.shape[:2]
    pad = int(0.22 * H)
    sh_mid = (view.lm[L_SH][:2] + view.lm[R_SH][:2]) / 2
    hip_mid = (view.lm[L_HIP][:2] + view.lm[R_HIP][:2]) / 2
    spine_deg = float(np.degrees(np.arctan2(hip_mid[0] - sh_mid[0], hip_mid[1] - sh_mid[1])))
    M = cv2.getRotationMatrix2D(tuple(hip_mid), -spine_deg, 1.0)
    M[0, 2] += pad; M[1, 2] += pad
    size = (W + 2 * pad, H + 2 * pad)
    img_up = cv2.warpAffine(view.image, M, size, borderValue=(58, 58, 58))
    mask_up = cv2.warpAffine(view.mask, M, size, flags=cv2.INTER_NEAREST, borderValue=0)

    def xf(p):
        return M[:, :2] @ np.asarray(p, float) + M[:, 2]

    lm_up = view.lm.copy()
    lm_up[:, 0] = [xf(p)[0] for p in view.lm[:, :2]]
    lm_up[:, 1] = [xf(p)[1] for p in view.lm[:, :2]]
    sh_c = (lm_up[L_SH][:2] + lm_up[R_SH][:2]) / 2
    hip_c = (lm_up[L_HIP][:2] + lm_up[R_HIP][:2]) / 2
    ank_c = (lm_up[L_ANK][:2] + lm_up[R_ANK][:2]) / 2
    st_torso, st_pelvis = frontal_stretch(torso_yaw_deg), frontal_stretch(pelvis_yaw_deg)
    st_max = max(st_torso, st_pelvis, 1.0)
    W2 = int(round(size[0] * st_max)) + 2 * pad
    pad_l = int((W2 - size[0]) / 2)

    def stretch_at(y):
        if y <= sh_c[1]:
            return st_torso
        if y <= hip_c[1]:
            t = (y - sh_c[1]) / max(1.0, hip_c[1] - sh_c[1])
            return st_torso + t * (st_pelvis - st_torso)
        if y <= ank_c[1]:       # legs keep the pelvis turn down to the knees, then ease out
            t = (y - hip_c[1]) / max(1.0, ank_c[1] - hip_c[1])
            return st_pelvis + min(1.0, t * 1.6) * (1.0 - st_pelvis)
        return 1.0

    def centre_at(y):
        if y <= hip_c[1]:
            t = min(1.0, max(0.0, (y - sh_c[1]) / max(1.0, hip_c[1] - sh_c[1])))
            return sh_c[0] + t * (hip_c[0] - sh_c[0])
        t = min(1.0, max(0.0, (y - hip_c[1]) / max(1.0, ank_c[1] - hip_c[1])))
        return hip_c[0] + t * (ank_c[0] - hip_c[0])

    xs_out = np.arange(W2, dtype=np.float32)
    map_x = np.empty((size[1], W2), np.float32)
    map_y = np.empty((size[1], W2), np.float32)
    for yy in range(size[1]):
        cx = centre_at(yy)
        st = stretch_at(yy)
        map_x[yy] = cx + (xs_out - (cx + pad_l)) / st
        map_y[yy] = yy
    img_fr = cv2.remap(img_up, map_x, map_y, cv2.INTER_LINEAR, borderValue=(58, 58, 58))
    mask_fr = cv2.remap(mask_up, map_x, map_y, cv2.INTER_NEAREST, borderValue=0)
    canvas = np.full(img_fr.shape, 58, np.uint8)   # person only: a warped background
    canvas[mask_fr > 0] = img_fr[mask_fr > 0]       # would look like a generated scene
    img_fr = canvas
    cnts, _ = cv2.findContours(mask_fr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img_fr, cnts, -1, (80, 220, 80), 3)
    yaw_txt = (f"FRONTALISED (schematic) - torso turned {abs(torso_yaw_deg):.0f} deg, "
               f"pelvis {abs(pelvis_yaw_deg):.0f} deg, stretched square-on")
    cv2.putText(img_fr, yaw_txt, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img_fr, "warp of your photo, not a generated photo - measurements use the geometric correction",
                (12, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)
    f = out_w / img_fr.shape[1]
    return _b64(cv2.resize(img_fr, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), 80)


# kept for older callers
def render(view, levels, title, height_px=800):
    return lines_picture(view, [(a, b, False) for a, b in levels], title, height_px=height_px)
