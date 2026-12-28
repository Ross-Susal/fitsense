"""Pose landmarks + body silhouette extraction.

Pose  : MediaPipe PoseLandmarker (heavy model). Landmarks carry the depth (z)
        coordinate as well as x/y, which pose_quality.py uses to estimate how
        squarely the person faces the camera (yaw) and correct widths for it.
Mask  : MediaPipe's own neural segmentation mask is PRIMARY on tested versions
        (see TESTED_VERSIONS: it was verified to work in this environment, and
        unlike landmark-seeded GrabCut it does not leak into beds / patterned
        wallpaper in real home photos). Newer MediaPipe builds can hard-crash
        (C++ abort, uncatchable in Python) when the mask is read via
        numpy_view(), so on untested versions the mask is skipped entirely
        and landmark-seeded GrabCut is used. FITSENSE_FORCE_NEURAL_MASK=1
        overrides the guard. GrabCut is also the fallback when the mask is
        missing or degenerate.
"""
import io
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np


log = logging.getLogger(__name__)

# MediaPipe versions whose segmentation-mask reading (numpy_view) is tested.
# Reading the mask on other builds can abort the process at C++ level.
TESTED_VERSIONS = ("0.10.21",)

_NEURAL_MASK_SKIP_WARNED = False


def neural_mask_allowed(version, force=False):
    """Pure guard: may the neural mask be read on this MediaPipe version?"""
    return bool(force or str(version).strip() in TESTED_VERSIONS)


def _neural_mask_allowed(version=None):
    """Guard with env override + one-time warning. `version` defaults to the
    installed MediaPipe version; tests can pass an explicit version."""
    force = os.environ.get("FITSENSE_FORCE_NEURAL_MASK") == "1"
    if version is None:
        import mediapipe as mp
        version = getattr(mp, "__version__", "")
    allowed = neural_mask_allowed(version, force)
    if not allowed:
        global _NEURAL_MASK_SKIP_WARNED
        if not _NEURAL_MASK_SKIP_WARNED:
            _NEURAL_MASK_SKIP_WARNED = True
            log.warning(
                "MediaPipe %s is not a tested version for neural-mask reading; "
                "skipping the neural mask and using GrabCut segmentation. "
                "Set FITSENSE_FORCE_NEURAL_MASK=1 to override.", version)
    return allowed


class PhotoError(ValueError):
    """A problem with the user's photo that the user can fix (message is shown to them)."""

MODEL_NAME = "pose_landmarker_heavy.task"

NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 0, 11, 12, 13, 14, 15, 16
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK = 23, 24, 25, 26, 27, 28
L_HEEL, R_HEEL, L_FOOT, R_FOOT = 29, 30, 31, 32


@dataclass
class View:
    image: np.ndarray          # BGR, working resolution
    mask: np.ndarray           # uint8 0/255
    lm: np.ndarray             # (33, 4) pixel x, y, z (x-scaled), visibility
    top: int                   # head-top row
    bottom: int                # sole row
    cm_per_px: float
    height_cm: float
    mask_source: str = "grabcut"   # "mediapipe" (neural mask) or "grabcut" (fallback)

    def nu(self, y):           # 0 at the floor, 1 at the head top
        return (self.bottom - y) / float(self.bottom - self.top)

    def y_at(self, nu):
        return self.bottom - nu * (self.bottom - self.top)


def _find_model(explicit=None):
    root = Path(__file__).resolve().parents[2]
    cands = ([Path(explicit)] if explicit else []) + (
        [Path(os.environ["FITSENSE_MODEL"])] if os.environ.get("FITSENSE_MODEL") else []) + [
        root / "models" / MODEL_NAME, Path.cwd() / "models" / MODEL_NAME, Path.cwd() / MODEL_NAME]
    for p in cands:
        if p.exists():
            return str(p)
    raise FileNotFoundError(f"{MODEL_NAME} not found. Put it in the project's models/ folder.")


_LANDMARKER, _LANDMARKER_PATH, _LOCK = None, None, threading.Lock()


def _get_landmarker(model_path=None):
    """One shared PoseLandmarker (loading the 30 MB model per request would be slow)."""
    global _LANDMARKER, _LANDMARKER_PATH
    path = _find_model(model_path)
    if _LANDMARKER is None or _LANDMARKER_PATH != path:
        from mediapipe.tasks import python as P
        from mediapipe.tasks.python import vision as V
        def _opts(base_options):
            return V.PoseLandmarkerOptions(
                base_options=base_options,
                running_mode=V.RunningMode.IMAGE, output_segmentation_masks=True,
                min_pose_detection_confidence=0.5)
        try:
            landmarker = V.PoseLandmarker.create_from_options(_opts(P.BaseOptions(model_asset_path=path)))
        except RuntimeError:
            # MediaPipe's native loader cannot open files under non-ASCII paths
            # (e.g. the en-dash in "FitSense – ..."): it mangles the name and fails
            # with "Unable to open file". Handing it the bytes avoids the path entirely.
            landmarker = V.PoseLandmarker.create_from_options(
                _opts(P.BaseOptions(model_asset_buffer=Path(path).read_bytes())))
        _LANDMARKER, _LANDMARKER_PATH = landmarker, path
    return _LANDMARKER


def load_image(src):
    """Read a photo from a path or raw bytes, honouring the phone's EXIF rotation."""
    from PIL import Image, ImageOps
    try:
        im = Image.open(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src)
        im = ImageOps.exif_transpose(im).convert("RGB")
    except Exception as e:
        raise PhotoError("Could not read this file as an image. Please upload a JPG or PNG photo.") from e
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def detect_person(bgr, model_path=None):
    """One MediaPipe pass -> (landmarks (33,4) px x/y, x-scaled z, visibility, seg-mask float array or None)."""
    import mediapipe as mp
    rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    with _LOCK:
        res = _get_landmarker(model_path).detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not res.pose_landmarks:
        raise PhotoError("No person was detected. Please use a clear, full-body photo with one person in it.")
    h, w = bgr.shape[:2]
    lm = np.array([[l.x * w, l.y * h, l.z * w, l.visibility] for l in res.pose_landmarks[0]])
    seg = None
    if res.segmentation_masks and _neural_mask_allowed(getattr(mp, "__version__", "")):
        try:
            seg = np.asarray(res.segmentation_masks[0].numpy_view(), dtype=np.float32)
            if seg.shape != (h, w):
                seg = cv2.resize(seg, (w, h), interpolation=cv2.INTER_LINEAR)
        except Exception:
            seg = None                       # some MediaPipe builds expose no readable mask: fall back
    return lm, seg


def detect_pose(bgr, model_path=None):
    """Back-compatible wrapper: landmarks only, now (33,4) with depth in column 2."""
    return detect_person(bgr, model_path)[0]


def _line_mask(shape, pts, thickness):
    m = np.zeros(shape, np.uint8)
    for a, b in pts:
        cv2.line(m, tuple(int(v) for v in a), tuple(int(v) for v in b), 255, int(max(1, thickness)))
    return m


def segment_person(bgr, lm, iters=6, prob_scale=1.0, near_scale=1.0):
    """Landmark-seeded GrabCut. Works for plain or lightly textured backgrounds."""
    H, W = bgr.shape[:2]
    scale = 1000.0 / max(H, W)
    small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sl = lm[:, :2] * scale
    s = np.linalg.norm(sl[NOSE] - (sl[L_ANK] + sl[R_ANK]) / 2)       # nose-to-ankle, px
    sh_mid, hip_mid = (sl[L_SH] + sl[R_SH]) / 2, (sl[L_HIP] + sl[R_HIP]) / 2
    sh_w = np.linalg.norm(sl[L_SH] - sl[R_SH])

    skeleton = [(L_SH, R_SH), (L_SH, L_EL), (L_EL, L_WR), (R_SH, R_EL), (R_EL, R_WR),
                (L_HIP, R_HIP), (L_HIP, L_KNEE), (L_KNEE, L_ANK), (R_HIP, R_KNEE),
                (R_KNEE, R_ANK), (L_ANK, L_FOOT), (R_ANK, R_FOOT), (L_ANK, L_HEEL), (R_ANK, R_HEEL)]
    segs = [(sl[a], sl[b]) for a, b in skeleton] + [(sh_mid, hip_mid), (sl[NOSE], sh_mid)]

    sure_fg = _line_mask(small.shape[:2], segs, 0.012 * s)
    torso_poly = np.array([sl[L_SH], sl[R_SH], sl[R_HIP], sl[L_HIP]], np.int32)
    cv2.fillPoly(sure_fg, [torso_poly], 255)
    sure_fg = cv2.erode(sure_fg, np.ones((5, 5), np.uint8))
    prob_fg = _line_mask(small.shape[:2], segs, 0.10 * s * prob_scale)
    cv2.circle(prob_fg, tuple(int(v) for v in sl[NOSE]), int(0.075 * s), 255, -1)
    near = _line_mask(small.shape[:2], segs, max(0.30 * s, 1.6 * sh_w) * near_scale)
    cv2.circle(near, tuple(int(v) for v in sl[NOSE]), int(0.2 * s), 255, -1)

    gc = np.full(small.shape[:2], cv2.GC_BGD, np.uint8)
    gc[near > 0] = cv2.GC_PR_BGD
    gc[prob_fg > 0] = cv2.GC_PR_FGD
    gc[sure_fg > 0] = cv2.GC_FGD
    bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.setRNGSeed(0)       # GrabCut's k-means uses a global RNG: without this the result depends on earlier calls
    cv2.grabCut(small, gc, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    m = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n > 1:
        keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = np.where(lab == keep, 255, 0).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    inv = cv2.bitwise_not(m)                                  # fill interior holes only
    n, lab, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if x > 0 and y > 0 and x + w < m.shape[1] and y + h < m.shape[0] and a < 0.02 * m.size:
            m[lab == i] = 255
    m = cv2.GaussianBlur(m, (0, 0), 1.2)
    m = np.where(m > 127, 255, 0).astype(np.uint8)

    # Foot clamp: below the ankles keep only pixels near the foot landmarks, so floor
    # reflections / shadows can never extend the silhouette (and corrupt the height scale).
    foot = _line_mask(small.shape[:2],
                      [(sl[L_ANK], sl[L_HEEL]), (sl[L_HEEL], sl[L_FOOT]), (sl[L_ANK], sl[L_FOOT]),
                       (sl[R_ANK], sl[R_HEEL]), (sl[R_HEEL], sl[R_FOOT]), (sl[R_ANK], sl[R_FOOT])],
                      0.09 * s)
    ankle_y = int(min(sl[L_ANK][1], sl[R_ANK][1]))
    below = np.zeros_like(m)
    below[ankle_y:, :] = 255
    m[(below > 0) & (foot == 0)] = 0
    return cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)


def _foot_clamp(m, lm):
    """Below the ankles keep only pixels near the foot landmarks (shadows/reflections
    must never extend the silhouette and corrupt the height scale). lm is full-res."""
    s = np.linalg.norm(lm[NOSE][:2] - (lm[L_ANK][:2] + lm[R_ANK][:2]) / 2)
    if s <= 0:
        return m
    foot = _line_mask(m.shape[:2],
                      [(lm[L_ANK][:2], lm[L_HEEL][:2]), (lm[L_HEEL][:2], lm[L_FOOT][:2]), (lm[L_ANK][:2], lm[L_FOOT][:2]),
                       (lm[R_ANK][:2], lm[R_HEEL][:2]), (lm[R_HEEL][:2], lm[R_FOOT][:2]), (lm[R_ANK][:2], lm[R_FOOT][:2])],
                      0.09 * s)
    ankle_y = int(min(lm[L_ANK][1], lm[R_ANK][1]))
    out = m.copy()
    out[ankle_y:, :][foot[ankle_y:, :] == 0] = 0
    return out


def mask_from_segmentation(seg, lm):
    """Neural MediaPipe mask -> clean binary person mask, or None if degenerate."""
    if seg is None:
        return None
    m = np.where(seg > 0.5, 255, 0).astype(np.uint8)
    frac = float((m > 0).mean())
    if not 0.03 <= frac <= 0.75:              # empty, inverted or whole-image masks are useless
        return None
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n > 1:
        keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[keep, cv2.CC_STAT_AREA] < 0.5 * stats[1:, cv2.CC_STAT_AREA].sum():
            return None                       # person split into fragments: not trustworthy
        m = np.where(lab == keep, 255, 0).astype(np.uint8)
    inv = cv2.bitwise_not(m)                                 # fill interior holes only
    n, lab, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if x > 0 and y > 0 and x + w < m.shape[1] and y + h < m.shape[0] and a < 0.02 * m.size:
            m[lab == i] = 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    m = _foot_clamp(m, lm)
    return m


def analyse_bgr(bgr, height_cm, work_height=1600, model_path=None):
    f = work_height / bgr.shape[0]
    if abs(f - 1) > 0.02:
        bgr = cv2.resize(bgr, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    lm, seg = detect_person(bgr, model_path)
    mask = mask_from_segmentation(seg, lm)
    source = "mediapipe"
    if mask is None:                          # neural mask unavailable/degenerate: GrabCut fallback
        mask, source = segment_person(bgr, lm), "grabcut"
    top, bottom = _robust_extent(mask, lm)
    return View(bgr, mask, lm, top, bottom, height_cm / float(bottom - top), height_cm, source)


def analyse_view(path, height_cm, work_height=1600, model_path=None):
    return analyse_bgr(load_image(path), height_cm, work_height, model_path)


def _row_width(mask, y):
    xs = np.where(mask[y] > 0)[0]
    return 0 if len(xs) == 0 else int(xs[-1] - xs[0] + 1)


def _robust_extent(mask, lm):
    """Head-top and sole rows that ignore thin slivers (noise / compression artefacts / hair wisps).

    The height scale of the whole measurement comes from these two rows, so they must be stable.
    A row only counts if the silhouette there is at least 35% as wide as the head (top) or
    35% as wide as the narrowest foot span (bottom).
    """
    rows = np.where(mask.any(axis=1))[0]
    top, bottom = int(rows[0]), int(rows[-1])
    nose_y = int(lm[NOSE][1])
    head_w = max(1, _row_width(mask, min(max(nose_y, top), bottom)))
    for y in range(top, nose_y):
        if _row_width(mask, y) >= 0.35 * head_w:
            top = y
            break
    foot_y = int(max(lm[L_HEEL][1], lm[R_HEEL][1]))
    ref_w = max(1, int(np.median([_row_width(mask, y) for y in range(max(top, foot_y - 6), min(bottom, foot_y + 6) + 1)] or [1])))
    for y in range(bottom, foot_y - 1, -1):
        if _row_width(mask, y) >= 0.35 * ref_w:
            bottom = y
            break
    return top, bottom


def check_full_body(view):
    """Raise ValueError unless the whole body (head to feet) is inside the photo.

    The height scale only works for full-body photos; on a cropped photo the numbers come out
    far too big without any error, so we refuse the photo instead.
    Geometry only: pose-landmark visibility is unreliable (it is low for a foot hidden behind the
    other in a side view, and high for feet that are not in the photo at all).
    """
    H = view.image.shape[0]
    if view.bottom >= H - 3:
        raise PhotoError("Feet are cut off at the bottom of the photo. Please send a full-body photo, head to feet, standing straight.")
    if view.top <= 2:
        raise PhotoError("The top of the head is cut off. Please step back so the whole body fits in the photo.")


MIN_EDGE_ALIGNMENT = float(os.environ.get("FITSENSE_MIN_EDGE", 0.93))


def edge_alignment(view):
    """Share (0..1) of the silhouette outline that lies on a real edge in the photo.

    On a plain wall the cut-out follows the clothes/skin edge (0.94-1.00 on the test photos). On a cluttered
    background the cut-out cuts through the body and the value drops (0.86-0.91 on the stress tests), which
    caused 7-18 cm errors, so such photos are refused. Heuristic: tuned on 10 plain photos and synthetic clutter.
    """
    g = cv2.cvtColor(cv2.GaussianBlur(view.image, (0, 0), 1.5), cv2.COLOR_BGR2GRAY)
    mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    mag = cv2.dilate(mag, np.ones((7, 7), np.uint8))                    # tolerate +-3 px
    cnts, _ = cv2.findContours(view.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts = max(cnts, key=len)[:, 0, :]
    return float(np.mean(mag[pts[:, 1], pts[:, 0]] > 25))
