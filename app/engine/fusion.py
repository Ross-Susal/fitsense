"""Body shape from the photo measurements only (no lookup table / Excel sheet).

Steps (all ratios unitless):
  1. Take the waist/hip and chest/hip ratios of the final measurements.
  2. Compare them with each archetype shape's reference ratios (below) and
     turn the distances into a probability per shape (Gaussian kernel),
     not a hard label.
No absolute centimetre values are taken from any table: height/weight enter
the measurements themselves via the learned model / photo scaling, and the
shape here is purely a statement about proportions in the photos.
"""
import math

SHAPE_TEXT = {
    "Rectangle": "Shoulders, waist and hips are of similar width, with little waist definition.",
    "Inverted Triangle": "Shoulders / chest broader than the hips.",
    "Trapezoid": "Broad shoulders tapering to a moderately narrower waist and hips.",
    "Apple / Oval": "Fuller middle; the waist is about as wide as the chest and hips.",
    "Triangle / Pear": "Hips wider than the shoulders / chest.",
    "Pear / Triangle": "Hips wider than the shoulders / chest.",
    "Hourglass": "Chest and hips similar with a clearly narrower waist.",
}

# Reference (waist/hip, chest/hip) ratios per archetype shape.
SHAPE_RATIOS = {
    "male": {
        "Rectangle": (0.88, 1.01),
        "Inverted Triangle": (0.84, 1.10),
        "Trapezoid": (0.86, 1.06),
        "Apple / Oval": (1.00, 1.03),
        "Triangle / Pear": (0.88, 0.91),
    },
    "female": {
        "Rectangle": (0.86, 0.98),
        "Hourglass": (0.73, 0.97),
        "Inverted Triangle": (0.83, 1.08),
        "Pear / Triangle": (0.70, 0.87),
        "Apple / Oval": (0.93, 1.01),
    },
}

RATIO_SD = 0.06   # photo ratio uncertainty (measurement error + shape overlap)


def shape_posterior(sex, chest, waist, hip):
    """Probability per shape from the chest/waist/hip measurements (cm)."""
    if not chest or not waist or not hip or hip <= 0:
        return {}
    r = (waist / hip, chest / hip)
    logp = {}
    for s, rs in SHAPE_RATIOS[sex].items():
        logp[s] = -0.5 * ((r[0] - rs[0]) / RATIO_SD) ** 2 - 0.5 * ((r[1] - rs[1]) / RATIO_SD) ** 2
    top = max(logp.values())
    pr = {s: math.exp(v - top) for s, v in logp.items()}
    total = sum(pr.values())
    return {s: p / total for s, p in pr.items()}


def classify_body_shape(sex, chest, waist, hip):
    """Top shape + full probability list (same shape as the old table version), or None."""
    post = shape_posterior(sex, chest, waist, hip)
    if not post:
        return None
    ranked = sorted(({"shape": s, "p": round(p, 3), "text": SHAPE_TEXT.get(s, "")} for s, p in post.items()),
                    key=lambda d: -d["p"])
    return {"top": ranked[0]["shape"], "p": ranked[0]["p"], "text": ranked[0]["text"],
            "all": ranked, "certain": ranked[0]["p"] >= 0.6}
