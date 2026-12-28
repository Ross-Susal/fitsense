"""Measurements -> size suggestions (best size, one down, one up) checked against warehouse stock."""
import json
from pathlib import Path

CHARTS_PATH = Path(__file__).with_name("size_charts.json")
_cache = {"mtime": None, "data": None}


def load_charts(path=CHARTS_PATH):
    m = Path(path).stat().st_mtime           # re-read when the file is edited (no server restart needed)
    if _cache["mtime"] != m:
        with open(path, encoding="utf-8") as fh:
            _cache["data"] = json.load(fh)
        _cache["mtime"] = m
    return _cache["data"]


def _score(values, chart, size):
    """Weighted mean of |value - centre of the size's range| / half-range (0 = dead centre)."""
    tot = wsum = 0.0
    for dim, w in chart["dims"].items():
        v = values.get(dim)
        if v is None:
            continue
        lo, hi = chart["sizes"][size][dim]
        tot += w * abs(v - (lo + hi) / 2) / ((hi - lo) / 2)
        wsum += w
    return tot / wsum if wsum else float("inf")


def best_size(values, chart):
    return min(chart["order"], key=lambda s: _score(values, chart, s))


FIT_EASE_CM = {"slim": -2.0, "regular": 0.0, "relaxed": 3.0}   # extra garment ease the user wants


def recommend_category(values, errors, chart, stock, fit="regular", category=""):
    ease = FIT_EASE_CM.get(fit, 0.0)
    if ease:
        values = {**values, **{d: values[d] + ease for d in ("chest", "waist", "trouser_waist") if values.get(d) is not None}}
    order = chart["order"]
    best = best_size(values, chart)
    primary = next(d for d, w in chart["dims"].items() if w == 1.0)

    # which sizes are still plausible if the main measurement is off by its typical error?
    cand = {best}
    err = errors.get(primary) or 0
    for delta in (-err, err):
        v2 = dict(values); v2[primary] = values[primary] + delta
        cand.add(best_size(v2, chart))
    cand = [s for s in order if s in cand]
    confidence = {1: "high", 2: "medium"}.get(len(cand), "low")

    i = order.index(best)
    picks = [(order[i - 1], "one size down (snugger)") if i > 0 else None,
             (best, "recommended"),
             (order[i + 1], "one size up (roomier)") if i < len(order) - 1 else None]
    options = []
    for p in picks:
        if p is None:
            continue
        size, role = p
        items = stock.get(size, [])
        options.append({"size": size, "role": role, "in_stock": bool(items), "products": items})

    notes = []
    lo, hi = chart["sizes"][best][primary]
    notes.append(f"Size {best} is made for a {primary.replace('_', ' ')} of {lo:g}-{hi:g} cm; yours is about {values[primary]:.0f} cm.")
    if len(cand) > 1:
        notes.append("You are between sizes " + " and ".join(cand) + ". Choose the smaller for a fitted look, the larger for a relaxed fit.")
    first, last = chart["sizes"][order[0]][primary], chart["sizes"][order[-1]][primary]
    if values[primary] < first[0] - 2:
        notes.append(f"Your measurement is below our smallest size ({order[0]}).")
    if values[primary] > last[1] + 2:
        notes.append(f"Your measurement is above our largest size ({order[-1]}).")
    available = [s for s in order if stock.get(s)]
    if not stock.get(best):
        near = sorted(available, key=lambda s: abs(order.index(s) - i))
        notes.append(f"Size {best} is out of stock." + (f" Closest available: {near[0]}." if near else " Nothing is in stock in this category."))
    if fit and fit != "regular":
        notes.append(f"Sized for a {fit} fit (about {abs(ease):.0f} cm {'less' if ease < 0 else 'more'} ease than regular).")
    # length guidance from the garment-relevant length measurements (not scored into size)
    if category in ("shirts", "tshirts"):
        bits = []
        if values.get("sleeve_length"):
            bits.append(f"sleeve (shoulder to wrist) ~{values['sleeve_length']:.0f} cm")
        if values.get("torso_length"):
            bits.append(f"torso front (neck to waist) ~{values['torso_length']:.0f} cm")
        if bits:
            notes.append("Length guide — " + ", ".join(bits) + ".")
    if category == "trousers":
        bits = []
        if values.get("outseam"):
            bits.append(f"outseam ~{values['outseam']:.0f} cm (waist to floor)")
        if values.get("inseam"):
            bits.append(f"inseam ~{values['inseam']:.0f} cm (crotch to floor)")
        if bits:
            notes.append("Leg-length guide — " + ", ".join(bits) + ". Choose the trouser length closest to your inseam/outseam.")
    return {"best": best, "confidence": confidence, "candidates": cand, "options": options, "notes": notes}


def recommend(gender, values, errors, warehouse, charts=None, fit="regular"):
    charts = charts or load_charts()
    out = []
    for cat, chart in charts[gender].items():
        missing = [d for d in chart["dims"] if values.get(d) is None]
        if len(missing) == len(chart["dims"]):
            continue
        stock = warehouse.stock(gender, cat, chart["order"])
        r = recommend_category(values, errors, chart, stock, fit=fit, category=cat)
        r.update(category=cat, label=chart["label"])
        out.append(r)
    return out
