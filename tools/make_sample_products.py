"""Create the TEST warehouse: placeholder product images in products/<gender>/<category>/<size>/.
Two sizes are left empty on purpose (male T-shirts S, female shirts XXL) to demo 'out of stock'.
Run:  python tools/make_sample_products.py"""
import json
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
with open(ROOT / "app" / "sizing" / "size_charts.json", encoding="utf-8") as fh:
    charts = json.load(fh)
EMPTY = {("male", "tshirts", "S"), ("female", "shirts", "XXL")}
NAMES = {"shirts": [("Classic Oxford Shirt", (70, 110, 170)), ("Linen Summer Shirt", (190, 170, 130))],
         "tshirts": [("Everyday Cotton Tee", (60, 60, 70)), ("Crew Neck Tee", (170, 70, 70))],
         "trousers": [("Slim Chino", (150, 130, 100)), ("Tailored Trouser", (50, 55, 70))]}


def card(path, title, size, gender, category, colour):
    im = Image.new("RGB", (400, 500), (245, 245, 245))
    d = ImageDraw.Draw(im)
    if category == "trousers":
        d.polygon([(130, 90), (270, 90), (300, 440), (215, 440), (200, 200), (185, 440), (100, 440)], fill=colour)
    else:
        d.polygon([(130, 90), (270, 90), (350, 170), (310, 215), (285, 185), (285, 400), (115, 400), (115, 185),
                   (90, 215), (50, 170)], fill=colour)
    d.text((20, 430), title, fill=(30, 30, 30))
    d.text((20, 450), f"{gender} / {category} / size {size}", fill=(90, 90, 90))
    d.text((20, 470), "PLACEHOLDER IMAGE", fill=(160, 0, 0))
    im.save(path, quality=88)


n = 0
for gender, cats in charts.items():
    if gender.startswith("_"):
        continue
    for cat, chart in cats.items():
        for size in chart["order"]:
            folder = ROOT / "products" / gender / cat / size
            folder.mkdir(parents=True, exist_ok=True)
            if (gender, cat, size) in EMPTY:
                continue
            for title, colour in NAMES[cat]:
                card(folder / f"{title.replace(' ', '_')}.jpg", title, size, gender, cat, colour)
                n += 1
print(f"created {n} placeholder product images in {ROOT / 'products'}")
