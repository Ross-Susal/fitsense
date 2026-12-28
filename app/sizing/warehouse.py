"""Warehouse = folders:  products/<male|female>/<shirts|tshirts|trousers>/<size>/<product files>
(also accepted: <root>/products-male/Shirts/L/...  as used in the Measuring_system project)."""
import re
from pathlib import Path
from urllib.parse import quote

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
CATEGORY_ALIASES = {"shirts": {"shirts", "shirt"}, "tshirts": {"tshirts", "tshirt", "tees", "tee"},
                    "trousers": {"trousers", "trouser", "pants"}}


def _norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


class Warehouse:
    def __init__(self, root):
        self.root = Path(root)

    def _child(self, parent, wanted_norms):
        if not parent or not parent.is_dir():
            return None
        for c in sorted(parent.iterdir()):
            if c.is_dir() and _norm(c.name) in wanted_norms:
                return c
        return None

    def category_dir(self, gender, category):
        g = self._child(self.root, {_norm(gender), "products" + _norm(gender)})   # products/male  or  products-male
        return self._child(g, CATEGORY_ALIASES.get(category, {_norm(category)}))

    def products(self, gender, category, size):
        cat = self.category_dir(gender, category)
        folder = self._child(cat, {_norm(size)})
        if not folder:
            return []
        items = []
        for f in sorted(folder.iterdir()):
            if f.is_file() and not f.name.startswith("."):
                rel = f.relative_to(self.root).as_posix()
                items.append({"name": f.stem.replace("_", " ").replace("-", " ").title(),
                              "file": f.name, "is_image": f.suffix.lower() in IMAGE_EXT,
                              "url": "/products/" + quote(rel)})
        return items

    def stock(self, gender, category, order):
        """{size: [products]} for every size in `order` (empty list = out of stock / folder missing)."""
        return {s: self.products(gender, category, s) for s in order}
