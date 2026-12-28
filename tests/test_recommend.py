"""Sizing + warehouse tests. No photos or ML needed:  python -m unittest tests.test_recommend -v"""
import tempfile
import unittest
from pathlib import Path
from app.sizing.recommend import load_charts, recommend, recommend_category
from app.sizing.warehouse import Warehouse

ROOT = Path(__file__).resolve().parents[1]
WH = Warehouse(ROOT / "products")
ERR = {"chest": 6.6, "shoulder_width": 2.0, "waist": 4.4, "trouser_waist": 4.4, "hip": 2.4}


def cat(res, name):
    return next(c for c in res if c["category"] == name)


class Sizing(unittest.TestCase):
    def test_male_shirt_L_with_neighbours(self):
        r = cat(recommend("male", {"chest": 106, "shoulder_width": 47, "trouser_waist": 80, "hip": 100}, {}, WH), "shirts")
        self.assertEqual(r["best"], "L")
        self.assertEqual([o["size"] for o in r["options"]], ["M", "L", "XL"])
        self.assertEqual([o["role"] for o in r["options"]][1], "recommended")
        self.assertTrue(all(o["in_stock"] and o["products"] for o in r["options"]))

    def test_out_of_stock_is_reported(self):
        r = cat(recommend("male", {"chest": 90, "shoulder_width": 43}, {}, WH), "tshirts")
        self.assertEqual(r["best"], "S")
        s = next(o for o in r["options"] if o["size"] == "S")
        self.assertFalse(s["in_stock"])
        self.assertTrue(any("out of stock" in n and "Closest available: M" in n for n in r["notes"]))

    def test_between_sizes_lowers_confidence(self):
        r = cat(recommend("male", {"chest": 102, "shoulder_width": 46}, ERR, WH), "shirts")
        self.assertGreaterEqual(len(r["candidates"]), 2)
        self.assertIn(r["confidence"], ("medium", "low"))

    def test_clear_case_is_high_confidence(self):
        r = cat(recommend("male", {"chest": 98, "shoulder_width": 45}, {"chest": 1.0}, WH), "shirts")
        self.assertEqual((r["best"], r["confidence"]), ("M", "high"))

    def test_female_trousers_numeric_sizes(self):
        r = cat(recommend("female", {"trouser_waist": 66, "hip": 92, "chest": 88, "waist": 68, "shoulder_width": 38}, {}, WH), "trousers")
        self.assertEqual(r["best"], "26")
        self.assertEqual([o["size"] for o in r["options"]], ["24", "26", "28"])

    def test_male_trousers_waist_in_inches(self):
        for waist_cm, size in ((71, "28"), (76, "30"), (82, "32"), (86, "34"), (92, "36")):
            r = cat(recommend("male", {"trouser_waist": waist_cm, "hip": 90 + (waist_cm - 71)}, {}, WH), "trousers")
            self.assertEqual(r["best"], size, waist_cm)

    def test_beyond_range_is_flagged(self):
        r = cat(recommend("male", {"chest": 140, "shoulder_width": 55}, {}, WH), "shirts")
        self.assertEqual(r["best"], "XXL")
        self.assertTrue(any("above our largest" in n for n in r["notes"]))
        self.assertEqual([o["size"] for o in r["options"]], ["XL", "XXL"])      # no size above XXL

    def test_female_xxl_out_of_stock(self):
        r = cat(recommend("female", {"chest": 110, "waist": 92, "shoulder_width": 45}, {}, WH), "shirts")
        self.assertEqual(r["best"], "XXL")
        self.assertFalse(r["options"][-1]["in_stock"])

    def test_missing_measurements_skip_category(self):
        res = recommend("male", {"chest": 100, "shoulder_width": 45}, {}, WH)
        self.assertEqual({c["category"] for c in res}, {"shirts", "tshirts"})    # no waist/hip -> no trousers


class WarehouseReader(unittest.TestCase):
    def test_tolerant_folder_names_and_files(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "Male" / "T-Shirts" / "m"
            p.mkdir(parents=True)
            (p / "blue_tee.jpg").write_bytes(b"x")
            (p / "notes.txt").write_bytes(b"x")
            items = Warehouse(d).products("male", "tshirts", "M")
            self.assertEqual([i["file"] for i in items], ["blue_tee.jpg", "notes.txt"])
            self.assertEqual([i["is_image"] for i in items], [True, False])
            self.assertTrue(items[0]["url"].startswith("/products/Male/T-Shirts/m/"))

    def test_measuring_system_layout_products_male(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "products-male" / "Trouser" / "30"
            p.mkdir(parents=True)
            (p / "chino.jpg").write_bytes(b"x")
            self.assertEqual([i["file"] for i in Warehouse(d).products("male", "trousers", "30")], ["chino.jpg"])
            self.assertEqual(Warehouse(d).products("female", "trousers", "30"), [])

    def test_missing_folders_mean_no_stock(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(Warehouse(d).products("male", "shirts", "M"), [])


if __name__ == "__main__":
    unittest.main()
