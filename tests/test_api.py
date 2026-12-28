"""End-to-end API tests (needs sample photos).  Set FITSENSE_TEST_PHOTOS=<folder with Man1f.png, Man1s.png, Women2f.png, Women2s.png>
or put them in tests/photos/.   python -m unittest tests.test_api -v"""
import io
import os
import unittest
from pathlib import Path
import cv2
from PIL import Image

PHOTOS = Path(os.environ.get("FITSENSE_TEST_PHOTOS", Path(__file__).parent / "photos"))
HAVE = all((PHOTOS / n).exists() for n in ("Man1f.png", "Man1s.png", "Women2f.png", "Women2s.png"))


def _read(n):
    return (PHOTOS / n).read_bytes()


@unittest.skipUnless(HAVE, "sample photos not found (see docstring)")
class Api(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["NO_BROWSER"] = "1"
        from app.server import create_app
        cls.c = create_app().test_client()

    def post(self, front, side, **form):
        data = {"height_cm": "175", "weight_kg": "70", "gender": "male", **form}
        if front is not None: data["front"] = (io.BytesIO(front), "front.png")
        if side is not None: data["side"] = (io.BytesIO(side), "side.png")
        return self.c.post("/api/analyze", data=data, content_type="multipart/form-data")

    def test_pages_and_health(self):
        self.assertIn(b"FitSense", self.c.get("/").data)
        self.assertEqual(self.c.get("/static/app.js").status_code, 200)
        self.assertEqual(self.c.get("/api/health").json["status"], "ok")

    def test_male_full_flow(self):
        r = self.post(_read("Man1f.png"), _read("Man1s.png"))
        self.assertEqual(r.status_code, 200, r.json)
        j = r.json
        for k in ("shoulder_width", "chest", "waist", "trouser_waist", "hip", "inseam"):
            self.assertIn(k, j["measurements"])
        self.assertTrue(60 < j["measurements"]["waist"]["cm"] < 120)
        self.assertEqual({c["category"] for c in j["recommendations"]}, {"shirts", "tshirts", "trousers"})
        shirts = next(c for c in j["recommendations"] if c["category"] == "shirts")
        self.assertIn(shirts["best"], ("S", "M", "L"))
        self.assertTrue(any(o["role"] == "recommended" for o in shirts["options"]))
        url = next(p["url"] for o in shirts["options"] for p in o["products"])
        self.assertEqual(self.c.get(url).status_code, 200)
        for k in ("person_front", "edges_side", "lines_front"):
            self.assertIn(k, j["overlays"])
        self.assertIsNotNone(j["body_shape"]); self.assertTrue(j["prior_applied"])
        self.assertAlmostEqual(sum(x["p"] for x in j["body_shape"]["all"]), 1.0, delta=0.02)
        for k in ("neck", "upper_arm", "calf"):
            self.assertIn(k, j["measurements"])
        w = j["measurements"]["waist"]
        self.assertTrue(min(w["photo_cm"], w["prior_cm"]) - 0.1 <= w["cm"] <= max(w["photo_cm"], w["prior_cm"]) + 0.1)

    def test_female_uses_female_products(self):
        r = self.post(_read("Women2f.png"), _read("Women2s.png"), height_cm="160", weight_kg="60", gender="female")
        self.assertEqual(r.status_code, 200, r.json)
        trousers = next(c for c in r.json["recommendations"] if c["category"] == "trousers")
        self.assertIn(trousers["best"], ("24", "26", "28", "30", "32"))
        self.assertTrue(all("/female/" in p["url"] for o in trousers["options"] for p in o["products"]))
        self.assertEqual(r.json["measurements"]["chest"]["label"], "Bust")

    def test_dataset_can_be_switched_off(self):
        r = self.post(_read("Man1f.png"), _read("Man1s.png"), use_prior="0")
        self.assertEqual(r.status_code, 200, r.json)
        self.assertEqual(r.json["measurements"]["waist"]["cm"], r.json["measurements"]["waist"]["photo_cm"])

    def test_out_of_table_range_uses_photo_only(self):
        r = self.post(_read("Man1f.png"), _read("Man1s.png"), weight_kg="45")      # BMI 14.7: outside the table
        self.assertEqual(r.status_code, 200, r.json)
        self.assertFalse(r.json["prior_applied"])
        self.assertTrue(any("outside the range" in n for n in r.json["notes"]))

    def test_swapped_photos_rejected(self):
        r = self.post(_read("Man1s.png"), _read("Man1f.png"))
        self.assertEqual(r.status_code, 422)
        self.assertIn("side view", r.json["error"])

    def test_cropped_photo_rejected(self):
        im = cv2.imread(str(PHOTOS / "Man1f.png"))
        ok, buf = cv2.imencode(".png", im[: int(0.55 * im.shape[0])])
        r = self.post(buf.tobytes(), _read("Man1s.png"))
        self.assertEqual(r.status_code, 422)
        self.assertIn("full-body", r.json["error"])

    def test_cluttered_background_still_segmented(self):
        """v2: the neural segmentation mask handles cluttered backgrounds (the 21 training
        photos are all cluttered bedrooms), so synthetic clutter rectangles no longer cause
        rejection — the old GrabCut edge gate (0.93) is gone; rejection now requires the
        outline to be untraceable (<0.80 edge alignment)."""
        import numpy as np
        from app.engine.vision import analyse_bgr, load_image
        rng = np.random.default_rng(1)

        def clutter(img, mask):
            h, w = img.shape[:2]
            bg = np.full((h, w, 3), (170, 160, 150), np.uint8)
            for _ in range(40):
                x, y, a, b = rng.integers(0, w), rng.integers(0, h), rng.integers(60, 320), rng.integers(60, 420)
                cv2.rectangle(bg, (x, y), (min(w, x + a), min(h, y + b)), tuple(int(c) for c in rng.integers(30, 230, 3)), -1)
            bg = np.clip(bg.astype(np.int16) + rng.normal(0, 10, bg.shape), 0, 255).astype(np.uint8)
            k = cv2.GaussianBlur(cv2.erode(mask, np.ones((3, 3), np.uint8)), (0, 0), 1.2).astype(np.float32)[..., None] / 255
            return cv2.imencode(".png", (img * k + bg * (1 - k)).astype(np.uint8))[1].tobytes()
        fv = analyse_bgr(load_image(PHOTOS / "Man1f.png"), 175)
        sv = analyse_bgr(load_image(PHOTOS / "Man1s.png"), 175)
        r = self.post(clutter(fv.image, fv.mask), clutter(sv.image, sv.mask))
        self.assertEqual(r.status_code, 200, r.json)
        self.assertIn("waist", r.json["measurements"])

    def test_bad_inputs(self):
        f, s = _read("Man1f.png"), _read("Man1s.png")
        self.assertEqual(self.post(f, s, gender="").status_code, 400)
        self.assertEqual(self.post(f, s, height_cm="90").status_code, 400)
        self.assertEqual(self.post(f, s, weight_kg="abc").status_code, 400)
        self.assertEqual(self.post(f, None).status_code, 400)
        r = self.post(b"not an image", s)
        self.assertEqual(r.status_code, 422)

    def test_phone_exif_rotation_is_honoured(self):
        from app.engine.vision import load_image
        im = Image.open(PHOTOS / "Man1f.png").convert("RGB")
        stored = im.rotate(90, expand=True)                      # how a phone may store a portrait photo
        exif = Image.Exif(); exif[274] = 6                       # 'rotate 90 CW to display'
        buf = io.BytesIO(); stored.save(buf, "JPEG", exif=exif)
        self.assertEqual(load_image(buf.getvalue()).shape[:2], (im.height, im.width))

    def test_recommend_endpoint(self):
        ok = self.c.post("/api/recommend", json={"gender": "male", "values": {"chest": 106, "shoulder_width": 47}})
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(ok.json["recommendations"][0]["best"], "L")
        self.assertEqual(self.c.post("/api/recommend", json={"gender": "male", "values": {"chest": 9999}}).status_code, 400)
        self.assertEqual(self.c.post("/api/recommend", json={"gender": "x", "values": {"chest": 100}}).status_code, 400)

    def test_unknown_route_is_json_404(self):
        r = self.c.get("/nope")
        self.assertEqual(r.status_code, 404)
        self.assertIn("error", r.json)


if __name__ == "__main__":
    unittest.main()
