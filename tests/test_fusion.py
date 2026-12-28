"""Body-shape classification from photo ratios + calibration. No photos / no table needed:
    python -m unittest tests.test_fusion -v"""
import unittest
from app.engine import calibrate as C
from app.engine.fusion import SHAPE_RATIOS, classify_body_shape, shape_posterior


class Shape(unittest.TestCase):
    def test_each_shape_is_recognised_from_its_own_ratios(self):
        for sex, shapes in SHAPE_RATIOS.items():
            for s, (wh, ch) in shapes.items():
                post = shape_posterior(sex, ch * 100, wh * 100, 100.0)
                self.assertEqual(max(post, key=post.get), s, (sex, s))
                self.assertAlmostEqual(sum(post.values()), 1.0, places=6)

    def test_probabilities_spread_when_ambiguous(self):
        # midway between Rectangle (0.88, 1.01) and Trapezoid (0.86, 1.06)
        post = shape_posterior("male", 103.5, 87.0, 100.0)
        self.assertLess(max(post.values()), 0.95)

    def test_classify_shape_payload(self):
        s = classify_body_shape("male", 101.0, 88.0, 100.0)
        self.assertEqual(s["top"], "Rectangle")
        self.assertAlmostEqual(sum(x["p"] for x in s["all"]), 1.0, delta=0.02)
        self.assertIsNone(classify_body_shape("male", None, 88.0, 100.0))


class Calibration(unittest.TestCase):
    def test_chest_factor_split_needs_enough_samples(self):
        raws = [{"chest": 90, "underbust": 70, "waist": 75, "hip": 90, "shoulder": 35, "arms_clear": c} for c in (True, False, False, False)]
        refs = [{"chest": 100, "underbust": 70, "waist": 75, "hip": 90, "shoulder": 44, "back": 40}] * 4
        k = C.fit_factors(raws, refs)
        self.assertEqual(k["chest_clear"], k["chest_touching"])          # only 1 clear sample -> no split
        raws = [{**r, "arms_clear": i < 3} for i, r in enumerate(raws * 2)]
        raws = [{**r, "chest": 85 if r["arms_clear"] else 90} for r in raws]
        k = C.fit_factors(raws * 1, refs * 2)
        self.assertNotEqual(k["chest_clear"], k["chest_touching"])
        out = C.apply_factors({"chest": 90, "underbust": 70, "waist": 75, "hip": 90, "shoulder": 35, "arms_clear": True}, k)
        self.assertAlmostEqual(out["chest"], 90 * k["chest_clear"])


if __name__ == "__main__":
    unittest.main()
