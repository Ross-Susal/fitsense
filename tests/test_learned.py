"""Learned model, pose quality, dataset audit outputs.  python -m unittest tests.test_learned -v"""
import csv
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class AuditOutputs(unittest.TestCase):
    """These CSVs are local-only (gitignored, per-person rows); skip when absent."""

    def setUp(self):
        self.outliers_path = ROOT / "data" / "cleaned" / "outliers.csv"
        self.clean_path = ROOT / "data" / "cleaned" / "body_measurements_clean.csv"
        if not (self.outliers_path.exists() and self.clean_path.exists()):
            self.skipTest("data/cleaned CSVs are local-only; run tools/audit_and_clean_dataset.py to regenerate")

    def test_outliers_are_in_a_separate_file(self):
        with open(self.outliers_path, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        self.assertTrue(rows)
        hit = [r for r in rows if r["person_id"] == "11" and r["field"] == "shoulder_width_cm"]
        self.assertTrue(hit and "HARD_QUARANTINE" in hit[0]["severity"])

    def test_clean_file_quarantines_impossible_values(self):
        with open(self.clean_path, encoding="utf-8") as fh:
            rows = {r["person_id"]: r for r in csv.DictReader(fh)}
        self.assertEqual(rows["11"]["shoulder_width_cm"], "")     # quarantined value blanked
        self.assertEqual(rows["18"]["hips_file_cm"], "")          # quarantined value blanked
        self.assertEqual(rows["5"]["hip_cm"], "")                 # quarantined value blanked
        self.assertAlmostEqual(float(rows["19"]["row_weight"]), 1.0, places=2)   # no _tbr flags


class LearnedModel(unittest.TestCase):
    def test_model_file_and_sigmas(self):
        from app.engine import learned
        self.assertTrue(learned.available(), "run tools/train_model.py")
        info = learned.model_info()
        self.assertEqual(info["n_people"], 21)
        for target, t in info["targets"].items():
            self.assertGreater(t["sigma_cm"], 0.5, target)
            self.assertLess(t["sigma_cm"], 12.0, target)          # LOOCV sigma, honestly bounded

    def test_predict_all_on_synthetic_features(self):
        from app.engine import learned
        from app.engine.pose_quality import assess
        from app.engine.vision import View
        v = _fake_view()
        af, asd = assess(v, "front"), assess(v, "side")
        m = {"sites": {s: {"ellipse_circumference_cm": 90.0, "width_cm": 30.0, "depth_cm": 22.0}
                       for s in ("chest", "underbust", "waist", "trouser_waist", "hip")},
             "shoulder_width_cm": 28.0, "hip_landmark_width_cm": 20.0, "neck_raw_cm": 40.0,
             "upper_arm_raw_cm": 30.0, "thigh_cm": 55.0, "sleeve_length_cm": 50.0,
             "outseam_raw_cm": 100.0, "torso_front_raw_cm": 35.0, "front_build_raw_cm": 29.0,
             "arms_clear_at_chest": False, "side_deviation_deg": 4.0}
        feats = learned.build_features(175, 75, "male", m, af, asd)
        preds = learned.predict_all(feats, af, asd, m)
        self.assertTrue(preds["chest"] and 70 < preds["chest"]["final"] < 130)
        self.assertTrue(preds["shoulder_width"] and 35 < preds["shoulder_width"]["final"] < 55)
        # a missing photo feature (thigh hidden by clothing) falls back to the prior, never crashes
        feats2 = dict(feats); feats2["thigh_raw_cm"] = None
        p = learned.predict_target("thigh", feats2, af, asd, m)
        self.assertIsNotNone(p["final"])


def _fake_view():
    from app.engine.vision import View
    img = np.full((600, 400, 3), 40, np.uint8)
    mask = np.zeros((600, 400), np.uint8)
    mask[40:130, 185:215] = 255          # head
    mask[130:320, 160:240] = 255         # torso
    mask[320:580, 165:195] = 255         # legs (gap between them keeps fill ratio realistic)
    mask[320:580, 205:235] = 255
    img[mask > 0] = 180                  # bright body on dark ground: strong outline edges
    lm = np.zeros((33, 4))                       # x, y, z, visibility — square-on pose
    lm[:, 3] = 1.0
    lm[0] = [200, 80, 0, 1]                      # nose
    lm[7] = lm[8] = [200, 90, 0, 1]              # ears
    lm[11] = [160, 140, 0, 1]; lm[12] = [240, 140, 0, 1]     # shoulders (same z -> yaw 0)
    lm[13] = lm[15] = [155, 300, 0, 1]; lm[14] = lm[16] = [245, 300, 0, 1]
    lm[23] = [175, 320, 0, 1]; lm[24] = [225, 320, 0, 1]     # hips
    lm[25] = [170, 450, 0, 1]; lm[26] = [230, 450, 0, 1]
    lm[27] = lm[29] = [170, 570, 0, 1]; lm[28] = lm[30] = [230, 570, 0, 1]
    lm[31] = lm[32] = [175, 580, 0, 1]
    return View(img, mask, lm, 40, 580, 175 / 540.0, 175.0, "mediapipe")


class PoseQuality(unittest.TestCase):
    def test_square_pose_has_zero_yaw(self):
        from app.engine.pose_quality import assess, yaw_deg
        v = _fake_view()
        self.assertAlmostEqual(yaw_deg(v), 0.0, places=5)
        a = assess(v, "front")
        self.assertGreater(a["score"], 0.7)

    def test_turned_pose_yaw_detected(self):
        from app.engine.pose_quality import yaw_deg
        v = _fake_view()
        v2 = _fake_view()
        v2.lm[12][2] = 80.0                       # right shoulder 80 px behind the left
        v2.lm[24][2] = 50.0
        self.assertGreater(yaw_deg(v2), 30.0)


class ApiModelInfo(unittest.TestCase):
    def test_model_info_endpoint(self):
        from app.server import create_app
        c = create_app().test_client()
        r = c.get("/api/model-info")
        self.assertEqual(r.status_code, 200)
        self.assertIn("chest", r.json["targets"])


if __name__ == "__main__":
    unittest.main()
