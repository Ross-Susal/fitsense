"""Neural-mask version guard in app/engine/vision.py.

Pure-logic tests only: importing vision does not import MediaPipe (it is
loaded lazily), and none of these tests call MediaPipe.
    python -m unittest tests.test_vision_guard -v
"""
import os
import unittest
from unittest import mock

from app.engine import vision


class NeuralMaskGuard(unittest.TestCase):
    def test_tested_versions_tuple(self):
        self.assertEqual(vision.TESTED_VERSIONS, ("0.10.21",))

    def test_tested_version_allowed(self):
        self.assertTrue(vision.neural_mask_allowed("0.10.21"))

    def test_untested_versions_rejected(self):
        for version in ("0.10.20", "0.10.22", "0.11.0", "", "1.0.0"):
            self.assertFalse(vision.neural_mask_allowed(version), version)

    def test_force_overrides_version_check(self):
        self.assertTrue(vision.neural_mask_allowed("0.11.0", force=True))

    def test_env_override(self):
        with mock.patch.dict(os.environ, {"FITSENSE_FORCE_NEURAL_MASK": "1"}):
            self.assertTrue(vision._neural_mask_allowed("0.11.0"))

    def test_env_unset_or_other_values_do_not_override(self):
        vision._NEURAL_MASK_SKIP_WARNED = True   # keep the one-time warning out of this test's log
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("FITSENSE_FORCE_NEURAL_MASK", None)
            self.assertFalse(vision._neural_mask_allowed("0.11.0"))
        with mock.patch.dict(os.environ, {"FITSENSE_FORCE_NEURAL_MASK": "0"}):
            self.assertFalse(vision._neural_mask_allowed("0.11.0"))

    def test_skip_warns_once(self):
        vision._NEURAL_MASK_SKIP_WARNED = False
        with self.assertLogs(vision.log, level="WARNING") as cm:
            self.assertFalse(vision._neural_mask_allowed("0.11.0"))
            self.assertFalse(vision._neural_mask_allowed("0.11.0"))
        self.assertEqual(len(cm.output), 1)
        self.assertIn("GrabCut", cm.output[0])


if __name__ == "__main__":
    unittest.main()
