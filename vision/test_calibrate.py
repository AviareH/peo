"""Non-interactive parts of the guided calibration helper."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from calibrate import build_calibration, floor_to_pixel, parse_pair, pixel_to_floor, save_calibration

PIXELS = [(150, 300), (490, 300), (600, 420), (40, 420)]
GROUND = [(.50, 1.10), (-.50, 1.10), (-.50, .70), (.50, .70)]


class CalibrateTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = Path(self.folder.name) / "camera_calibration.json"

    def tearDown(self):
        self.folder.cleanup()

    def test_saved_file_maps_each_click_to_its_measurement(self):
        data = build_calibration(PIXELS, GROUND, (640, 480), (640, 480), 0)
        cal = save_calibration(self.path, data)
        saved = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(saved["ground_quad_left_forward_m"], [list(g) for g in GROUND])
        self.assertTrue(cal.matches((640, 480), (640, 480), 0))
        for pixel, floor in zip(PIXELS, GROUND):
            np.testing.assert_allclose(pixel_to_floor(cal, pixel), floor, atol=1e-6)
            np.testing.assert_allclose(floor_to_pixel(cal, floor), pixel, atol=1e-4)
        # Straight ahead lies between the left and right crosses.
        centre = pixel_to_floor(cal, (320, 360))
        self.assertLess(abs(centre[0]), .1)
        self.assertIsNone(pixel_to_floor(cal, (320, 0)))  # sky / wall above the horizon

    def test_existing_file_is_backed_up_and_bad_input_saves_nothing(self):
        self.path.write_text("old", encoding="utf-8")
        save_calibration(self.path, build_calibration(PIXELS, GROUND, (640, 480), (640, 480), 0))
        backups = list(self.path.parent.glob("camera_calibration.*.bak.json"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_text(encoding="utf-8"), "old")

        before = self.path.read_text(encoding="utf-8")
        swapped = [(f, l) for l, f in GROUND]
        wrong_order = [PIXELS[i] for i in (1, 0, 3, 2)]
        for pixels, ground in ((PIXELS, swapped), (wrong_order, GROUND)):
            with self.subTest(pixels=pixels, ground=ground), self.assertRaises(ValueError):
                save_calibration(self.path, build_calibration(pixels, ground, (640, 480), (640, 480), 0))
        self.assertEqual(self.path.read_text(encoding="utf-8"), before)

    def test_typed_measurements(self):
        self.assertEqual(parse_pair("0.47 1.1"), (.47, 1.1))
        self.assertEqual(parse_pair("-0.47, 0.7"), (-.47, .7))
        for text in ("47 110", "0.4", "0.4 -0.7", "a b", "0.4 nan"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_pair(text)


if __name__ == "__main__":
    unittest.main()
