import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from trajectory import minimum_duration, quintic_trajectory, required_ticks


class TestConstraints(unittest.TestCase):
    def test_each_active_limit(self):
        for i, limits in enumerate([(60, 80, 300), (100, 40, 300), (100, 100, 100)]):
            with self.subTest(limits=limits):
                duration = minimum_duration(0, 90, *limits)
                for scale in (1, 0.999):
                    T = duration * scale
                    s = np.array([0, .5, .5-np.sqrt(3)/6, .5+np.sqrt(3)/6, 1])
                    result = quintic_trajectory(s*T, T, 0, 90, include_jerk=True)
                    peaks = np.max(np.abs(result[1:]), axis=1)
                    if scale == 1:
                        self.assertTrue(np.all(peaks <= np.array(limits)+1e-10))
                        self.assertAlmostEqual(peaks[i], limits[i])
                    else:
                        self.assertGreater(peaks[i], limits[i])

    def test_clock(self):
        T = minimum_duration(0, 90, 60, 80, 300)
        self.assertEqual(T, 2.8125)
        self.assertEqual(required_ticks(T, .01), 282)
        self.assertEqual(required_ticks(3, .01), 300)
        for ticks in (281, 282):
            duration = ticks * .01
            speed = quintic_trajectory(duration/2, duration, 0, 90)[1]
            self.assertEqual(speed <= 60, ticks == 282)

    def test_reverse_and_hold(self):
        self.assertEqual(minimum_duration(90, 0, 60, 80, 300), 2.8125)
        self.assertEqual(minimum_duration(12, 12, 60, 80, 300), 0)

    def test_invalid_inputs(self):
        for bad in [0, -1, np.inf, np.nan]:
            for i in range(3):
                limits = [60, 80, 300]
                limits[i] = bad
                with self.assertRaises(ValueError):
                    minimum_duration(0, 90, *limits)
            with self.assertRaises(ValueError):
                required_ticks(3, bad)
