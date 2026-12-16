import sys
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from trajectory import quintic_trajectory


class TestQuintic(unittest.TestCase):
    def test_endpoints_and_hold(self):
        result = quintic_trajectory([-1, 0, 3, 4], 3, 0, 90)
        assert_allclose(result, [[0, 0, 90, 90], [0]*4, [0]*4], atol=1e-12)

    def test_invalid_duration(self):
        for duration in (0, -1):
            with self.assertRaises(ValueError):
                quintic_trajectory(0, duration, 0, 90)

    def test_continuous_extrema(self):
        offset = 3 / (2 * np.sqrt(3))
        q, v, a = quintic_trajectory([1.5-offset, 1.5, 1.5+offset], 3, 0, 90)
        assert_allclose([q[1], v[1]], [45, 56.25], rtol=0, atol=1e-12)
        assert_allclose(a, np.array([1, 0, -1])*100/np.sqrt(3), rtol=0, atol=1e-12)

    def test_sampling(self):
        t = np.linspace(0, 3, 301)
        q, v, a = quintic_trajectory(t, 3, 0, 90)
        self.assertTrue(np.all(np.diff(q) > 0))
        assert_allclose([v.max(), abs(a).max()], [56.25, 57.7332], rtol=0, atol=1e-10)

    def test_derivatives(self):
        # Central differences on a reverse move with a different duration.
        t = np.linspace(0.01, 1.99, 101)
        h = 1e-5
        def evaluate(x):
            return np.array(quintic_trajectory(x, 2, 35, -10))
        numeric = (evaluate(t+h)[:2] - evaluate(t-h)[:2]) / (2*h)
        assert_allclose(numeric, evaluate(t)[1:], rtol=0, atol=1e-7)

    def test_jerk_endpoints_and_holds(self):
        t = [-0.01, 0, 1.5, 3, 3.01]
        *_, jerk = quintic_trajectory(t, 3, 0, 90, include_jerk=True)
        assert_allclose(jerk, [0, 200, -100, 200, 0], rtol=0, atol=1e-12)

    def test_jerk_at_acceleration_extrema(self):
        t = 1.5 + np.array([-1, 1]) * np.sqrt(3) / 2
        *_, jerk = quintic_trajectory(t, 3, 0, 90, include_jerk=True)
        assert_allclose(jerk, 0, atol=1e-12)

    def test_jerk_from_acceleration(self):
        # Stay inside the moving segment to avoid the endpoint jumps.
        t = np.linspace(0.01, 1.99, 101)
        h = 1e-5
        plus = quintic_trajectory(t+h, 2, 35, -10)[2]
        minus = quintic_trajectory(t-h, 2, 35, -10)[2]
        *_, jerk = quintic_trajectory(t, 2, 35, -10, include_jerk=True)
        assert_allclose((plus-minus)/(2*h), jerk, rtol=0, atol=1e-7)

    def test_jerk_scaling(self):
        for duration, target, expected in [(1.5, 90, 1600), (3, -90, -200), (3, 0, 0)]:
            *_, jerk = quintic_trajectory(0, duration, 0, target, include_jerk=True)
            assert_allclose(jerk, expected, rtol=0, atol=1e-12)

    def test_stationary(self):
        assert_allclose(quintic_trajectory(1, 3, 12, 12), [12, 0, 0])
