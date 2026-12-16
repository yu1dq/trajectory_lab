import sys
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from trajectory import synchronized_trajectory


class TestSync(unittest.TestCase):
    def setUp(self):
        self.limits = np.tile([60., 80., 300.], (3, 1))
        self.target = np.array([30., 60., 15.])

    def test_clock_and_endpoints(self):
        t, d, q, v, a, j = synchronized_trajectory([0]*3, self.target, self.limits, .01)
        assert_allclose(d, np.cbrt([6, 12, 3]))
        self.assertEqual(t.size, 230)
        self.assertAlmostEqual(t[-1], 2.29)
        assert_allclose(np.diff(t), .01)
        for curve in (q, v, a, j):
            self.assertEqual(curve.shape, (230, 3))
        assert_allclose(q[[0, -1]], [self.target*0, self.target])
        assert_allclose(q[114:116].mean(axis=0), self.target/2)
        assert_allclose(q / self.target, np.repeat(q[:, :1]/30, 3, axis=1), atol=1e-12)
        assert_allclose([v[[0, -1]], a[[0, -1]]], 0, atol=1e-10)
        assert_allclose(j[[0, -1]], [60*self.target/2.29**3]*2)

    def test_continuous_peaks_and_previous_tick(self):
        def peaks(T):
            return self.target[:, None] * [1.875/T, 10/np.sqrt(3)/T**2, 60/T**3]
        t, _, _, v, a, j = synchronized_trajectory([0]*3, self.target, self.limits, .01)
        self.assertTrue(np.all(peaks(t[-1]) <= self.limits))
        self.assertGreater(peaks(t[-2])[1, 2], 300)
        sampled = np.max(np.abs([v, a, j]), axis=1).T
        assert_allclose(sampled, peaks(t[-1]), rtol=1e-4)

    def test_reverse_and_stationary(self):
        t, d, q, v, a, j = synchronized_trajectory([5, 50, 7], [35, -10, 7], self.limits, .01)
        assert_allclose((q[:, 0]-5)/30, (q[:, 1]-50)/-60, atol=1e-12)
        self.assertEqual(d[2], 0)
        assert_allclose(q[:, 2], 7)
        for curve in (v, a, j):
            assert_allclose(curve[:, 2], 0)
            assert_allclose(curve[:, 1], -2*curve[:, 0])

    def test_smallest_move_can_set_time(self):
        self.limits[2, 0] = 5
        t, d, _, v, *_ = synchronized_trajectory([0]*3, self.target, self.limits, .01)
        self.assertEqual(d.argmax(), 2)
        self.assertAlmostEqual(t[-1], 5.63)
        self.assertLessEqual(v[:, 2].max(), 5)

    def test_no_motion(self):
        t, d, q, *curves = synchronized_trajectory([7], [7], [[1, 2, 3]], .01)
        assert_allclose(t, [0])
        assert_allclose(q, [[7]])
        assert_allclose(d, [0])
        assert_allclose(curves, 0)

    def test_invalid_inputs(self):
        for args in [([], [], [], .01), ([0], [1, 2], self.limits, .01),
                     ([0], [1], [[1, 2]], .01), ([0], [1], [[1, 0, 3]], .01),
                     ([0], [np.nan], [[1, 2, 3]], .01), ([0], [0], [[1, 2, 3]], 0)]:
            with self.assertRaises(ValueError):
                synchronized_trajectory(*args)
