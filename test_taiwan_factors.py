import unittest

import numpy as np

from taiwan_factors import ranks, thirds


class T(unittest.TestCase):
    def test_ranks_ignore_outsiders(self):
        r = ranks(np.array([[1.0, 9.0, 3.0, np.nan]]), np.array([[True, False, True, True]]))
        self.assertEqual(r[0, 2], 1)
        self.assertEqual(r[0, 0], 0.5)
        self.assertTrue(np.isnan(r[0, 1]) and np.isnan(r[0, 3]))

    def test_thirds_rebalance_each_year(self):
        flat = np.array([1.0, 1.0, 1.0])
        out = thirds([np.array([1.0, 2.0, 4.0]), flat, flat], np.array([2020, 2020, 2021]))
        self.assertAlmostEqual(out[1], 4 / 3)
        self.assertAlmostEqual(out[2], 4 / 3 * 4 / 3)


if __name__ == "__main__":
    unittest.main()
