import unittest

import numpy as np
import pandas as pd

from factors import annual, parse, summary


class T(unittest.TestCase):
    def test_parse_reads_only_first_monthly_table(self):
        t = parse("note, x\n\n Monthly\n,Lo 20,Hi 20\n202601, 1.00, -99.99\n202602, 2.00, 3.00\n\n Equal\n,Lo 20,Hi 20\n202601, 9, 9\n")
        self.assertEqual(t["Lo 20"].tolist(), [0.01, 0.02])
        self.assertTrue(np.isnan(t["Hi 20"].iloc[0]))

    def test_market_plus_constant_has_that_alpha(self):
        rng = np.random.default_rng(0)
        m = pd.Series(rng.normal(0.008, 0.04, 300))
        s = summary(m + 0.001 + pd.Series(rng.normal(0, 1e-5, 300)), m, m * 0)
        self.assertGreater(s["alpha t值"], 50)
        self.assertEqual(s["滾動10年勝率"], 1)

    def test_annual(self):
        self.assertAlmostEqual(annual(pd.Series([0.01] * 24)), 1.01 ** 12 - 1)


if __name__ == "__main__":
    unittest.main()
