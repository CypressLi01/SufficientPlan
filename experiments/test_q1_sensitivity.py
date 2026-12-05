import unittest
from unittest.mock import patch
import numpy as np
from core import select
from analyze_q1_sensitivity import search, apply_policy

class SensitivityTests(unittest.TestCase):

    def setUp(self):
        self.v = {b: np.ones(100, bool) for b in (300, 600, 1200, 2400, 4500, 9000)}

    def test_original_matches_existing(self):
        rng = np.random.default_rng(199)
        for _ in range(30):
            v = {b: rng.random(100) < rng.uniform(0.6, 1.0) for b in self.v}
            expected = select(v, 'psbc', 600)
            actual = search(v)
            for k in ('budget', 'stop_n', 'certified', 'total_evaluations'):
                self.assertEqual(actual[k], expected[k])

    def test_minimum_blocks_only_early_acceptance(self):
        with patch('analyze_q1_sensitivity.q_for', return_value=0.99):
            d = search(self.v, min_n=40)
        self.assertEqual(d['stop_n'], 40)
        self.assertEqual(d['total_evaluations'], 80)
        with patch('analyze_q1_sensitivity.q_for', side_effect=[0.01, 0.99, 0.99, 0.99]):
            d = search(self.v, min_n=40)
        self.assertEqual(d['budget'], 600)
        self.assertEqual(d['total_evaluations'], 90)

    def test_confirmation_counts_fresh_reference(self):
        with patch('analyze_q1_sensitivity.q_for', return_value=0.99):
            d = apply_policy(self.v, 'confirm20', self.v)
        self.assertEqual(d['total_evaluations'], 60)
        self.assertEqual(d['confirmation_evaluations'], 40)
        self.assertTrue(d['confirmation_kept'])

    def test_confirmation_failure_falls_back_without_search(self):
        with patch('analyze_q1_sensitivity.q_for', side_effect=[0.99, 0.9, 0.8, 0.9]):
            d = apply_policy(self.v, 'confirm20', self.v)
        self.assertEqual(d['budget'], 9000)
        self.assertEqual(d['proposal_budget'], 300)
        self.assertFalse(d['certified'])
        self.assertEqual(d['reason'], 'confirmation_failed')
        self.assertEqual(d['total_evaluations'], 60)

    def test_no_confirmation_for_original_fallback(self):
        with patch('analyze_q1_sensitivity.q_for', return_value=0.5):
            d = apply_policy(self.v, 'confirm20', None)
        self.assertEqual(d['budget'], 9000)
        self.assertEqual(d['total_evaluations'], 600)
        self.assertEqual(d['confirmation_evaluations'], 0)

    def test_all_equal_not_automatically_confirmed_by_twenty(self):
        d = apply_policy(self.v, 'confirm20', self.v)
        self.assertTrue(d['confirmation_kept'])
        self.assertEqual(d['stop_n'], 80)
        self.assertEqual(d['total_evaluations'], 200)
if __name__ == '__main__':
    unittest.main()
