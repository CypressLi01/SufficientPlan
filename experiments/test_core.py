import unittest
from unittest.mock import patch
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
from core import posterior_q, select, validation_statistics
from eval_order_safe import ordered_read
from summarize_w1 import summarize

class SelectionTests(unittest.TestCase):

    def setUp(self):
        self.data = {b: np.ones(100, bool) for b in (300, 600, 1200, 2400, 4500, 9000)}

    def test_reported_counts(self):
        self.assertAlmostEqual(posterior_q(10, 12, 78), 0.503, places=3)
        self.assertAlmostEqual(posterior_q(13, 6, 81), 0.981, places=3)

    def test_symmetry_at_zero(self):
        self.assertAlmostEqual(posterior_q(3, 3, 94, 0), 0.5)

    def test_reference_reuse_and_stop(self):
        with patch('core.q_for', side_effect=[0.5, 0.01, 0.5, 0.5, 0.5, 0.5, 0.5, 0.99]):
            result = select(self.data, 'psbc', 600)
        self.assertEqual(result['budget'], 600)
        self.assertEqual(result['candidate_evaluations'], 120)
        self.assertEqual(result['reference_evaluations'], 100)
        self.assertEqual(result['total_evaluations'], 220)

    def test_uncertain_advances(self):
        with patch('core.q_for', side_effect=[0.5] * 6 + [0.99]):
            result = select(self.data, 'psbc', 600)
        self.assertEqual(result['budget'], 600)
        self.assertEqual(result['total_evaluations'], 210)

    def test_cap_exhaustion_fallback(self):
        with patch('core.q_for', return_value=0.5):
            result = select(self.data, 'psbc', 75)
        self.assertEqual(result['budget'], 9000)
        self.assertLessEqual(result['total_evaluations'], 75)
        self.assertEqual(result['reason'], 'cap_exhausted')

    def test_fixed_counts_and_grid(self):
        result = select(self.data, 'empirical', 200)
        self.assertEqual(result['total_evaluations'], 198)
        self.assertEqual(result['reference_evaluations'], 33)

    def test_zero_discordance_interval_not_degenerate(self):
        result = validation_statistics(np.ones(100, bool), np.ones(100, bool))
        self.assertGreater(result['degradation_upper'], 0)
        self.assertLess(result['degradation_lower'], 0)

    def test_end_to_end_validation_isolation(self):
        with tempfile.TemporaryDirectory(prefix='psbc-test-') as directory:
            root = Path(directory)
            protocol = dict(candidate_budgets=[300, 600], full_budget=9000, cases={'fixture': {}}, calibration_repetitions=2, validation_episodes=100, common_total_evaluation_caps=[200, 400, 600], methods=['empirical', 'fixed_posterior', 'ordered_fixed', 'psbc'], delta=0.02, tau=0.95, looks=[10, 20, 40, 60, 80, 100])
            (root / 'protocol.json').write_text(json.dumps(protocol))
            for (role, index, start) in [('calibration', 0, 0), ('calibration', 1, 100), ('validation', 0, 200)]:
                for budget in (300, 600, 9000):
                    folder = root / 'rollouts/fixture' / f'{role}_{index:02d}' / f'b{budget}'
                    folder.mkdir(parents=True)
                    (folder / 'normalized.json').write_text(json.dumps(dict(metrics=dict(episode_successes=[True] * 100), eval_episodes=list(range(start, start + 100)), eval_start_steps=[0] * 100)))
            command = [sys.executable, str(Path(__file__).parent / 'analyze_rollouts.py'), '--run', str(root), '--output', str(root / 'valid_analysis')]
            run = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            for budget in (300, 600, 9000):
                path = root / 'rollouts/fixture/validation_00' / f'b{budget}' / 'normalized.json'
                payload = json.loads(path.read_text())
                payload['eval_episodes'][0] = 0
                path.write_text(json.dumps(payload))
            command[-1] = str(root / 'contaminated_analysis')
            run = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn('overlaps', run.stderr)
            self.assertFalse((root / 'contaminated_analysis').exists())

    def test_unsorted_storage_read_preserves_episode_order(self):
        rows = np.array([8, 1, 6, 3])
        data = np.arange(40).reshape(10, 4)

        def storage(_, indices):
            self.assertTrue(np.all(np.diff(indices) > 0))
            return {'state': data[indices], 'episode_idx': np.asarray(indices)}
        result = ordered_read(storage, None, rows)
        np.testing.assert_array_equal(result['state'], data[rows])
        np.testing.assert_array_equal(result['episode_idx'], rows)

    def test_duplicate_storage_rows_are_restored(self):
        rows = np.array([4, 2, 4, 1])

        def storage(_, indices):
            self.assertTrue(np.all(np.diff(indices) > 0))
            return {'value': np.asarray(indices) * 3}
        np.testing.assert_array_equal(ordered_read(storage, None, rows)['value'], rows * 3)

    def test_w1_early_retention_and_fallback_denominators(self):
        base = dict(case='fixture', cap='600', method='psbc', budget='300', certified='True', stop_n='40', certificate_retained_at_100='True', observed_exceeds_tolerance='False', validation_conclusion='noninferiority_supported')
        rows = [base, dict(base, stop_n='100'), dict(base, budget='9000', certified='False', stop_n='0', certificate_retained_at_100='NA')]
        result = summarize(rows)[0]
        self.assertEqual(result['repetitions'], 3)
        self.assertEqual(result['certificates'], 2)
        self.assertEqual(result['full_fallback'], 1)
        self.assertEqual(result['early_certificates'], 1)
        self.assertEqual(result['retained_early_certificates'], 1)
        self.assertEqual(result['validation_supported_noninferior_certificates'], 2)
if __name__ == '__main__':
    unittest.main()
