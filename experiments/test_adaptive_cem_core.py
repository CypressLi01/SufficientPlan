import unittest
import torch
from adaptive_cem_core import search, StopConfig

class AdaptiveTests(unittest.TestCase):

    def test_independent_stopping_and_actual_counts(self):
        visits = [0, 0]

        def score(ids, candidates):
            out = []
            for i in ids.tolist():
                visits[i] += 1
                out.append(torch.full((10,), 1.0 if i == 0 else 0.5 ** visits[i]))
            return torch.stack(out)
        result = search(torch.zeros(2, 2, 1), torch.ones(2, 2, 1), score, generator=torch.Generator().manual_seed(5), samples=10, elites=3, max_iterations=8, stopping=StopConfig(0.01, 2, 3, 1.0))
        self.assertEqual(visits, [3, 8])
        self.assertEqual(result['iterations'].tolist(), visits)
        self.assertEqual(result['candidate_sequences'].tolist(), [30, 80])
        self.assertEqual(sum((t['candidate_sequences'] for t in result['trace'])), 110)
        self.assertEqual(result['trace'][3]['active_states'], [1])

    def test_disabled_stop_matches_canonical_loop(self):
        mean = torch.zeros(2, 2, 1)
        std = torch.ones_like(mean)
        gen = torch.Generator().manual_seed(7)
        result = search(mean, std, lambda ids, x: x.square().sum((2, 3)), generator=gen, samples=10, elites=3, max_iterations=5)
        gen2 = torch.Generator().manual_seed(7)
        for _ in range(5):
            x = torch.randn(2, 10, 2, 1, generator=gen2) * std[:, None] + mean[:, None]
            x[:, 0] = mean
            (_, idx) = x.square().sum((2, 3)).topk(3, dim=1, largest=False)
            elite = x[torch.arange(2)[:, None], idx]
            mean = elite.mean(1)
            std = elite.std(1)
        self.assertTrue(torch.equal(mean, result['mean']))
        self.assertTrue(torch.equal(std, result['std']))
        self.assertTrue(torch.equal(gen.get_state(), gen2.get_state()))
        self.assertEqual(result['iterations'].tolist(), [5, 5])

    def test_patience_resets_after_improvement(self):
        values = iter([1.0, 1.0, 0.5, 0.5, 0.5])
        result = search(torch.zeros(1, 1, 1), torch.ones(1, 1, 1), lambda ids, x: torch.full((1, 10), next(values)), generator=torch.Generator().manual_seed(5), samples=10, elites=3, max_iterations=10, stopping=StopConfig(0.01, 2, 3, 1.0))
        self.assertEqual(result['iterations'].tolist(), [5])
if __name__ == '__main__':
    unittest.main()
