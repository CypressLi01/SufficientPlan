import os
import time
import numpy as np
import torch
from stable_worldmodel.solver import CEMSolver
from stable_worldmodel.solver.utils import prepare_init_action
from adaptive_cem_core import StopConfig, search

class MeasuredCEMSolver(CEMSolver):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.batch_size != 1:
            raise ValueError('Matched experiment requires native batch_size=1')
        self.records = []
        mode = os.environ.get('ADAPTIVE_MODE', 'fixed')
        self.stop_config = None if mode == 'fixed' else StopConfig(threshold=float(os.environ.get('ADAPTIVE_THRESHOLD', '.01')), patience=int(os.environ.get('ADAPTIVE_PATIENCE', '2')), min_iterations=int(os.environ.get('ADAPTIVE_MIN_ITERATIONS', '3')))
        self.evaluation_mode = 'measured_' + mode

    def sync(self):
        if torch.device(self.device).type == 'cuda':
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def _run(self, info_dict, init_action):
        n = len(next(iter(info_dict.values())))
        initial = prepare_init_action(self.model, info_dict, init_action, self.horizon, n_envs=n, action_dim=self.action_dim)
        (mean, std) = self.init_action_distrib(n, initial)
        (mean, std) = (mean.to(self.device), std.to(self.device))
        (depths, costs, count_calls) = ([], [], 0)
        for i in range(n):
            expanded = {}
            for (key, value) in info_dict.items():
                batch = value[i:i + 1]
                if torch.is_tensor(value):
                    batch = batch.to(device=self.device, dtype=self.dtype if batch.is_floating_point() else None)
                    batch = batch.unsqueeze(1).expand(1, self.num_samples, *batch.shape[1:])
                elif isinstance(value, np.ndarray):
                    batch = np.repeat(batch[:, None], self.num_samples, axis=1)
                expanded[key] = batch

            def score(indices, candidates):
                nonlocal count_calls
                count_calls += 1
                return self.model.get_cost(expanded, candidates)
            result = search(mean[i:i + 1], std[i:i + 1], score, generator=self.torch_gen, samples=self.num_samples, elites=self.topk, max_iterations=self.n_steps, stopping=self.stop_config)
            (mean[i:i + 1], std[i:i + 1]) = (result['mean'], result['std'])
            depths.extend(result['iterations'].cpu().tolist())
            costs.extend(result['costs'].cpu().tolist())
        output = dict(actions=mean.cpu(), mean=[mean.cpu()], var=[std.cpu()], costs=costs)
        return (output, depths, count_calls)

    @torch.inference_mode()
    def solve(self, info_dict, init_action=None):
        if os.environ.get('ADAPTIVE_CONTRACT') == '1' and (not self.records):
            if self.stop_config is not None:
                raise ValueError('Contract requires fixed mode')
            rng = self.torch_gen.get_state().clone()
            reference = CEMSolver.solve(self, info_dict, init_action)
            final_rng = self.torch_gen.get_state().clone()
            self.torch_gen.set_state(rng)
            (observed, _, _) = self._run(info_dict, init_action)
            for key in ['actions']:
                if not torch.equal(reference[key], observed[key]):
                    raise AssertionError('Native contract failed: ' + key)
            for key in ['mean', 'var']:
                if not torch.equal(reference[key][0], observed[key][0]):
                    raise AssertionError('Native contract failed: ' + key)
            if reference['costs'] != observed['costs'] or not torch.equal(final_rng, self.torch_gen.get_state()):
                raise AssertionError('Native contract failed: costs or RNG')
            print('ADAPTIVE_NATIVE_CONTRACT_PASSED', flush=True)
            self.torch_gen.set_state(rng)
        if not self.records:
            warm_rng = self.torch_gen.get_state().clone()
            self._run({k: v[:1] for (k, v) in info_dict.items()}, None if init_action is None else init_action[:1])
            self.torch_gen.set_state(warm_rng)
        self.sync()
        start = time.perf_counter()
        (output, depths, calls) = self._run(info_dict, init_action)
        self.sync()
        self.records.append(dict(solve_time=time.perf_counter() - start, iterations=depths, candidate_sequences=sum(depths) * self.num_samples, get_cost_calls=calls, active_env_decisions=len(depths)))
        return output

    def timing_summary(self):
        depths = [v for r in self.records for v in r['iterations']]
        times = [r['solve_time'] for r in self.records]
        counts = sum((r['candidate_sequences'] for r in self.records))
        return dict(solve_time_sum=sum(times), solve_time_mean=float(np.mean(times)), candidate_sequences_sum=counts, candidate_action_steps_sum=counts * self.horizon, get_cost_calls_sum=sum((r['get_cost_calls'] for r in self.records)), iterations_mean=float(np.mean(depths)), iterations_p10=float(np.quantile(depths, 0.1)), iterations_p90=float(np.quantile(depths, 0.9)), active_env_decisions_sum=len(depths))

    def export_trace(self):
        return dict(schema='adaptive_cem_measured_v1', mode=self.evaluation_mode, stopping=None if self.stop_config is None else vars(self.stop_config), records=self.records)
