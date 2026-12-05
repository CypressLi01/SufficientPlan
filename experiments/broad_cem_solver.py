import inspect
import os
import time
import numpy as np
import torch
from stable_worldmodel.solver import CEMSolver
from adaptive_cem_core import StopConfig, search
INSTANCES = []

class BroadCEMSolver(CEMSolver):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.batch_size != 1:
            raise ValueError('Matched protocol uses batch_size=1')
        self.legacy = len(inspect.signature(self.init_action_distrib).parameters) == 1
        self.records = []
        self.contract_passed = False
        self.mode = os.environ.get('ADAPTIVE_MODE', 'fixed')
        self.stop_config = None if self.mode == 'fixed' else StopConfig(threshold=float(os.environ['ADAPTIVE_THRESHOLD']), patience=2, min_iterations=3, ema_weight=0.5)
        INSTANCES.append(self)

    def sync(self):
        if torch.device(self.device).type == 'cuda':
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def _run(self, info, init_action):
        n = len(next(iter(info.values())))
        if self.legacy:
            old_n = self.n_envs
            self._n_envs = n
            try:
                (mean, std) = self.init_action_distrib(init_action)
            finally:
                self._n_envs = old_n
        else:
            from stable_worldmodel.solver.utils import prepare_init_action
            initial = prepare_init_action(self.model, info, init_action, self.horizon, n_envs=n, action_dim=self.action_dim)
            (mean, std) = self.init_action_distrib(n, initial)
        (mean, std) = (mean.to(self.device), std.to(self.device))
        depths = []
        costs = []
        calls = 0
        for i in range(n):
            expanded = {}
            for (k, v) in info.items():
                batch = v[i:i + 1]
                if torch.is_tensor(v):
                    if not self.legacy:
                        batch = batch.to(device=self.device, dtype=self.dtype if batch.is_floating_point() else None)
                    batch = batch.unsqueeze(1).expand(1, self.num_samples, *batch.shape[1:])
                elif isinstance(v, np.ndarray):
                    batch = np.repeat(batch[:, None], self.num_samples, axis=1)
                expanded[k] = batch

            def score(ids, candidates):
                nonlocal calls
                calls += 1
                return self.model.get_cost(expanded.copy() if self.legacy else expanded, candidates)
            result = search(mean[i:i + 1], std[i:i + 1], score, generator=self.torch_gen, samples=self.num_samples, elites=self.topk, max_iterations=self.n_steps, stopping=self.stop_config)
            (mean[i:i + 1], std[i:i + 1]) = (result['mean'], result['std'])
            depths.extend(result['iterations'].cpu().tolist())
            costs.extend(result['costs'].cpu().tolist())
        return (dict(actions=mean.cpu(), mean=[mean.cpu()], var=[std.cpu()], costs=costs), depths, calls)

    @torch.inference_mode()
    def solve(self, info_dict, init_action=None):
        if os.environ.get('ADAPTIVE_CONTRACT') == '1' and (not self.records):
            assert self.stop_config is None
            rng = self.torch_gen.get_state().clone()
            reference = CEMSolver.solve(self, info_dict, init_action)
            end_rng = self.torch_gen.get_state().clone()
            self.torch_gen.set_state(rng)
            (actual, _, _) = self._run(info_dict, init_action)
            assert torch.equal(reference['actions'], actual['actions']), 'Actions differ from native CEM'
            for k in ['mean', 'var']:
                assert torch.equal(reference[k][0], actual[k][0]), k
            assert reference['costs'] == actual['costs'], 'Costs differ from native CEM'
            assert torch.equal(end_rng, self.torch_gen.get_state()), 'RNG mismatch'
            self.contract_passed = True
            print('BROAD_NATIVE_CONTRACT_PASSED', flush=True)
            self.torch_gen.set_state(rng)
        if not self.records:
            rng = self.torch_gen.get_state().clone()
            self._run({k: v[:1] for (k, v) in info_dict.items()}, None if init_action is None else init_action[:1])
            self.torch_gen.set_state(rng)
        self.sync()
        start = time.perf_counter()
        (output, depths, calls) = self._run(info_dict, init_action)
        self.sync()
        self.records.append(dict(solve_time=time.perf_counter() - start, iterations=depths, candidate_sequences=sum(depths) * self.num_samples, get_cost_calls=calls, active_env_decisions=len(depths)))
        return output

    def timing_summary(self):
        depths = [v for r in self.records for v in r['iterations']]
        seconds = sum((r['solve_time'] for r in self.records))
        count = sum((r['candidate_sequences'] for r in self.records))
        return dict(solve_time_sum=seconds, solve_time_mean=seconds / len(self.records), candidate_sequences_sum=count, candidate_action_steps_sum=count * self.horizon, get_cost_calls_sum=sum((r['get_cost_calls'] for r in self.records)), iterations_mean=float(np.mean(depths)), iterations_p10=float(np.quantile(depths, 0.1)), iterations_p90=float(np.quantile(depths, 0.9)), active_env_decisions_sum=len(depths))

    def export_trace(self):
        return dict(schema='broad_adaptive_v1', legacy_api=self.legacy, mode=self.mode, contract_passed=self.contract_passed, stopping=None if self.stop_config is None else vars(self.stop_config), records=self.records)
