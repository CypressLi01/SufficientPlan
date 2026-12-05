from __future__ import annotations
import copy
import hashlib
import json
import math
import random
import time
from pathlib import Path
import numpy as np
import torch
from stable_worldmodel.solver import CEMSolver
from stable_worldmodel.solver.callbacks.common import Callback
from stable_worldmodel.solver.utils import prepare_init_action
TRACE_ITERATIONS = (1, 2, 4, 8, 15, 30)

def _goal_fingerprints(info_dict: dict) -> list[str]:
    goal = info_dict.get('goal')
    if not torch.is_tensor(goal):
        raise RuntimeError('Progressive CEM trace requires a tensor goal')
    result = []
    for row in goal.detach().cpu().contiguous():
        digest = hashlib.sha256()
        digest.update(str(row.dtype).encode('ascii'))
        digest.update(str(tuple(row.shape)).encode('ascii'))
        digest.update(row.numpy().tobytes())
        result.append(digest.hexdigest())
    return result

class ProgressiveCEMTraceCallback(Callback):
    name = 'progressive_actor_cem'

    def __init__(self, stages: tuple[int, ...]=TRACE_ITERATIONS, verify_non_mutation: bool=False) -> None:
        super().__init__(reduction='none')
        self.stages = tuple((int(stage) for stage in stages))
        self.verify_non_mutation = bool(verify_non_mutation)
        self.tensor_mutation_count = 0

    def reset(self) -> None:
        super().reset()
        self.tensor_mutation_count = 0

    @staticmethod
    def _rows(value: torch.Tensor) -> list:
        return value.detach().float().cpu().tolist()

    def compute(self, **state):
        iteration = int(state['step']) + 1
        if iteration not in self.stages:
            return None
        snapshots = None
        if self.verify_non_mutation:
            snapshots = {key: value.detach().clone() for (key, value) in state.items() if torch.is_tensor(value)}
        candidates = state['candidates']
        costs = state['costs'].float()
        elites = state['topk_candidates']
        topk_vals = state['topk_vals'].float()
        mean = state['mean']
        var = state['var']
        prev_mean = state['prev_mean']
        batch_size = candidates.shape[0]
        batch_index = torch.arange(batch_size, device=candidates.device)
        best_index = costs.argmin(dim=1)
        best = candidates[batch_index, best_index]
        split = candidates.shape[1] // 2
        left_index = costs[:, :split].argmin(dim=1)
        right_index = costs[:, split:].argmin(dim=1) + split
        left_best = candidates[batch_index, left_index, 0]
        right_best = candidates[batch_index, right_index, 0]
        split_half_distance = (left_best - right_best).flatten(1).norm(dim=-1)
        elite_first = elites[:, :, 0].flatten(2)
        elite_variance = elite_first.var(dim=1, unbiased=False).mean(dim=-1)
        margin = topk_vals[:, 1] - topk_vals[:, 0]
        normalized_margin = margin / (topk_vals[:, 0].abs() + 1e-08)
        first_mean_shift = (mean[:, 0] - prev_mean[:, 0]).flatten(1).norm(dim=-1)
        result = {'iteration': iteration, 'search_sample_budget': iteration * candidates.shape[1], 'mean_first_action_block': self._rows(mean[:, 0]), 'mean_full_sequence': self._rows(mean), 'distribution_var_first_action_block': self._rows(var[:, 0]), 'best_candidate_first_action_block': self._rows(best[:, 0]), 'mean_shift_first_action_block_l2': self._rows(first_mean_shift), 'elite_first_action_block_variance': self._rows(elite_variance), 'best_runner_up_cost_margin': self._rows(margin), 'normalized_cost_margin': self._rows(normalized_margin), 'split_half_best_action_distance': self._rows(split_half_distance), 'split_half_semantics': 'same_iteration_shared_distribution'}
        if snapshots is not None:
            changed = [key for (key, before) in snapshots.items() if not torch.equal(before, state[key])]
            self.tensor_mutation_count += len(changed)
            if changed:
                raise RuntimeError(f'Progressive trace callback mutated tensors: {changed}')
        return result

class _TimedCEMSolver(CEMSolver):
    evaluation_mode = 'cem'

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.timing_history: list[dict[str, float]] = []

    def _solve_and_record(self, info_dict: dict, init_action: torch.Tensor | None) -> dict:
        started = time.perf_counter()
        outputs = super().solve(info_dict, init_action=init_action)
        num_envs = len(next(iter(info_dict.values())))
        stats = {'solve_time': time.perf_counter() - started, 'active_env_decisions': float(num_envs), 'get_cost_calls': float(self.n_steps * math.ceil(num_envs / self.batch_size)), 'candidate_action_steps': float(num_envs * self.n_steps * self.num_samples * self.horizon), 'configured_rollout_budget': float(self.n_steps * self.num_samples * self.horizon)}
        self.timing_history.append(stats)
        outputs['timing'] = stats
        outputs['evaluation_mode'] = self.evaluation_mode
        return outputs

    def timing_summary(self) -> dict[str, float]:
        if not self.timing_history:
            return {}
        keys = sorted({key for row in self.timing_history for key in row})
        summary = {}
        for key in keys:
            values = [row.get(key, 0.0) for row in self.timing_history]
            summary[f'{key}_sum'] = sum(values)
            summary[f'{key}_mean'] = sum(values) / len(values)
            summary[f'{key}_p50'] = float(np.percentile(values, 50))
            summary[f'{key}_p90'] = float(np.percentile(values, 90))
        summary['num_solves'] = float(len(self.timing_history))
        return summary

class PureCEMSolver(_TimedCEMSolver):
    evaluation_mode = 'pure_cem'

    @torch.inference_mode()
    def solve(self, info_dict: dict, init_action: torch.Tensor | None=None) -> dict:
        num_envs = len(next(iter(info_dict.values())))
        if init_action is None:
            init_action = torch.zeros(num_envs, self.horizon, self.action_dim, dtype=self.dtype)
        return self._solve_and_record(info_dict, init_action)

class ActorCEMSolver(_TimedCEMSolver):
    evaluation_mode = 'actor_cem'

    @torch.inference_mode()
    def solve(self, info_dict: dict, init_action: torch.Tensor | None=None) -> dict:
        if not callable(getattr(self.model, 'get_action', None)):
            raise TypeError('Actor-CEM requires a model implementing get_action')
        if not bool(getattr(self.model, 'has_intent_actor', lambda : False)()):
            raise RuntimeError('Actor-CEM requires a trained intent actor')
        if not bool(getattr(self.model, 'actor_warmstart', False)):
            raise RuntimeError('Actor-CEM requires actor_warmstart=true')
        if init_action is not None:
            raise ValueError('Actor-CEM does not accept an external init_action')
        return self._solve_and_record(info_dict, None)

class CachedContextActorCEMSolver(_TimedCEMSolver):
    evaluation_mode = 'cached_context_actor_cem'

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.cache_records: list[dict] = []

    @torch.inference_mode()
    def _solve_cached(self, info_dict: dict, *, audit: bool=False) -> tuple[dict, list]:
        total_envs = len(next(iter(info_dict.values())))
        init_action = prepare_init_action(self.model, info_dict, None, self.horizon, n_envs=total_envs, action_dim=self.action_dim)
        (mean, var) = self.init_action_distrib(total_envs, init_action)
        (mean, var) = (mean.to(self.device), var.to(self.device))
        (final_costs, audit_rows) = ([], [])
        for start in range(0, total_envs, self.batch_size):
            end = min(start + self.batch_size, total_envs)
            current_bs = end - start
            (batch_mean, batch_var) = (mean[start:end], var[start:end])
            static_info = {key: value[start:end] for (key, value) in info_dict.items()}
            planning_context = self.model.prepare_planning_context(static_info)
            if audit:
                device = next(self.model.parameters()).device
                direct_info = {key: value.to(device) if torch.is_tensor(value) else value for (key, value) in static_info.items()}
                direct_initial = {key: value for (key, value) in direct_info.items() if torch.is_tensor(value)}
                direct_initial.pop('action', None)
                direct_embedding = self.model.encode(direct_initial)['emb']
                direct_goal = self.model._encode_goal(direct_info)
                context_error = float((planning_context['initial_embedding'] - direct_embedding).abs().max().item())
                goal_error = float((planning_context['goal_embedding'] - direct_goal).abs().max().item())
            final_batch_cost = None
            for step in range(self.n_steps):
                candidates = torch.randn(current_bs, self.num_samples, self.horizon, self.action_dim, generator=self.torch_gen, device=self.device, dtype=self.dtype)
                candidates = candidates * batch_var.unsqueeze(1) + batch_mean.unsqueeze(1)
                candidates[:, 0] = batch_mean
                costs = self.model.get_cost_from_planning_context(planning_context, candidates)
                (topk_vals, topk_inds) = torch.topk(costs, k=self.topk, dim=1, largest=False)
                batch_indices = torch.arange(current_bs, device=self.device).unsqueeze(1).expand(-1, self.topk)
                elites = candidates[batch_indices, topk_inds]
                batch_mean = elites.mean(dim=1)
                batch_var = elites.std(dim=1)
                final_batch_cost = topk_vals.mean(dim=1).cpu().tolist()
                if audit:
                    audit_rows.append({'candidate_sha256': _tensor_sha256(candidates), 'costs': costs.detach().cpu(), 'context_embedding_max_error': context_error, 'goal_embedding_max_error': goal_error})
            (mean[start:end], var[start:end]) = (batch_mean, batch_var)
            final_costs.extend(final_batch_cost)
        return ({'actions': mean.detach().cpu(), 'mean': [mean.detach().cpu()], 'var': [var.detach().cpu()], 'costs': final_costs}, audit_rows)

    @torch.inference_mode()
    def solve(self, info_dict: dict, init_action: torch.Tensor | None=None) -> dict:
        if init_action is not None:
            raise ValueError('Cached Actor-CEM owns Actor initialization')
        if self.n_steps not in (8, 30) or self.num_samples != 300 or self.topk != 30:
            raise RuntimeError('Cached-context v1 requires Actor-CEM 300x{8,30}/topk30')
        if not callable(getattr(self.model, 'prepare_planning_context', None)):
            raise TypeError('Model does not implement planning-context caching')
        started = time.perf_counter()
        (outputs, _) = self._solve_cached(info_dict)
        elapsed = time.perf_counter() - started
        total_envs = len(next(iter(info_dict.values())))
        batches = math.ceil(total_envs / self.batch_size)
        stats = {'solve_time': elapsed, 'active_env_decisions': float(total_envs), 'get_cost_calls': float(self.n_steps * batches), 'candidate_action_steps': float(total_envs * self.n_steps * self.num_samples * self.horizon), 'configured_rollout_budget': float(self.n_steps * self.num_samples * self.horizon), 'cem_cost_static_encoder_calls': float(2 * batches), 'cem_cost_uncached_equivalent_static_encoder_calls': float(2 * self.n_steps * batches)}
        self.timing_history.append(stats)
        record = {'solve_index': len(self.cache_records), 'active_envs': total_envs, 'cem_cost_static_encoder_calls': int(2 * batches), 'cem_cost_uncached_equivalent_static_encoder_calls': int(2 * self.n_steps * batches), 'cem_cost_static_encoder_call_reduction_fraction': 1.0 - 1.0 / self.n_steps}
        self.cache_records.append(record)
        outputs.update({'timing': stats, 'evaluation_mode': self.evaluation_mode, 'cache_contract': record})
        return outputs

    def export_trace(self) -> dict:
        return {'schema': 'cached_context_actor_cem_trace_v1', 'cem_iterations': self.n_steps, 'cache_lifetime': 'single_solver_call', 'only_variable': 'reuse_static_context_and_goal_embeddings', 'records': self.cache_records}

class _CEMCaptureCallback(Callback):
    name = 'cached_context_contract_capture'

    def __init__(self) -> None:
        super().__init__(reduction='none')
        self.rows: list[dict] = []

    def reset(self) -> None:
        super().reset()
        self.rows = []

    def compute(self, **state):
        self.rows.append({'candidate_sha256': _tensor_sha256(state['candidates']), 'costs': state['costs'].detach().cpu()})
        return None

class PairedCachedContextCEMContractSolver(CachedContextActorCEMSolver):
    evaluation_mode = 'paired_cached_context_cem_contract'

    def __init__(self, *args, **kwargs) -> None:
        kwargs.pop('callbacks', None)
        super().__init__(*args, callbacks=[], **kwargs)
        self.contract_records: list[dict] = []

    @torch.inference_mode()
    def solve(self, info_dict: dict, init_action: torch.Tensor | None=None) -> dict:
        if init_action is not None:
            raise ValueError('Paired cached-context contract owns initialization')
        initial_rng = self.torch_gen.get_state().clone()
        initial_buffers = _clone_model_buffers(self.model)
        capture = _CEMCaptureCallback()
        self.callbacks = [capture]
        baseline = CEMSolver.solve(self, _clone_info_dict(info_dict), init_action=None)
        baseline_rng = self.torch_gen.get_state().clone()
        baseline_buffers_ok = _model_buffers_equal(initial_buffers, self.model)
        baseline_rows = list(capture.rows)
        self.torch_gen.set_state(initial_rng)
        self.callbacks = []
        (cached, cached_rows) = self._solve_cached(_clone_info_dict(info_dict), audit=True)
        cached_rng = self.torch_gen.get_state().clone()
        cached_buffers_ok = _model_buffers_equal(initial_buffers, self.model)
        if len(baseline_rows) != len(cached_rows):
            raise RuntimeError('Cached-context iteration-count mismatch')
        max_cost_error = 0.0
        candidate_hash_equal = True
        context_error = goal_error = 0.0
        for (original, reused) in zip(baseline_rows, cached_rows):
            candidate_hash_equal &= original['candidate_sha256'] == reused['candidate_sha256']
            max_cost_error = max(max_cost_error, float((original['costs'] - reused['costs']).abs().max().item()))
            context_error = max(context_error, reused['context_embedding_max_error'])
            goal_error = max(goal_error, reused['goal_embedding_max_error'])
        action_error = float((baseline['actions'] - cached['actions']).abs().max().item())
        final_cost_error = float(np.max(np.abs(np.asarray(baseline['costs']) - np.asarray(cached['costs']))))
        rng_equal = torch.equal(baseline_rng, cached_rng)
        buffers_ok = baseline_buffers_ok and cached_buffers_ok
        if context_error != 0.0 or goal_error != 0.0 or max_cost_error != 0.0 or (action_error != 0.0) or (final_cost_error != 0.0) or (not candidate_hash_equal) or (not rng_equal) or (not buffers_ok):
            raise RuntimeError(f'Cached-context CRN mismatch: context={context_error}, goal={goal_error}, costs={max_cost_error}, action={action_error}, final_cost={final_cost_error}, candidate_hash={candidate_hash_equal}, rng={rng_equal}, buffers={buffers_ok}')
        record = {'solve_index': len(self.contract_records), 'active_envs': int(len(next(iter(info_dict.values())))), 'context_embedding_max_error': context_error, 'goal_embedding_max_error': goal_error, 'candidate_cost_max_error': max_cost_error, 'final_action_max_error': action_error, 'final_cost_max_error': final_cost_error, 'candidate_hashes_equal': candidate_hash_equal, 'solver_rng_equal': rng_equal, 'model_buffers_unchanged': buffers_ok, 'iterations_compared': len(cached_rows)}
        self.contract_records.append(record)
        cached.update({'evaluation_mode': self.evaluation_mode, 'cache_contract': record, 'timing': {'active_env_decisions': float(len(next(iter(info_dict.values())))), 'get_cost_calls': float(2 * self.n_steps * math.ceil(len(next(iter(info_dict.values()))) / self.batch_size)), 'candidate_action_steps': float(2 * len(next(iter(info_dict.values()))) * self.n_steps * self.num_samples * self.horizon)}})
        return cached

    def export_trace(self) -> dict:
        return {'schema': 'paired_cached_context_cem8_contract_v1', 'contract': 'same_process_common_random_numbers_all_iterations', 'records': self.contract_records}

class ActorCovCEMSolver(_TimedCEMSolver):
    evaluation_mode = 'actor_cov_cem'

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._pending_initial_std: torch.Tensor | None = None
        self.actor_cov_records: list[dict] = []

    def init_action_distrib(self, n_envs: int, actions: torch.Tensor | None=None) -> tuple[torch.Tensor, torch.Tensor]:
        (mean, baseline_std) = super().init_action_distrib(n_envs, actions)
        if self._pending_initial_std is None:
            raise RuntimeError('Actor-conditioned initial std was not prepared')
        actor_std = self._pending_initial_std
        if actor_std.shape != baseline_std.shape:
            raise RuntimeError(f'Actor std shape {actor_std.shape} != {baseline_std.shape}')
        return (mean, actor_std.to(device=baseline_std.device, dtype=baseline_std.dtype))

    @torch.inference_mode()
    def solve(self, info_dict: dict, init_action: torch.Tensor | None=None) -> dict:
        if init_action is not None:
            raise ValueError('ActorCov-CEM owns Actor initialization')
        if self.n_steps != 8 or self.num_samples != 300 or self.topk != 30:
            raise RuntimeError('ActorCov-CEM v1 requires 300x8/topk30')
        distribution_fn = getattr(self.model, 'get_action_distribution', None)
        if not callable(distribution_fn):
            raise TypeError('Model must implement get_action_distribution')
        if not bool(getattr(self.model, 'actor_warmstart', False)):
            raise RuntimeError('ActorCov-CEM requires actor_warmstart=true')
        (mean, log_std) = distribution_fn(info_dict, horizon=self.horizon)
        actor_std = log_std.exp()
        rms = actor_std.square().mean(dim=(1, 2), keepdim=True).sqrt()
        if not torch.isfinite(actor_std).all() or not torch.isfinite(rms).all():
            raise RuntimeError('Non-finite Actor proposal scale')
        if (rms <= 0).any():
            raise RuntimeError('Degenerate Actor proposal scale RMS')
        normalized_std = actor_std / rms
        initial_std = self.var_scale * normalized_std
        mean_error = float((mean - self.model.get_action(info_dict, horizon=self.horizon)).abs().max().item())
        mean_variance = initial_std.square().mean(dim=(1, 2))
        target_variance = float(self.var_scale ** 2)
        variance_error = float((mean_variance - target_variance).abs().max().item())
        variation = float(initial_std.std(unbiased=False).item())
        if mean_error != 0.0:
            raise RuntimeError(f'Actor mean contract failed: {mean_error}')
        if variance_error > 1e-06:
            raise RuntimeError(f'Initial variance RMS contract failed: {variance_error}')
        if variation <= 0.0:
            raise RuntimeError('Actor-conditioned std has no variation')
        self._pending_initial_std = initial_std.detach().cpu()
        outputs = self._solve_and_record(info_dict, mean)
        self._pending_initial_std = None
        record = {'solve_index': len(self.actor_cov_records), 'actor_mean_max_error': mean_error, 'initial_mean_variance': mean_variance.detach().cpu().tolist(), 'target_mean_variance': target_variance, 'initial_variance_max_error': variance_error, 'initial_std_population_variation': variation, 'initial_std_min': float(initial_std.min().item()), 'initial_std_max': float(initial_std.max().item())}
        self.actor_cov_records.append(record)
        outputs['actor_covariance_contract'] = record
        return outputs

    def export_trace(self) -> dict:
        return {'schema': 'actor_cov_cem8_trace_v1', 'proposal_parameter_semantics': 'standard_deviation', 'normalization': 'per_state_horizon_dimension_rms', 'target_mean_initial_variance': float(self.var_scale ** 2), 'only_variable': 'initial_proposal_covariance_geometry', 'records': self.actor_cov_records}

class PairedActorCovCEMContractSolver(_TimedCEMSolver):
    evaluation_mode = 'paired_actor_cov_cem_contract'

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.contract_records: list[dict] = []

    @torch.inference_mode()
    def solve(self, info_dict: dict, init_action: torch.Tensor | None=None) -> dict:
        if init_action is not None:
            raise ValueError('Paired ActorCov contract owns initialization')
        if self.n_steps != 8 or self.num_samples != 300 or self.topk != 30:
            raise RuntimeError('Paired ActorCov contract requires 300x8/topk30')
        distribution_fn = getattr(self.model, 'get_action_distribution', None)
        if not callable(distribution_fn):
            raise TypeError('Model must implement get_action_distribution')
        generator_state = self.torch_gen.get_state().clone()
        buffers_before = _clone_model_buffers(self.model)
        baseline = CEMSolver.solve(self, _clone_info_dict(info_dict), init_action=None)
        baseline_end_state = self.torch_gen.get_state().clone()
        baseline_buffers_ok = _model_buffers_equal(buffers_before, self.model)
        self.torch_gen.set_state(generator_state)
        (mean, _) = distribution_fn(_clone_info_dict(info_dict), horizon=self.horizon)
        direct_mean = self.model.get_action(_clone_info_dict(info_dict), horizon=self.horizon)
        mean_error = float((mean - direct_mean).abs().max().item())
        isotropic = CEMSolver.solve(self, _clone_info_dict(info_dict), init_action=mean)
        isotropic_end_state = self.torch_gen.get_state().clone()
        isotropic_buffers_ok = _model_buffers_equal(buffers_before, self.model)
        action_error = float((baseline['actions'] - isotropic['actions']).abs().max().item())
        cost_error = float(np.max(np.abs(np.asarray(baseline['costs'], dtype=np.float64) - np.asarray(isotropic['costs'], dtype=np.float64))))
        rng_equal = torch.equal(baseline_end_state, isotropic_end_state)
        if mean_error != 0.0 or action_error != 0.0 or cost_error != 0.0 or (not rng_equal) or (not baseline_buffers_ok) or (not isotropic_buffers_ok):
            raise RuntimeError(f'ActorCov isotropic CRN contract failed: mean={mean_error}, action={action_error}, cost={cost_error}, rng={rng_equal}, buffers={baseline_buffers_ok and isotropic_buffers_ok}')
        record = {'solve_index': len(self.contract_records), 'mean_max_error': mean_error, 'action_max_error': action_error, 'cost_max_error': cost_error, 'solver_rng_equal': rng_equal, 'model_buffers_unchanged': baseline_buffers_ok and isotropic_buffers_ok}
        self.contract_records.append(record)
        num_envs = len(next(iter(info_dict.values())))
        stats = {'active_env_decisions': float(num_envs), 'get_cost_calls': float(2 * self.n_steps * math.ceil(num_envs / self.batch_size)), 'candidate_action_steps': float(2 * num_envs * self.n_steps * self.num_samples * self.horizon), 'configured_rollout_budget': float(2 * self.n_steps * self.num_samples * self.horizon)}
        self.timing_history.append(stats)
        isotropic['timing'] = stats
        isotropic['evaluation_mode'] = self.evaluation_mode
        isotropic['actor_covariance_contract'] = record
        return isotropic

    def export_trace(self) -> dict:
        return {'schema': 'paired_actor_cov_cem8_contract_v1', 'contract': 'same_process_same_state_common_random_numbers', 'records': self.contract_records}

class ProtocolAdaptedICEMSolver(_TimedCEMSolver):
    OFFICIAL_COMMIT = '98c1c1fe2bfc94a87e4658b6c793f4e81bc30203'

    def __init__(self, *args, population_schedule: list[int], actor_mean: bool, noise_beta: float=3.0, alpha: float=0.1, elite_reuse_fraction: float=0.3, init_std_fraction: float=0.5, normalized_action_low: list[float], normalized_action_high: list[float], **kwargs) -> None:
        solver_seed = int(kwargs.get('seed', 0))
        super().__init__(*args, **kwargs)
        self.numpy_gen = np.random.default_rng(solver_seed)
        self.population_schedule = tuple((int(v) for v in population_schedule))
        if len(self.population_schedule) != self.n_steps or min(self.population_schedule) < 20:
            raise ValueError('Invalid frozen iCEM population schedule')
        if self.topk != 10 or self.n_steps != 3:
            raise ValueError('Protocol-adapted iCEM v1 requires 3 iterations/topk=10')
        self.actor_mean = bool(actor_mean)
        self.noise_beta = float(noise_beta)
        self.alpha = float(alpha)
        self.elite_reuse_fraction = float(elite_reuse_fraction)
        self.init_std_fraction = float(init_std_fraction)
        self.normalized_action_low_base = tuple((float(v) for v in normalized_action_low))
        self.normalized_action_high_base = tuple((float(v) for v in normalized_action_high))
        if len(self.normalized_action_low_base) != 2 or len(self.normalized_action_high_base) != 2:
            raise ValueError('Push-T iCEM bounds must contain two primitive-action dimensions')
        self.evaluation_mode = 'actor_mean_icem' if self.actor_mean else 'native_icem'
        self.icem_records: list[dict] = []

    def configure(self, *, action_space, n_envs: int, config) -> None:
        super().configure(action_space=action_space, n_envs=n_envs, config=config)
        if self.horizon != 5 or config.receding_horizon != 5 or config.action_block != 5:
            raise RuntimeError('iCEM v1 requires H=RH=action_block=5')
        self.icem_low = torch.tensor(self.normalized_action_low_base, device=self.device, dtype=self.dtype).repeat(config.action_block)
        self.icem_high = torch.tensor(self.normalized_action_high_base, device=self.device, dtype=self.dtype).repeat(config.action_block)
        if self.icem_low.numel() != self.action_dim:
            raise RuntimeError('Normalized iCEM bound dimension mismatch')

    def _expand_info(self, info_dict: dict, start: int, end: int, population: int) -> dict:
        current_bs = end - start
        expanded = {}
        for (key, value) in info_dict.items():
            batch = value[start:end]
            if torch.is_tensor(value):
                target_dtype = self.dtype if batch.is_floating_point() else None
                batch = batch.to(device=self.device, dtype=target_dtype).unsqueeze(1).expand(current_bs, population, *batch.shape[1:])
            elif isinstance(value, np.ndarray):
                batch = np.repeat(batch[:, None, ...], population, axis=1)
            expanded[key] = batch
        return expanded

    def _colored_noise(self, batch_size: int, population: int) -> torch.Tensor:
        shape = (batch_size, population, self.action_dim, self.horizon)
        samples = self.horizon
        frequencies = np.fft.rfftfreq(samples)
        fmin = max(0.0, 1.0 / samples)
        scale = frequencies.copy()
        cutoff = int(np.sum(scale < fmin))
        if cutoff and cutoff < len(scale):
            scale[:cutoff] = scale[cutoff]
        scale = scale ** (-self.noise_beta / 2.0)
        weights = scale[1:].copy()
        weights[-1] *= (1 + samples % 2) / 2.0
        sigma = 2.0 * np.sqrt(np.sum(weights ** 2)) / samples
        spectrum_shape = (*shape[:-1], len(frequencies))
        real = self.numpy_gen.normal(scale=scale, size=spectrum_shape)
        imag = self.numpy_gen.normal(scale=scale, size=spectrum_shape)
        if not samples % 2:
            imag[..., -1] = 0.0
            real[..., -1] *= np.sqrt(2.0)
        imag[..., 0] = 0.0
        real[..., 0] *= np.sqrt(2.0)
        colored = np.fft.irfft(real + 1j * imag, n=samples, axis=-1) / sigma
        return torch.as_tensor(colored, device=self.device, dtype=self.dtype).transpose(-1, -2)

    @torch.inference_mode()
    def solve(self, info_dict: dict, init_action: torch.Tensor | None=None) -> dict:
        if init_action is not None:
            raise ValueError('Protocol-adapted iCEM owns initialization')
        started = time.perf_counter()
        total_envs = len(next(iter(info_dict.values())))
        midpoint = ((self.icem_low + self.icem_high) / 2)[None, None].expand(total_envs, self.horizon, -1)
        if self.actor_mean:
            if not bool(getattr(self.model, 'actor_warmstart', False)):
                raise RuntimeError('Actor-mean iCEM requires actor_warmstart=true')
            actor_plan = prepare_init_action(self.model, info_dict, None, self.horizon, n_envs=total_envs, action_dim=self.action_dim)
            mean = actor_plan.to(self.device)
        else:
            mean = midpoint.clone()
        half_range = (self.icem_high - self.icem_low) / 2
        initial_std = self.init_std_fraction * half_range
        std = initial_std[None, None].expand(total_envs, self.horizon, -1).clone()
        selected_actions = []
        selected_costs = []
        ranking_entries_total = 0
        newly_scored_total = 0
        reused_unscored_total = 0
        for start in range(0, total_envs, self.batch_size):
            end = min(start + self.batch_size, total_envs)
            current_bs = end - start
            batch_mean = mean[start:end]
            batch_std = std[start:end]
            previous_elites = previous_costs = None
            for (iteration, population) in enumerate(self.population_schedule):
                expanded = self._expand_info(info_dict, start, end, population)
                candidates = self._colored_noise(current_bs, population)
                candidates = candidates * batch_std[:, None] + batch_mean[:, None]
                if iteration == self.n_steps - 1:
                    candidates[:, 0] = batch_mean
                candidates = candidates.clamp(self.icem_low, self.icem_high)
                costs = self.model.get_cost(expanded, candidates)
                newly_scored_total += current_bs * population
                pool_candidates = candidates
                pool_costs = costs
                if previous_elites is not None:
                    keep = min(int(previous_elites.shape[1] * self.elite_reuse_fraction), previous_elites.shape[1])
                    if keep > 0:
                        pool_candidates = torch.cat([candidates, previous_elites[:, :keep]], dim=1)
                        pool_costs = torch.cat([costs, previous_costs[:, :keep]], dim=1)
                        reused_unscored_total += current_bs * keep
                ranking_entries_total += current_bs * pool_candidates.shape[1]
                (elite_costs, elite_indices) = torch.topk(pool_costs, k=self.topk, dim=1, largest=False)
                batch_index = torch.arange(current_bs, device=self.device)[:, None]
                elites = pool_candidates[batch_index, elite_indices]
                elite_mean = elites.mean(dim=1)
                elite_std = elites.std(dim=1, correction=0)
                batch_mean = self.alpha * batch_mean + (1 - self.alpha) * elite_mean
                batch_std = self.alpha * batch_std + (1 - self.alpha) * elite_std
                (previous_elites, previous_costs) = (elites, elite_costs)
            selected_actions.append(previous_elites[:, 0].detach().cpu())
            selected_costs.extend(previous_costs[:, 0].detach().cpu().tolist())
        actions = torch.cat(selected_actions, dim=0)
        elapsed = time.perf_counter() - started
        stats = {'solve_time': elapsed, 'active_env_decisions': float(total_envs), 'get_cost_calls': float(self.n_steps * math.ceil(total_envs / self.batch_size)), 'newly_scored_sequences': float(newly_scored_total), 'reused_unscored_ranking_entries': float(reused_unscored_total), 'ranking_pool_entries': float(ranking_entries_total), 'candidate_action_steps': float(newly_scored_total * self.horizon), 'configured_rollout_budget': float(sum(self.population_schedule) * self.horizon), 'final_rescore_sequences': 0.0}
        self.timing_history.append(stats)
        self.icem_records.append({'solve_index': len(self.icem_records), 'active_envs': total_envs, **stats})
        return {'actions': actions, 'mean': [actions], 'var': [torch.zeros_like(actions)], 'costs': selected_costs, 'timing': stats, 'evaluation_mode': self.evaluation_mode}

    def export_trace(self) -> dict:
        return {'schema': 'protocol_adapted_icem_trace_v1', 'official_source': 'https://github.com/martius-lab/iCEM', 'official_commit': self.OFFICIAL_COMMIT, 'implemented_components': ['powerlaw_colored_noise_beta3', 'population_decay_frozen_schedule', 'within_optimization_elite_memory_30pct', 'distribution_ema_alpha_0.1', 'official_relative_init_std_0.5', 'normalized_action_bound_clipping', 'final_best_candidate'], 'disabled_components': ['cross_replan_shifted_elite_reuse', 'cross_replan_mean_shift'], 'disabled_components_reason': 'H_equals_RH_no_unexecuted_plan_suffix', 'colored_noise_implementation': {'algorithm': 'colorednoise.powerlaw_psd_gaussian_faithful_numpy', 'normalization': 'theoretical_output_variance', 'per_candidate_temporal_std_normalization': False, 'rng': 'solver_local_numpy_generator'}, 'population_schedule': list(self.population_schedule), 'newly_scored_sequences_per_decision': sum(self.population_schedule), 'actor_mean': self.actor_mean, 'records': self.icem_records}

class TwoStartCEM4SelectorSolver(_TimedCEMSolver):
    VALID_SELECTORS = {'cost_argmin', 'action_nearest_pair', 'outcome_nearest_pair'}

    def __init__(self, *args, selector: str, outcome_scale_path: str, branch_seed_offset: int=1000003, **kwargs) -> None:
        seed = int(kwargs.get('seed', 42))
        super().__init__(*args, **kwargs)
        if selector not in self.VALID_SELECTORS:
            raise ValueError(f'Unknown selector {selector!r}')
        if self.n_steps != 4 or self.num_samples != 300 or self.topk != 30:
            raise ValueError('Two-Start v1 requires 300 samples, 4 iterations, topk=30')
        scale_path = Path(outcome_scale_path)
        scale_payload = json.loads(scale_path.read_text())
        if scale_payload.get('schema') != 'intact_terminal_outcome_scale_v1':
            raise RuntimeError('Unexpected outcome-scale schema')
        self.selector = selector
        self.evaluation_mode = f'two_start_cem4_{selector}'
        self.outcome_scale_path = str(scale_path)
        self.outcome_scale_sha256 = hashlib.sha256(scale_path.read_bytes()).hexdigest()
        self.outcome_scale = torch.as_tensor(scale_payload['std'], dtype=self.dtype)
        if not torch.isfinite(self.outcome_scale).all() or (self.outcome_scale <= 0).any():
            raise RuntimeError('Outcome scale must be finite and strictly positive')
        self.branch_seeds = (seed, seed + int(branch_seed_offset))
        self.branch_generators = tuple((torch.Generator(device=self.device).manual_seed(value) for value in self.branch_seeds))
        self.selection_records: list[dict] = []

    def _expanded_info(self, info_dict: dict, start: int, end: int) -> dict:
        current_bs = end - start
        expanded = {}
        for (key, value) in info_dict.items():
            batch = value[start:end]
            if torch.is_tensor(value):
                target_dtype = self.dtype if batch.is_floating_point() else None
                batch = batch.to(device=self.device, dtype=target_dtype).unsqueeze(1).expand(current_bs, self.num_samples, *batch.shape[1:])
            elif isinstance(value, np.ndarray):
                batch = np.repeat(batch[:, None, ...], self.num_samples, axis=1)
            expanded[key] = batch
        return expanded

    def _run_branch(self, expanded_info: dict, initial_mean: torch.Tensor, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, str]]:
        current_bs = initial_mean.shape[0]
        (mean, var) = self.init_action_distrib(current_bs, initial_mean)
        mean = mean.to(self.device)
        var = var.to(self.device)
        final_elites = final_costs = final_outcomes = None
        for _ in range(self.n_steps):
            candidates = torch.randn(current_bs, self.num_samples, self.horizon, self.action_dim, generator=generator, device=self.device, dtype=self.dtype)
            candidates = candidates * var.unsqueeze(1) + mean.unsqueeze(1)
            candidates[:, 0] = mean
            if not callable(getattr(self.model, 'get_cost_and_terminal_outcome', None)):
                raise RuntimeError('Model does not expose terminal candidate outcomes')
            (costs, outcomes) = self.model.get_cost_and_terminal_outcome(expanded_info, candidates)
            (topk_costs, topk_indices) = torch.topk(costs, k=self.topk, dim=1, largest=False)
            batch_index = torch.arange(current_bs, device=self.device)[:, None]
            elites = candidates[batch_index, topk_indices]
            elite_outcomes = outcomes[batch_index, topk_indices]
            mean = elites.mean(dim=1)
            var = elites.std(dim=1)
            (final_elites, final_costs, final_outcomes) = (elites, topk_costs, elite_outcomes)
        pool_hashes = {'elite_candidates_sha256': _tensor_sha256(final_elites), 'elite_costs_sha256': _tensor_sha256(final_costs), 'elite_outcomes_sha256': _tensor_sha256(final_outcomes)}
        return (mean, var, final_elites, final_costs, final_outcomes, pool_hashes)

    @staticmethod
    def _choose_pair(left_vectors: torch.Tensor, right_vectors: torch.Tensor, left_candidates: torch.Tensor, right_candidates: torch.Tensor, left_costs: torch.Tensor, right_costs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        distances = torch.cdist(left_vectors.float(), right_vectors.float())
        flat = distances.flatten(1).argmin(dim=1)
        right_count = right_vectors.shape[1]
        left_index = flat // right_count
        right_index = flat % right_count
        batch = torch.arange(left_vectors.shape[0], device=left_vectors.device)
        left_cost = left_costs[batch, left_index]
        right_cost = right_costs[batch, right_index]
        choose_left = left_cost <= right_cost
        selected = torch.where(choose_left[:, None, None], left_candidates[batch, left_index], right_candidates[batch, right_index])
        selected_cost = torch.where(choose_left, left_cost, right_cost)
        pair_distance = distances[batch, left_index, right_index]
        selected_branch = torch.where(choose_left, torch.zeros_like(left_index), torch.ones_like(right_index))
        return (selected, selected_cost, pair_distance, selected_branch)

    @torch.inference_mode()
    def solve(self, info_dict: dict, init_action: torch.Tensor | None=None) -> dict:
        if init_action is not None:
            raise ValueError('Two-Start CEM does not accept external init_action')
        if not bool(getattr(self.model, 'actor_warmstart', False)):
            raise RuntimeError('Two-Start CEM requires actor_warmstart=true')
        started = time.perf_counter()
        total_envs = len(next(iter(info_dict.values())))
        initial = prepare_init_action(self.model, info_dict, None, self.horizon, n_envs=total_envs, action_dim=self.action_dim)
        selected_actions = []
        selected_costs = []
        solve_records = []
        scale = self.outcome_scale.to(self.device)
        for start in range(0, total_envs, self.batch_size):
            end = min(start + self.batch_size, total_envs)
            expanded = self._expanded_info(info_dict, start, end)
            branches = [self._run_branch(expanded, initial[start:end], generator) for generator in self.branch_generators]
            (_, _, left_candidates, left_costs, left_outcomes, left_hashes) = branches[0]
            (_, _, right_candidates, right_costs, right_outcomes, right_hashes) = branches[1]
            if left_outcomes.shape[-1] != scale.numel():
                raise RuntimeError('Outcome scale dimension mismatch')
            if self.selector == 'cost_argmin':
                candidates = torch.cat([left_candidates, right_candidates], dim=1)
                costs = torch.cat([left_costs, right_costs], dim=1)
                index = costs.argmin(dim=1)
                batch = torch.arange(end - start, device=self.device)
                selected = candidates[batch, index]
                selected_cost = costs[batch, index]
                pair_distance = None
                selected_branch = (index >= self.topk).long()
            elif self.selector == 'action_nearest_pair':
                (selected, selected_cost, pair_distance, selected_branch) = self._choose_pair(left_candidates[:, :, 0], right_candidates[:, :, 0], left_candidates, right_candidates, left_costs, right_costs)
            else:
                (selected, selected_cost, pair_distance, selected_branch) = self._choose_pair(left_outcomes / scale, right_outcomes / scale, left_candidates, right_candidates, left_costs, right_costs)
            selected_actions.append(selected.detach().cpu())
            selected_costs.extend(selected_cost.detach().cpu().tolist())
            branches_cpu = selected_branch.detach().cpu().tolist()
            distances_cpu = [None] * len(branches_cpu) if pair_distance is None else pair_distance.detach().cpu().tolist()
            solve_records.extend(({'selected_branch': int(branch), 'nearest_pair_distance': None if distance is None else float(distance), 'left_pool_hashes': left_hashes, 'right_pool_hashes': right_hashes} for (branch, distance) in zip(branches_cpu, distances_cpu)))
        actions = torch.cat(selected_actions, dim=0)
        elapsed = time.perf_counter() - started
        stats = {'solve_time': elapsed, 'active_env_decisions': float(total_envs), 'get_cost_calls': float(2 * self.n_steps * math.ceil(total_envs / self.batch_size)), 'candidate_action_steps': float(total_envs * 2 * self.n_steps * self.num_samples * self.horizon), 'configured_rollout_budget': float(2 * self.n_steps * self.num_samples * self.horizon)}
        self.timing_history.append(stats)
        self.selection_records.append({'solve_index': len(self.selection_records), 'active_envs': total_envs, 'selector': self.selector, 'records': solve_records})
        return {'actions': actions, 'mean': [actions], 'var': [torch.zeros_like(actions)], 'costs': selected_costs, 'timing': stats, 'evaluation_mode': self.evaluation_mode}

    def export_trace(self) -> dict:
        return {'schema': 'two_start_cem4_selector_trace_v1', 'selector': self.selector, 'branch_seeds': list(self.branch_seeds), 'outcome_scale_path': self.outcome_scale_path, 'outcome_scale_sha256': self.outcome_scale_sha256, 'total_search_sequences_per_solve': 2400, 'selection_records': self.selection_records}

class _FinalEliteContractCallback(Callback):
    name = 'final_elite_contract'

    def __init__(self) -> None:
        super().__init__(reduction='none')

    def compute(self, **state):
        if int(state['step']) != 3:
            return None
        return {'elite_candidates_sha256': _tensor_sha256(state['topk_candidates']), 'elite_costs_sha256': _tensor_sha256(state['topk_vals'])}

class TwoStartCEM4CRNContractSolver(TwoStartCEM4SelectorSolver):
    evaluation_mode = 'two_start_cem4_crn_contract'

    def __init__(self, *args, **kwargs) -> None:
        kwargs['selector'] = 'cost_argmin'
        super().__init__(*args, **kwargs)
        self.contract_records: list[dict] = []

    @torch.inference_mode()
    def solve(self, info_dict: dict, init_action: torch.Tensor | None=None) -> dict:
        if init_action is not None:
            raise ValueError('CRN contract does not accept external init_action')
        total_envs = len(next(iter(info_dict.values())))
        if total_envs != 1 or self.batch_size != 1:
            raise RuntimeError('CRN contract is intentionally restricted to one state')
        callback = _FinalEliteContractCallback()
        original_callbacks = self.callbacks
        initial_rng = self.torch_gen.get_state().clone()
        self.callbacks = [callback]
        canonical = CEMSolver.solve(self, _clone_info_dict(info_dict), init_action=None)
        canonical_final_rng = self.torch_gen.get_state().clone()
        self.callbacks = original_callbacks
        self.torch_gen.set_state(initial_rng)
        initial = prepare_init_action(self.model, info_dict, None, self.horizon, n_envs=1, action_dim=self.action_dim)
        expanded = self._expanded_info(_clone_info_dict(info_dict), 0, 1)
        (mean, var, elites, costs, _, hashes) = self._run_branch(expanded, initial, self.torch_gen)
        custom_final_rng = self.torch_gen.get_state().clone()
        canonical_trace = canonical['callbacks'][callback.output_key][0][-1]
        action_error = float((canonical['actions'] - mean.cpu()).abs().max())
        variance_error = float((canonical['var'][0] - var.cpu()).abs().max())
        elite_equal = canonical_trace['elite_candidates_sha256'] == hashes['elite_candidates_sha256']
        cost_equal = canonical_trace['elite_costs_sha256'] == hashes['elite_costs_sha256']
        rng_equal = torch.equal(canonical_final_rng, custom_final_rng)
        if action_error != 0.0 or variance_error != 0.0 or (not elite_equal) or (not cost_equal) or (not rng_equal):
            raise RuntimeError(f'Custom CEM-4 branch is not canonical: action={action_error}, var={variance_error}, elite={elite_equal}, cost={cost_equal}, rng={rng_equal}')
        self.contract_records.append({'max_mean_error': action_error, 'max_variance_error': variance_error, 'final_elite_candidates_equal': elite_equal, 'final_elite_costs_equal': cost_equal, 'final_rng_equal': rng_equal, 'canonical_elite_candidates_sha256': canonical_trace['elite_candidates_sha256'], 'canonical_elite_costs_sha256': canonical_trace['elite_costs_sha256']})
        return {**canonical, 'evaluation_mode': self.evaluation_mode, 'timing': {'configured_rollout_budget': 1200.0 * self.horizon, 'active_env_decisions': 1.0}}

    def export_trace(self) -> dict:
        return {'schema': 'two_start_cem4_crn_contract_v1', 'installed_variance_update': 'torch.std(dim=1, correction=1_default)', 'records': self.contract_records}

class ActorCEMContractSolver(ActorCEMSolver):
    evaluation_mode = 'actor_cem_contract'

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.trace_records: list[dict] = []

    @torch.inference_mode()
    def solve(self, info_dict: dict, init_action: torch.Tensor | None=None) -> dict:
        outputs = super().solve(info_dict, init_action=init_action)
        self.trace_records.append({'solve_index': len(self.trace_records), 'goal_fingerprints': _goal_fingerprints(info_dict), 'final_actions': outputs['actions'].detach().cpu().tolist(), 'final_costs': list(outputs.get('costs', [])), 'trace_kind': 'unmodified_actor_cem_contract'})
        return outputs

    def export_trace(self) -> dict:
        return {'schema': 'actor_cem_contract_trace_v1', 'stages': [30], 'records': self.trace_records}

class ProgressiveActorCEMTraceSolver(ActorCEMSolver):
    evaluation_mode = 'progressive_actor_cem_trace'

    def __init__(self, *args, trace_stages=TRACE_ITERATIONS, **kwargs) -> None:
        trace_callback = ProgressiveCEMTraceCallback(tuple(trace_stages))
        callbacks = list(kwargs.pop('callbacks', []) or [])
        callbacks.append(trace_callback)
        super().__init__(*args, callbacks=callbacks, **kwargs)
        self.trace_callback = trace_callback
        self.trace_stages = tuple((int(stage) for stage in trace_stages))
        if self.trace_stages != TRACE_ITERATIONS:
            raise ValueError(f'Canonical trace stages must be {TRACE_ITERATIONS}, got {self.trace_stages}')
        if self.n_steps != 30 or self.num_samples != 300 or self.topk != 30:
            raise ValueError('Progressive trace requires canonical Actor-CEM 300x30/topk30')
        self.trace_records: list[dict] = []

    @torch.inference_mode()
    def solve(self, info_dict: dict, init_action: torch.Tensor | None=None) -> dict:
        outputs = super().solve(info_dict, init_action=init_action)
        callback_history = outputs.get('callbacks', {}).get(self.trace_callback.output_key)
        if callback_history is None:
            raise RuntimeError('Progressive callback output is missing')
        if any((len(batch) != len(self.trace_stages) for batch in callback_history)):
            raise RuntimeError('Progressive callback did not emit every stage')
        self.trace_records.append({'solve_index': len(self.trace_records), 'goal_fingerprints': _goal_fingerprints(info_dict), 'stage_records_by_batch': callback_history, 'final_actions': outputs['actions'].detach().cpu().tolist(), 'final_costs': list(outputs.get('costs', [])), 'trace_kind': 'read_only_progressive_actor_cem'})
        return outputs

    def export_trace(self) -> dict:
        return {'schema': 'progressive_actor_cem_trace_v1', 'stages': list(self.trace_stages), 'search_sample_budgets': [self.num_samples * stage for stage in self.trace_stages], 'primary_decision_scope': 'first_action_block', 'split_half_semantics': 'same_iteration_shared_distribution', 'records': self.trace_records}

def _clone_info_dict(info_dict: dict) -> dict:
    cloned = {}
    for (key, value) in info_dict.items():
        if torch.is_tensor(value):
            cloned[key] = value.detach().clone()
        elif isinstance(value, np.ndarray):
            cloned[key] = value.copy()
        else:
            cloned[key] = copy.deepcopy(value)
    return cloned

def _capture_rng_state(generator: torch.Generator) -> dict:
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch_cpu': torch.get_rng_state().clone(), 'torch_cuda': [state.clone() for state in torch.cuda.get_rng_state_all()], 'solver': generator.get_state().clone()}

def _restore_rng_state(state: dict, generator: torch.Generator) -> None:
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch_cpu'])
    torch.cuda.set_rng_state_all(state['torch_cuda'])
    generator.set_state(state['solver'])

def _rng_states_equal(left: dict, right: dict) -> bool:
    numpy_equal = left['numpy'][0] == right['numpy'][0] and np.array_equal(left['numpy'][1], right['numpy'][1]) and (left['numpy'][2:] == right['numpy'][2:])
    return bool(left['python'] == right['python'] and numpy_equal and torch.equal(left['torch_cpu'], right['torch_cpu']) and (len(left['torch_cuda']) == len(right['torch_cuda'])) and all((torch.equal(a, b) for (a, b) in zip(left['torch_cuda'], right['torch_cuda']))) and torch.equal(left['solver'], right['solver']))

def _clone_model_buffers(model) -> dict[str, torch.Tensor]:
    return {name: value.detach().clone() for (name, value) in model.named_buffers()}

def _model_buffers_equal(before: dict, model) -> bool:
    after = dict(model.named_buffers())
    return set(before) == set(after) and all((torch.equal(value, after[name]) for (name, value) in before.items()))

def _tensor_sha256(value: torch.Tensor) -> str:
    digest = hashlib.sha256()
    cpu = value.detach().cpu().contiguous()
    digest.update(str(cpu.dtype).encode('ascii'))
    digest.update(str(tuple(cpu.shape)).encode('ascii'))
    digest.update(cpu.numpy().tobytes())
    return digest.hexdigest()

class PairedActorCEMTraceContractSolver(ActorCEMSolver):
    evaluation_mode = 'paired_actor_cem_trace_contract'

    def __init__(self, *args, trace_stages=TRACE_ITERATIONS, **kwargs) -> None:
        if kwargs.get('callbacks'):
            raise ValueError('Paired contract owns its callbacks')
        super().__init__(*args, callbacks=[], **kwargs)
        self.trace_callback = ProgressiveCEMTraceCallback(tuple(trace_stages), verify_non_mutation=True)
        self.trace_stages = tuple((int(stage) for stage in trace_stages))
        if self.trace_stages != TRACE_ITERATIONS:
            raise ValueError(f'Canonical trace stages must be {TRACE_ITERATIONS}')
        if self.n_steps != 30 or self.num_samples != 300 or self.topk != 30:
            raise ValueError('Paired trace contract requires Actor-CEM 300x30/topk30')
        self.trace_records: list[dict] = []

    @torch.inference_mode()
    def solve(self, info_dict: dict, init_action: torch.Tensor | None=None) -> dict:
        if init_action is not None:
            raise ValueError('Paired Actor-CEM does not accept external init_action')
        if not callable(getattr(self.model, 'get_action', None)):
            raise TypeError('Paired Actor-CEM requires model.get_action')
        if not bool(getattr(self.model, 'actor_warmstart', False)):
            raise RuntimeError('Paired Actor-CEM requires actor_warmstart=true')
        initial_rng = _capture_rng_state(self.torch_gen)
        initial_solver_rng_hash = _tensor_sha256(initial_rng['solver'])
        initial_model_buffers = _clone_model_buffers(self.model)
        self.callbacks = []
        contract_info = _clone_info_dict(info_dict)
        contract_started = time.perf_counter()
        contract = CEMSolver.solve(self, contract_info, init_action=None)
        contract_time = time.perf_counter() - contract_started
        contract_end_rng = _capture_rng_state(self.torch_gen)
        contract_buffers_equal = _model_buffers_equal(initial_model_buffers, self.model)
        _restore_rng_state(initial_rng, self.torch_gen)
        self.callbacks = [self.trace_callback]
        progressive_info = _clone_info_dict(info_dict)
        progressive_started = time.perf_counter()
        progressive = CEMSolver.solve(self, progressive_info, init_action=None)
        progressive_time = time.perf_counter() - progressive_started
        progressive_end_rng = _capture_rng_state(self.torch_gen)
        progressive_buffers_equal = _model_buffers_equal(initial_model_buffers, self.model)
        action_error = float((contract['actions'] - progressive['actions']).abs().max().item())
        contract_cost = np.asarray(contract.get('costs', []), dtype=np.float64)
        progressive_cost = np.asarray(progressive.get('costs', []), dtype=np.float64)
        cost_error = float(np.max(np.abs(contract_cost - progressive_cost)))
        contract_end_hash = _tensor_sha256(contract_end_rng['solver'])
        progressive_end_hash = _tensor_sha256(progressive_end_rng['solver'])
        rng_equal = _rng_states_equal(contract_end_rng, progressive_end_rng)
        buffers_equal = contract_buffers_equal and progressive_buffers_equal
        if action_error != 0.0 or cost_error != 0.0 or (not rng_equal) or (not buffers_equal):
            raise RuntimeError(f'Paired CRN mismatch: action={action_error}, cost={cost_error}, rng_equal={rng_equal}, buffers_equal={buffers_equal}')
        callback_history = progressive.get('callbacks', {}).get(self.trace_callback.output_key)
        if callback_history is None:
            raise RuntimeError('Paired progressive callback output is missing')
        if any((len(batch) != len(self.trace_stages) for batch in callback_history)):
            raise RuntimeError('Paired callback did not emit every stage')
        record = {'solve_index': len(self.trace_records), 'goal_fingerprints': _goal_fingerprints(info_dict), 'paired_max_action_error': action_error, 'paired_max_cost_error': cost_error, 'initial_solver_rng_sha256': initial_solver_rng_hash, 'contract_final_solver_rng_sha256': contract_end_hash, 'progressive_final_solver_rng_sha256': progressive_end_hash, 'paired_solver_rng_equal': rng_equal, 'paired_global_rng_equal': rng_equal, 'model_buffers_unchanged': buffers_equal, 'callback_tensor_mutation_count': self.trace_callback.tensor_mutation_count, 'contract_solve_time_diagnostic_only': contract_time, 'progressive_solve_time_diagnostic_only': progressive_time, 'stage_records_by_batch': callback_history}
        self.trace_records.append(record)
        num_envs = len(next(iter(info_dict.values())))
        stats = {'paired_contract_solve_time': contract_time + progressive_time, 'get_cost_calls': float(2 * self.n_steps * math.ceil(num_envs / self.batch_size)), 'candidate_action_steps': float(2 * num_envs * self.n_steps * self.num_samples * self.horizon), 'configured_rollout_budget': float(2 * self.n_steps * self.num_samples * self.horizon)}
        self.timing_history.append(stats)
        progressive['timing'] = stats
        progressive['evaluation_mode'] = self.evaluation_mode
        return progressive

    def export_trace(self) -> dict:
        return {'schema': 'paired_actor_cem_trace_contract_v1', 'contract': 'same_process_same_input_same_solver_state_common_rng', 'stages': list(self.trace_stages), 'records': self.trace_records}
