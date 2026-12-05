from dataclasses import dataclass
import torch

@dataclass(frozen=True)
class StopConfig:
    threshold: float = 0.01
    patience: int = 2
    min_iterations: int = 3
    ema_weight: float = 0.5

    def __post_init__(self):
        if self.threshold < 0 or self.patience < 1 or self.min_iterations < 1:
            raise ValueError('Invalid stopping parameters')
        if not 0 < self.ema_weight <= 1:
            raise ValueError('EMA weight must be in (0,1]')

@torch.inference_mode()
def search(mean, std, score, *, generator, samples=300, elites=30, max_iterations=30, stopping=None):
    if not 1 < elites <= samples or max_iterations < 1:
        raise ValueError('Invalid CEM dimensions')
    (mean, std) = (mean.clone(), std.clone())
    if mean.shape != std.shape or mean.ndim != 3:
        raise ValueError('Expected matching [states,horizon,action] tensors')
    n = len(mean)
    active = torch.arange(n, device=mean.device)
    depths = torch.zeros(n, dtype=torch.long, device=mean.device)
    streak = torch.zeros_like(depths)
    previous = torch.full((n,), float('nan'), device=mean.device, dtype=mean.dtype)
    final_cost = previous.clone()
    traces = []
    for step in range(1, max_iterations + 1):
        candidates = torch.randn(len(active), samples, *mean.shape[1:], device=mean.device, dtype=mean.dtype, generator=generator)
        candidates = candidates * std[active, None] + mean[active, None]
        candidates[:, 0] = mean[active]
        costs = score(active, candidates)
        if costs.shape != (len(active), samples) or not torch.isfinite(costs).all():
            raise ValueError('Nonfinite or incorrectly shaped candidate costs')
        (values, indices) = costs.topk(elites, dim=1, largest=False)
        selected = candidates[torch.arange(len(active), device=mean.device)[:, None], indices]
        mean[active] = selected.mean(dim=1)
        std[active] = selected.std(dim=1)
        elite_cost = values.mean(dim=1)
        final_cost[active] = elite_cost
        depths[active] += 1
        stop = torch.zeros(len(active), dtype=torch.bool, device=mean.device)
        if stopping is not None:
            old = previous[active]
            ema = torch.where(torch.isnan(old), elite_cost, stopping.ema_weight * elite_cost + (1 - stopping.ema_weight) * old)
            improvement = (old - ema) / old.abs().clamp_min(1e-08)
            stalled = torch.isfinite(old) & (improvement < stopping.threshold)
            streak[active] = torch.where(stalled, streak[active] + 1, 0)
            previous[active] = ema
            stop = (streak[active] >= stopping.patience) & (step >= stopping.min_iterations)
        traces.append({'iteration': step, 'active_states': active.cpu().tolist(), 'stopped_states': active[stop].cpu().tolist(), 'candidate_sequences': len(active) * samples})
        active = active[~stop]
        if len(active) == 0:
            break
    return dict(mean=mean, std=std, costs=final_cost, iterations=depths, candidate_sequences=depths * samples, trace=traces)
