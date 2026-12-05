from functools import lru_cache
import math
import numpy as np
from scipy.integrate import quad
from scipy.special import betainc, betaln
from scipy.stats import beta

@lru_cache(maxsize=100000)
def posterior_q(rescued, broken, unchanged, delta=0.02):
    if min(rescued, broken, unchanged) < 0 or not 0 <= delta < 1:
        raise ValueError('Invalid paired counts or tolerance')
    (ar, ab, au) = (rescued + 0.5, broken + 0.5, unchanged + 0.5)
    if delta == 0:
        return float(betainc(ab, ar, 0.5))
    a = ar + ab
    norm = betaln(a, au)

    def integrand(s):
        density = math.exp((a - 1) * math.log(s) + (au - 1) * math.log1p(-s) - norm)
        return density * betainc(ab, ar, (1 + delta / s) / 2)
    value = betainc(a, au, delta) + quad(integrand, delta, 1, epsabs=1e-09, limit=150)[0]
    return float(np.clip(value, 0, 1))

def q_for(candidate, reference, delta=0.02):
    (c, f) = (np.asarray(candidate, bool), np.asarray(reference, bool))
    if c.shape != f.shape or c.ndim != 1 or (not len(c)):
        raise ValueError('Paired vectors must have equal nonzero lengths')
    r = int(np.sum(c & ~f))
    b = int(np.sum(~c & f))
    return posterior_q(r, b, len(c) - r - b, delta)

def select(vectors, method, cap, delta=0.02, tau=0.95, looks=(10, 20, 40, 60, 80, 100), full_budget=9000):
    budgets = sorted((b for b in vectors if b != full_budget))
    nmax = len(vectors[full_budget])
    if not budgets or any((len(x) != nmax for x in vectors.values())):
        raise ValueError('Incomplete or unpaired candidate grid')
    looks = tuple((n for n in looks if n <= nmax))
    if not looks or cap < 0:
        raise ValueError('Invalid looks/cap')
    reference = np.asarray(vectors[full_budget], bool)
    (consumed, reference_n, trace) = (0, 0, [])

    def result(budget, reason, stop_n=0, q=None):
        return dict(budget=int(budget), reason=reason, certified=reason == 'certified', stop_n=int(stop_n), q_stop=q, candidate_evaluations=int(consumed), reference_evaluations=int(reference_n), total_evaluations=int(consumed + reference_n), cap=int(cap), trace=trace)
    if method in ('empirical', 'fixed_posterior'):
        n = min(nmax, cap // (len(budgets) + 1))
        if n == 0:
            return result(full_budget, 'cap_exhausted')
        (consumed, reference_n) = (len(budgets) * n, n)
        eligible = []
        for b in budgets:
            c = np.asarray(vectors[b], bool)[:n]
            q = q_for(c, reference[:n], delta)
            degradation = float(reference[:n].mean() - c.mean())
            accepted = degradation <= delta + 1e-12 if method == 'empirical' else q >= tau
            trace.append(dict(budget=b, n=n, q=q, accepted=bool(accepted)))
            if accepted:
                eligible.append((b, q))
        if eligible:
            (b, q) = eligible[0]
            return result(b, 'empirical_accept' if method == 'empirical' else 'certified', n, q)
        return result(full_budget, 'no_certificate')
    if method not in ('psbc', 'ordered_fixed'):
        raise ValueError(method)
    for b in budgets:
        prev = 0
        for n in looks if method == 'psbc' else (looks[-1],):
            extra = n - prev
            if consumed + extra + max(reference_n, n) > cap:
                return result(full_budget, 'cap_exhausted')
            consumed += extra
            reference_n = max(reference_n, n)
            prev = n
            q = q_for(np.asarray(vectors[b])[:n], reference[:n], delta)
            decision = 'certified' if q >= tau else 'rejected' if q <= 1 - tau else 'uncertain'
            trace.append(dict(budget=b, n=n, q=q, decision=decision))
            if decision == 'certified':
                return result(b, 'certified', n, q)
            if decision == 'rejected':
                break
    return result(full_budget, 'no_certificate')

def validation_statistics(candidate, reference, delta=0.02, alpha=0.05, simultaneous=1):
    (c, f) = (np.asarray(candidate, bool), np.asarray(reference, bool))
    if len(c) == 0 or c.shape != f.shape:
        raise ValueError('Invalid validation vectors')
    n = len(c)
    (r, b) = (int(np.sum(c & ~f)), int(np.sum(~c & f)))
    tail = alpha / (4 * simultaneous)

    def bounds(k):
        return (0.0 if k == 0 else float(beta.ppf(tail, k, n - k + 1)), 1.0 if k == n else float(beta.ppf(1 - tail, k + 1, n - k)))
    (lr, ur) = bounds(r)
    (lb, ub) = bounds(b)
    (lower, upper) = (lb - ur, ub - lr)
    return dict(validation_n=n, full_sr=float(f.mean()), selected_sr=float(c.mean()), degradation=(b - r) / n, rescued=r, broken=b, degradation_lower=lower, degradation_upper=upper, observed_exceeds_tolerance=bool((b - r) / n > delta + 1e-12), validation_conclusion='violation_supported' if lower > delta else 'noninferiority_supported' if upper <= delta else 'inconclusive')
