import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np
METHODS = ['full', 'psbc', 'adaptive_low', 'adaptive_medium', 'adaptive_high']

def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [100 * (center - half), 100 * (center + half)]

def summarize(root):
    protocol = json.loads((root / 'formal_protocol.json').read_text())
    rows = []
    by_method = {}
    reference_ids = None
    sources = []
    for method in METHODS:
        outcomes = []
        depths = []
        seconds = 0.0
        candidate_count = 0
        ids = []
        groups = []
        for g in range(5):
            folder = root / 'validation' / method / ('validation_%02d' % g)
            p = folder / 'results.txt.json'
            if not p.exists():
                raise FileNotFoundError(p)
            data = json.loads(p.read_text())
            launch = json.loads((folder / 'launch.json').read_text())
            m = data['metrics']
            trace = data['solver_trace']['records']
            timing = m['solver_timing']
            success = [bool(x) for x in m['episode_successes']]
            assert len(success) == 100
            d = [int(v) for r in trace for v in r['iterations']]
            counts = sum((r['candidate_sequences'] for r in trace))
            assert counts == 300 * sum(d) == timing['candidate_sequences_sum']
            assert len(d) == timing['active_env_decisions_sum']
            assert all((1 <= v <= 30 for v in d))
            if method in ['full', 'psbc']:
                assert set(d) == {30 if method == 'full' else 8}
            mp = Path(next((x.split('=', 1)[1] for x in launch['command'] if x.startswith('+eval.exact_manifest='))))
            if not mp.exists():
                mp = root / 'manifests' / mp.name
            manifest = json.loads(mp.read_text())
            assert data['eval_episodes'] == manifest['episode_ids'], 'Executed episode mismatch'
            assert data['eval_start_steps'] == manifest['start_steps'], 'Executed start-state mismatch'
            assert data['num_samples'] == 300 and data['horizon'] == 5 and (data['action_block'] == 5)
            assert hashlib.sha256(mp.read_bytes()).hexdigest() == launch['manifest_sha256']
            ids.extend(zip(manifest['episode_ids'], manifest['start_steps']))
            outcomes.extend(success)
            depths.extend(d)
            candidate_count += counts
            seconds += timing['solve_time_sum']
            groups.append(dict(group=g, gpu=launch['gpu'], sr=100 * sum(success) / 100, planning_seconds_per_episode=timing['solve_time_sum'] / 100))
            sources.append(dict(method=method, group=g, path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        if reference_ids is None:
            reference_ids = ids
        else:
            assert ids == reference_ids, 'Episode identity/order mismatch'
        assert len(set(ids)) == 500, 'Duplicated held-out state/goal pairs'
        by_method[method] = outcomes
        rows.append(dict(method=method, n=500, successes=sum(outcomes), sr=100 * sum(outcomes) / 500, sr_ci95=wilson(sum(outcomes), 500), candidates_per_episode=candidate_count / 500, planning_seconds_per_episode=seconds / 500, iterations_mean=float(np.mean(depths)), iterations_p10=float(np.quantile(depths, 0.1)), iterations_p90=float(np.quantile(depths, 0.9)), state_decisions=len(depths), groups=groups))
    rng = np.random.default_rng(20261119)
    bootstrap = rng.integers(0, 500, size=(10000, 500))
    psbc = np.asarray(by_method['psbc'], dtype=float)
    for row in rows:
        diff = np.asarray(by_method[row['method']], dtype=float) - psbc
        row['delta_sr_vs_psbc_pp'] = 100 * float(diff.mean())
        row['paired_bootstrap_ci95_vs_psbc_pp'] = (100 * np.quantile(diff[bootstrap].mean(1), [0.025, 0.975])).tolist()
    output = dict(protocol=protocol, rows=rows, sources=sources, notes=['Planning time is synchronized, warmed, batch-amortized planner time, not single-episode end-to-end latency.', 'PSBC is the previously deployed 2400 configuration, not a mean across calibration repetitions.', 'Adaptive is a custom online cost-stall baseline.'])
    (root / 'table_results.json').write_text(json.dumps(output, indent=2))
    cols = ['method', 'n', 'successes', 'sr', 'sr_ci95', 'candidates_per_episode', 'planning_seconds_per_episode', 'iterations_mean', 'iterations_p10', 'iterations_p90']
    with (root / 'table_results.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(dict(rows=rows, notes=output['notes'])), flush=True)
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    summarize(parser.parse_args().root)
