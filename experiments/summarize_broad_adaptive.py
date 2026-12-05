import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np
METHODS = ['full', 'psbc', 'adaptive_low', 'adaptive_medium', 'adaptive_high']
LABELS = {'intact_cube': 'INTACT / Cube', 'intact_reacher': 'INTACT / Reacher', 'intact_tworoom': 'INTACT / TwoRoom', 'lewm_pusht': 'LeWM / Push-T', 'fast_lewm_pusht': 'Fast-LeWM / Push-T'}

def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    denom = 1 + z * z / n
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    center = (p + z * z / (2 * n)) / denom
    return [100 * (center - half), 100 * (center + half)]

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def audit_case(root, case, c, site):
    frozen = json.loads((root / 'configs' / case / 'frozen.json').read_text())
    assert (root / 'configs' / case / 'complete.json').exists()
    smoke = json.loads((root / 'smoke' / case / 'fixed_contract' / 'smoke' / 'capture.json').read_text())
    assert smoke['solver_trace']['contract_passed'], 'Native CEM contract missing'
    vectors = {}
    rows = []
    sources = []
    ref_ids = None
    for method in METHODS:
        success = []
        depths = []
        seconds = 0
        count = 0
        ids = []
        groups = []
        for group in range(5):
            folder = root / 'validation' / case / method / ('validation_%02d' % group)
            p = folder / 'capture.json'
            d = json.loads(p.read_text())
            launch = json.loads((folder / 'launch.json').read_text())
            completion = json.loads((folder / 'completion.json').read_text())
            assert completion['exit_code'] == 0
            manifest_path = root / 'manifests' / case / ('validation_%02d.json' % group)
            m = json.loads(manifest_path.read_text())
            assert digest(manifest_path) == launch['manifest_sha256']
            e = [x for x in d['evaluations'] if isinstance(x['metrics'], dict) and 'episode_successes' in x['metrics']][-1]
            assert e['episodes'] == m['episode_ids'] and e['start_steps'] == m['start_steps']
            assert e['goal_offset'] == m['goal_offset_steps']
            s = e['metrics']['episode_successes']
            assert len(s) == 100
            trace = d['solver_trace']
            t = d['solver_timing']
            dep = [int(v) for r in trace['records'] for v in r['iterations']]
            candidate_count = sum((r['candidate_sequences'] for r in trace['records']))
            assert candidate_count == 300 * sum(dep) == t['candidate_sequences_sum']
            assert len(dep) == t['active_env_decisions_sum']
            assert all((1 <= v <= 30 for v in dep))
            if method in ['full', 'psbc']:
                expected = 30 if method == 'full' else c['budget'] // 300
                assert set(dep) == {expected} and trace['stopping'] is None
            else:
                threshold = frozen['choices'][method.split('_')[1]]['threshold']
                assert trace['stopping']['threshold'] == threshold
                assert all((v >= 3 for v in dep))
                assert launch['started_unix'] >= frozen['locked_unix']
            success.extend([bool(v) for v in s])
            depths.extend(dep)
            seconds += t['solve_time_sum']
            count += candidate_count
            ids.extend(zip(e['episodes'], e['start_steps']))
            groups.append(dict(group=group, gpu=launch['gpu'], planning_seconds_per_episode=t['solve_time_sum'] / 100, successes=sum(s)))
            sources.append(dict(case=case, method=method, group=group, path=str(p), sha256=digest(p)))
        assert len(set(ids)) == 500
        dev = json.loads((root / 'manifests' / case / 'development.json').read_text())
        assert not set((x[0] for x in ids)).intersection(dev['episode_ids']), 'Development/heldout episode overlap'
        if ref_ids is None:
            ref_ids = ids
        else:
            assert ids == ref_ids
        vectors[method] = np.asarray(success, dtype=float)
        rows.append(dict(case=case, label=LABELS[case], hardware='RTX A5000' if site == 'a5000' else 'TITAN RTX', method=method, n=500, successes=sum(success), sr=100 * sum(success) / 500, sr_ci95=wilson(sum(success), 500), candidates_per_episode=count / 500, planning_seconds_per_episode=seconds / 500, iterations_mean=float(np.mean(depths)), iterations_p10=float(np.quantile(depths, 0.1)), iterations_p90=float(np.quantile(depths, 0.9)), psbc_budget=c['budget'], adaptive_threshold=None if method in ['full', 'psbc'] else frozen['choices'][method.split('_')[1]]['threshold'], groups=groups))
    for group in range(5):
        assert len({row['groups'][group]['gpu'] for row in rows}) == 1, 'Within-group GPU mismatch'
    rng = np.random.default_rng(20261119)
    ix = rng.integers(0, 500, size=(10000, 500))
    for row in rows:
        for reference in ['psbc', 'full']:
            diff = vectors[row['method']] - vectors[reference]
            row['delta_sr_vs_' + reference + '_pp'] = 100 * float(diff.mean())
            row['paired_ci95_vs_' + reference + '_pp'] = (100 * np.quantile(diff[ix].mean(1), [0.025, 0.975])).tolist()
    return (rows, sources)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--roots', type=Path, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    all_rows = []
    sources = []
    protocols = []
    for root in a.roots:
        protocol = json.loads((root / 'protocol.json').read_text())
        protocols.append(protocol)
        for (case, c) in protocol['cases'].items():
            (rows, src) = audit_case(root, case, c, protocol['site'])
            all_rows.extend(rows)
            sources.extend(src)
    a.output.mkdir(parents=True, exist_ok=True)
    data = dict(rows=all_rows, sources=sources, protocols=protocols, audit='passed')
    (a.output / 'table_results.json').write_text(json.dumps(data, indent=2))
    columns = ['label', 'hardware', 'method', 'n', 'successes', 'sr', 'sr_ci95', 'candidates_per_episode', 'planning_seconds_per_episode', 'iterations_mean', 'iterations_p10', 'iterations_p90', 'psbc_budget', 'adaptive_threshold']
    with (a.output / 'table_results.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        w.writeheader()
        w.writerows(all_rows)
    print(json.dumps(dict(rows=all_rows, audit='passed')))
if __name__ == '__main__':
    main()
