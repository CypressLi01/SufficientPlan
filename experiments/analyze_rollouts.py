import argparse
import csv
import json
from pathlib import Path
import numpy as np
from core import select, q_for, validation_statistics

def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def load_batch(root, case, role, index, budgets):
    (vectors, ids) = ({}, None)
    for b in budgets:
        path = root / 'rollouts' / case / f'{role}_{index:02d}' / f'b{b}' / 'normalized.json'
        if not path.exists():
            raise FileNotFoundError(f'Incomplete archive, not treated as fallback: {path}')
        payload = json.loads(path.read_text())
        key = list(zip(payload['eval_episodes'], payload['eval_start_steps']))
        if ids is not None and ids != key:
            raise ValueError('Candidate-reference identity mismatch')
        ids = key
        if len(set((e for (e, _) in ids))) != len(ids):
            raise ValueError('Repeated source episodes in one batch')
        vectors[b] = np.asarray(payload['metrics']['episode_successes'], bool)
        if len(vectors[b]) != len(ids):
            raise ValueError('Outcome/identity length mismatch')
    return (vectors, set((e for (e, _) in ids)))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case', action='append')
    args = parser.parse_args()
    protocol = json.loads((args.run / 'protocol.json').read_text())
    budgets = protocol['candidate_budgets'] + [protocol['full_budget']]
    names = args.case or list(protocol['cases'])
    (rows, traces) = ([], [])
    for name in names:
        (validation, used) = ({b: [] for b in budgets}, set())
        for i in range(protocol['validation_episodes'] // 100):
            (data, ids) = load_batch(args.run, name, 'validation', i, budgets)
            if used & ids:
                raise ValueError('Validation episode groups overlap')
            used |= ids
            for b in budgets:
                validation[b].extend(data[b].tolist())
        for rep in range(protocol['calibration_repetitions']):
            (cal, ids) = load_batch(args.run, name, 'calibration', rep, budgets)
            if used & ids:
                raise ValueError('Calibration overlaps validation/another repetition')
            used |= ids
            for cap in protocol['common_total_evaluation_caps']:
                for method in protocol['methods']:
                    selected = select(cal, method, cap, delta=protocol['delta'], tau=protocol['tau'], looks=protocol['looks'])
                    trace = selected.pop('trace')
                    traces.append(dict(case=name, repeat=rep, method=method, cap=cap, trace=trace))
                    b = selected['budget']
                    stats = validation_statistics(validation[b], validation[9000], delta=protocol['delta'], simultaneous=len(budgets) - 1)
                    if b == 9000:
                        stats.update(degradation_lower=0.0, degradation_upper=0.0, validation_conclusion='noninferiority_supported')
                    q100 = q_for(cal[b], cal[9000], protocol['delta'])
                    rows.append(dict(case=name, repeat=rep, method=method, **selected, **stats, q_selected_at_100=q100, certificate_retained_at_100=q100 >= protocol['tau'] if selected['certified'] else 'NA'))
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / 'independent_calibration_results.csv', rows)
    (args.output / 'decision_traces.json').write_text(json.dumps(traces, indent=2))
    summary = []
    for name in names:
        for cap in protocol['common_total_evaluation_caps']:
            for method in protocol['methods']:
                values = [r for r in rows if (r['case'], r['cap'], r['method']) == (name, cap, method)]
                certificates = [r for r in values if r['certified']]
                summary.append(dict(case=name, cap=cap, method=method, repetitions=len(values), mean_budget=float(np.mean([r['budget'] for r in values])), mean_total_evaluations=float(np.mean([r['total_evaluations'] for r in values])), mean_reference_evaluations=float(np.mean([r['reference_evaluations'] for r in values])), mean_validation_sr=float(np.mean([r['selected_sr'] for r in values])), mean_validation_degradation=float(np.mean([r['degradation'] for r in values])), certificates=len(certificates), observed_exceedances_among_certificates=sum((r['observed_exceeds_tolerance'] for r in certificates)), validation_supported_violations_among_certificates=sum((r['validation_conclusion'] == 'violation_supported' for r in certificates)), validation_inconclusive_among_certificates=sum((r['validation_conclusion'] == 'inconclusive' for r in certificates)), posterior_retention_count=sum((r['certificate_retained_at_100'] for r in certificates))))
    write_csv(args.output / 'comparison_summary.csv', summary)
    (args.output / 'INTERPRETATION.txt').write_text('Independent validation uses 95% simultaneous paired degradation intervals across the reduced candidate grid.\nValidation conclusions are not labels of known population truth. Shared validation induces dependence across repetitions.\nCalibration cost is actual policy-access episode counts INCLUDING unique Full evaluations; caps are equal, consumed costs need not be.\nThese retrospective prefix-access counts are not measured online wall-clock savings.\nThis is a predeclared five-reduced-budget comparison, not exhaustive native-grid PSBC.\n')
    print('Complete:', args.output)
if __name__ == '__main__':
    main()
