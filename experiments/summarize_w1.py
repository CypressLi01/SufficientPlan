import argparse
import csv
import json
from pathlib import Path

def summarize(rows):
    output = []
    groups = sorted({(r['case'], int(r['cap']), r['method']) for r in rows})
    for (case, cap, method) in groups:
        group = [r for r in rows if (r['case'], int(r['cap']), r['method']) == (case, cap, method)]
        certified = [r for r in group if r['certified'] == 'True']
        early = [r for r in certified if int(r['stop_n']) < 100]
        reduced = [r for r in group if int(r['budget']) < 9000]
        output.append(dict(case=case, cap=cap, method=method, repetitions=len(group), reduced_selections=len(reduced), certificates=len(certified), full_fallback=len(group) - len(reduced), retained_certificates=sum((r['certificate_retained_at_100'] == 'True' for r in certified)), early_certificates=len(early), retained_early_certificates=sum((r['certificate_retained_at_100'] == 'True' for r in early)), observed_exceedances_among_certificates=sum((r['observed_exceeds_tolerance'] == 'True' for r in certified)), observed_exceedances_among_reduced_selections=sum((r['observed_exceeds_tolerance'] == 'True' for r in reduced)), validation_supported_noninferior_certificates=sum((r['validation_conclusion'] == 'noninferiority_supported' for r in certified)), validation_supported_violating_certificates=sum((r['validation_conclusion'] == 'violation_supported' for r in certified)), validation_inconclusive_certificates=sum((r['validation_conclusion'] == 'inconclusive' for r in certified))))
    return output

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--analysis', type=Path, required=True)
    args = parser.parse_args()
    with (args.analysis / 'independent_calibration_results.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    result = summarize(rows)
    with (args.analysis / 'w1_reliability_summary.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    (args.analysis / 'w1_scope.json').write_text(json.dumps(dict(primary_cap=600, caution=['Retention at n=100 is automatic for certification at n=100: inspect early_certificates separately.', 'Empirical selection has no posterior certificate; certificate metrics are not applicable when denominator is zero.', 'Validation outcomes are shared across repetitions; counts are descriptive, not independent binomial population-error trials.', 'No pooling with previous experiments or user-supplied aggregate-only results.']), indent=2))
    print('W1 summary complete', args.analysis)
if __name__ == '__main__':
    main()
