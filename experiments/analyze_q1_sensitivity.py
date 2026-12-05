import json
from collections import Counter
from pathlib import Path
import numpy as np
from analyze_rollouts import load_batch
from core import q_for, select, validation_statistics
LOOKS = (10, 20, 40, 60, 80, 100)
METHODS = ('original', 'min40', 'confirm20')

def search(vectors, min_n=10, cap=600):
    ref = np.asarray(vectors[9000], bool)
    consumed = reference_n = 0
    trace = []

    def result(b, reason, n=0, q=None):
        return dict(budget=b, reason=reason, certified=reason == 'certified', stop_n=n, q_stop=q, candidate_evaluations=consumed, reference_evaluations=reference_n, total_evaluations=consumed + reference_n, trace=trace)
    for b in sorted((k for k in vectors if k != 9000)):
        prev = 0
        for n in LOOKS:
            if consumed + n - prev + max(reference_n, n) > cap:
                return result(9000, 'cap_exhausted')
            consumed += n - prev
            reference_n = max(reference_n, n)
            prev = n
            q = q_for(np.asarray(vectors[b])[:n], ref[:n])
            decision = 'certified' if q >= 0.95 and n >= min_n else 'rejected' if q <= 0.05 else 'uncertain'
            trace.append(dict(budget=b, n=n, q=q, decision=decision))
            if decision == 'certified':
                return result(b, decision, n, q)
            if decision == 'rejected':
                break
    return result(9000, 'no_certificate')

def apply_policy(vectors, method, confirmation=None):
    out = search(vectors, min_n=40 if method == 'min40' else 10)
    out['proposal_budget'] = out['budget']
    out['proposal_certified'] = out['certified']
    out['proposal_q100'] = q_for(vectors[out['budget']], vectors[9000]) if out['certified'] else None
    out['confirmation_evaluations'] = 0
    out['confirmation_q'] = None
    out['confirmation_kept'] = None
    out['q_complete'] = out['proposal_q100']
    if method == 'confirm20' and out['certified']:
        assert confirmation is not None
        (b, n) = (out['budget'], out['stop_n'])
        c = np.concatenate((vectors[b][:n], confirmation[b][:20]))
        f = np.concatenate((vectors[9000][:n], confirmation[9000][:20]))
        q = q_for(c, f)
        out['confirmation_q'] = q
        out['confirmation_evaluations'] = 40
        out['total_evaluations'] += 40
        out['confirmation_kept'] = q >= 0.95
        out['q_complete'] = q_for(np.concatenate((vectors[b], confirmation[b][:20])), np.concatenate((vectors[9000], confirmation[9000][:20])))
        if q < 0.95:
            out.update(budget=9000, certified=False, reason='confirmation_failed')
    out['early_certificate'] = bool(out['certified'] and out['stop_n'] < 100)
    out['retained_early'] = bool(out['early_certificate'] and out['q_complete'] >= 0.95)
    return out

def aggregate(rows):
    cert = [r for r in rows if r['certified']]
    early = [r for r in rows if r['early_certificate']]
    vals = [r['validation']['degradation'] * 100 for r in rows]
    return dict(runs=len(rows), selected_budget_counts=dict(sorted(Counter((str(r['budget']) for r in rows)).items(), key=lambda t: int(t[0]))), full_fallback=sum((r['budget'] == 9000 for r in rows)), certificates=len(cert), early_certificates=len(early), retained_early=sum((r['retained_early'] for r in early)), mean_budget=float(np.mean([r['budget'] for r in rows])), mean_evaluations=float(np.mean([r['total_evaluations'] for r in rows])), mean_confirmation_evaluations=float(np.mean([r['confirmation_evaluations'] for r in rows])), confirmation_kept=sum((r['confirmation_kept'] is True for r in rows)), confirmation_attempted=sum((r['confirmation_kept'] is not None for r in rows)), mean_sr_pct=float(np.mean([r['validation']['selected_sr'] * 100 for r in rows])), mean_degradation_pp=float(np.mean(vals)), degradation_min_pp=float(min(vals)), degradation_max_pp=float(max(vals)), degradation_median_pp=float(np.median(vals)), observed_exceedances_among_certificates=sum((r['validation']['observed_exceeds_tolerance'] for r in cert)), supported_noninferior=sum((r['validation']['validation_conclusion'] == 'noninferiority_supported' for r in cert)), supported_violation=sum((r['validation']['validation_conclusion'] == 'violation_supported' for r in cert)), inconclusive=sum((r['validation']['validation_conclusion'] == 'inconclusive' for r in cert)))

def prism_analysis(repo, permutations, seed):
    raw = repo / 'evaluation/paper-analysis/prism-crosspair-raw/pusht'
    result = []
    for (s, target) in ((0, 3300), (1, 1800)):
        folder = raw / f'seed{s}'
        full = json.loads((folder / 'b9000/result.json').read_text())
        identity = list(zip(full['eval_episodes'], full['eval_start_steps']))
        vectors = {9000: np.asarray(full['metrics']['episode_successes'], bool)}
        missing = None
        for b in range(300, 9000, 300):
            p = folder / f'b{b}/result.json'
            if not p.exists():
                missing = b
                break
            a = json.loads(p.read_text())
            assert list(zip(a['eval_episodes'], a['eval_start_steps'])) == identity
            vectors[b] = np.asarray(a['metrics']['episode_successes'], bool)
        assert target in vectors
        records = []
        rng = np.random.default_rng(seed + 900000 + s)
        orders = [np.arange(100)] + [rng.permutation(100) for _ in range(permutations)]
        for (oi, order) in enumerate(orders):
            vv = {b: v[order] for (b, v) in vectors.items()}
            for minimum in (10, 40):
                d = search(vv, min_n=minimum, cap=len(vectors) * 100)
                if not d['certified'] and missing is not None:
                    d.update(budget=None, reason='unobserved_native_proposals')
                fixed = search({target: vv[target], 9000: vv[9000]}, min_n=minimum, cap=200)
                records.append(dict(order=oi, minimum=minimum, budget=d['budget'], reason=d['reason'], stop_n=d['stop_n'], q_stop=d['q_stop'], q100=q_for(vectors[d['budget']], vectors[9000]) if d['certified'] else None, fixed_proposal=target, fixed_proposal_certified=fixed['certified'], fixed_proposal_stop=fixed['stop_n'], fixed_proposal_q100=q_for(vectors[target], vectors[9000])))
        original = [r for r in records if r['order'] == 0]
        assert original[0]['budget'] == target and original[0]['stop_n'] == 20
        summaries = []
        for minimum in (10, 40):
            rr = [r for r in records if r['order'] > 0 and r['minimum'] == minimum]
            cc = [r for r in rr if r['reason'] == 'certified']
            ee = [r for r in cc if r['stop_n'] < 100]
            summaries.append(dict(minimum=minimum, orders=len(rr), certificates=len(cc), early=len(ee), retained=sum((r['q100'] >= 0.95 for r in ee)), selections=dict(Counter((str(r['budget']) for r in rr))), incomplete_grid=sum((r['reason'] == 'unobserved_native_proposals' for r in rr)), fixed_proposal_certificates=sum((r['fixed_proposal_certified'] for r in rr))))
        result.append(dict(case='PRISM/Push-T', seed=s, available_native_prefix=sorted((k for k in vectors if k != 9000)), first_missing_budget=missing, original_order=original, permutation_summary=summaries, per_order=records))
    return result

def main():
    repo = Path(__file__).resolve().parents[2]
    parent = repo / 'evaluation/paper-analysis/rebuttal-psbc'
    output = parent / 'q1-sensitivity-20261109'
    plan = json.loads((output / 'analysis_plan.json').read_text())
    assert not (output / 'results.json').exists(), 'Refuse overwriting completed analysis'
    all_runs = []
    group_summaries = []
    order_summaries = []
    integrity = []
    case_index = 0
    for source in plan['datasets']:
        view = parent / source['archive']
        pp = json.loads((view / 'protocol.json').read_text())
        budgets = pp['candidate_budgets'] + [9000]
        for case in source['cases']:
            print('Analyzing', case, flush=True)
            used = set()
            cal = []
            validation = {b: [] for b in budgets}
            for i in range(source['repetitions']):
                (v, ids) = load_batch(view, case, 'calibration', i, budgets)
                assert not used & ids
                used |= ids
                cal.append(v)
            for i in range(source['heldout'] // 100):
                (v, ids) = load_batch(view, case, 'validation', i, budgets)
                assert not used & ids
                used |= ids
                for b in budgets:
                    validation[b].extend(v[b])
            stats = {b: validation_statistics(validation[b], validation[9000], simultaneous=len(budgets) - 1) for b in budgets}
            stats[9000].update(degradation_lower=0.0, degradation_upper=0.0, validation_conclusion='noninferiority_supported')
            integrity.append(dict(case=case, selection_groups=len(cal), heldout_n=source['heldout'], all_source_episodes_disjoint=True, calibration_and_reference_ids_matched=True))
            case_rows = []
            for (rep, values) in enumerate(cal):
                confirm = cal[(rep + 1) % len(cal)]
                rng = np.random.default_rng(plan['permutation_seed'] + case_index * 100000 + rep * 1000)
                orders = [np.arange(100)] + [rng.permutation(100) for _ in range(plan['order_permutations_per_split'])]
                for (oi, order) in enumerate(orders):
                    vv = {b: np.asarray(v)[order] for (b, v) in values.items()}
                    for method in METHODS:
                        d = apply_policy(vv, method, confirm)
                        if method == 'original' and oi == 0:
                            original = select(vv, 'psbc', 600)
                            for k in ('budget', 'stop_n', 'certified', 'total_evaluations'):
                                assert d[k] == original[k], (case, rep, k)
                        d.pop('trace')
                        row = dict(case=case, split=rep, order=oi, method=method, **d, validation=stats[d['budget']])
                        case_rows.append(row)
            for method in METHODS:
                rr = [r for r in case_rows if r['order'] == 0 and r['method'] == method]
                group_summaries.append(dict(case=case, method=method, **aggregate(rr)))
                shuffled = [r for r in case_rows if r['order'] > 0 and r['method'] == method]
                by_split = []
                for rep in range(len(cal)):
                    original = next((r for r in rr if r['split'] == rep))
                    ss = [r for r in shuffled if r['split'] == rep]
                    by_split.append(dict(split=rep, original_budget=original['budget'], changed=sum((r['budget'] != original['budget'] for r in ss)), **aggregate(ss)))
                order_summaries.append(dict(case=case, method=method, **aggregate(shuffled), changed_from_own_original_order=sum((s['changed'] for s in by_split)), change_fraction_min=min((s['changed'] / s['runs'] for s in by_split)), change_fraction_max=max((s['changed'] / s['runs'] for s in by_split)), by_split=by_split))
            all_runs.extend(case_rows)
            case_index += 1
    print('Analyzing original PRISM/Push-T Table B traces', flush=True)
    prism = prism_analysis(repo, plan['order_permutations_per_split'], plan['permutation_seed'])
    result = dict(protocol=plan, integrity=integrity, split_summary=group_summaries, order_summary=order_summaries, prism_diagnostic=prism, per_run=all_runs)
    (output / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    lines = ['\\begin{tabular}{llrrrrr}', '\\toprule', 'Task & Policy & Cert./runs & Early retained & Degradation range (pp) & Mean evals & Mean budget \\\\', '\\midrule']
    for r in group_summaries:
        lines.append(f"{r['case'].replace('_', ' ')} & {r['method']} & {r['certificates']}/{r['runs']} & {r['retained_early']}/{r['early_certificates']} & [{r['degradation_min_pp']:.2f}, {r['degradation_max_pp']:.2f}] & {r['mean_evaluations']:.1f} & {r['mean_budget']:.0f}" + ' \\\\')
    lines.extend(['\\bottomrule', '\\end{tabular}'])
    (output / 'sensitivity_table.tex').write_text('\n'.join(lines) + '\n')
    print('Saved', output, flush=True)
    for r in group_summaries:
        print(r['case'], r['method'], r['selected_budget_counts'], f"ret={r['retained_early']}/{r['early_certificates']}", 'evals', r['mean_evaluations'], 'delta', r['degradation_min_pp'], r['degradation_max_pp'], flush=True)
if __name__ == '__main__':
    main()
