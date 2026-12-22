"""Post-hoc two-day basis decomposition, not causal attribution or selection."""
from pathlib import Path
import hashlib
import json
import run_high_concentration_optimization as prev
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/smooth_tail_20261015'
DEST = OUT / 'diagnostics'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    assert json.loads((OUT / 'experiment_complete.json').read_text(encoding='utf-8'))['completed']
    DEST.mkdir(exist_ok=True)
    data = prev.load_data()
    frame = data[data.date.isin(pd.to_datetime(['2023-01-10', '2023-01-11']))]
    assert len(frame) == 2 and frame.date.is_monotonic_increasing
    names = list(prev.FEATURES['environment_history_26'])
    x = frame[names].to_numpy(float)
    source_hashes = {str(prev.SOURCE): sha(prev.SOURCE)}
    rows, components = [], []
    for seed in (42, 2026, 3407):
        path = OUT / 'fold_main' / f'seed_{seed}' / 'parent_epoch100/quadratic_ridge/predictor.joblib'
        source_hashes[str(path)] = sha(path)
        model = joblib.load(path)['model']
        tail = model.tail
        design = tail.transform(x)
        term_names = tail.polynomial_.get_feature_names_out(names)
        terms = design * tail.ridge_.coef_
        raw = tail.predict_raw(x)
        np.testing.assert_allclose(terms.sum(axis=1)+tail.ridge_.intercept_, raw, rtol=0, atol=1e-9)
        p, base, high, risk, fraction = model.predict_components(x)
        assert model.spec['mode'] == 'gate' and model.spec['power'] == 1
        delta_base = (1-fraction[1])*(base[1]-base[0])
        delta_tail = fraction[1]*(high[1]-high[0])
        delta_gate = (fraction[1]-fraction[0])*(high[0]-base[0])
        np.testing.assert_allclose(delta_base+delta_tail+delta_gate, p[1]-p[0], atol=1e-9, rtol=0)
        components.append(dict(seed=seed, date_A='2023-01-10', date_B='2023-01-11',
            observed_A=float(frame.PM25.iloc[0]), observed_B=float(frame.PM25.iloc[1]),
            prediction_A=float(p[0]), prediction_B=float(p[1]),
            raw_tail_A=float(raw[0]), raw_tail_B=float(raw[1]),
            prediction_B_minus_A=float(p[1]-p[0]),
            exact_decomposition_base_change=float(delta_base),
            exact_decomposition_tail_change=float(delta_tail),
            exact_decomposition_gate_change=float(delta_gate),
            decomposition_is_representation_dependent_not_causal=True))
        for index, name in enumerate(term_names):
            rows.append(dict(seed=seed, basis=name, coefficient=float(tail.ridge_.coef_[index]),
                basis_A=float(design[0,index]), basis_B=float(design[1,index]),
                contribution_A=float(terms[0,index]), contribution_B=float(terms[1,index]),
                delta_contribution=float(terms[1,index]-terms[0,index])))
    table = pd.DataFrame(rows)
    table.to_csv(DEST / 'peak_two_day_basis_decomposition_all_terms.csv', index=False, encoding='utf-8-sig')
    means = table.groupby('basis', sort=False)[['contribution_A','contribution_B','delta_contribution']].mean()
    means['absolute_mean_delta'] = means.delta_contribution.abs()
    means.sort_values('absolute_mean_delta', ascending=False).to_csv(
        DEST / 'peak_two_day_basis_decomposition_mean_ranked.csv', encoding='utf-8-sig')
    pd.DataFrame(components).to_csv(DEST / 'peak_two_day_composite_decomposition.csv', index=False, encoding='utf-8-sig')
    frame[['date','PM25']+names].to_csv(DEST / 'peak_two_day_actual_input_trace.csv', index=False, encoding='utf-8-sig')
    assert all(sha(path) == digest for path, digest in source_hashes.items())
    (DEST / 'peak_timing_diagnostic_audit.json').write_text(json.dumps(dict(
        new_fits=0, case_dates_selected_after_observation=True, diagnostic_only=True,
        not_used_for_training_or_selection=True, not_a_causal_attribution=True,
        basis_rows=len(rows), composite_rows=len(components), source_sha256=source_hashes,
        all_sources_unchanged=True), ensure_ascii=False, indent=2), encoding='utf-8')
    print(pd.DataFrame(components).round(3).to_string(index=False))
    print(means.sort_values('absolute_mean_delta', ascending=False).head(8).round(3).to_string())


if __name__ == '__main__':
    with threadpool_limits(4):
        main()
