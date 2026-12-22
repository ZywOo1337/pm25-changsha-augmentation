"""Independent no-fit addendum for the post-hoc January 10/11 decomposition."""
from pathlib import Path
from itertools import combinations_with_replacement
import hashlib
import json
import run_experiment  # sklearn/OpenMP initialization before estimator reload.
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
import audit_quantile_tail_optimization as independent

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'outputs/smooth_tail_20261015'
DEST = OUT/'diagnostics'
SOURCES = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path = Path(path)
    SOURCES[str(path)] = sha(path)
    return path


def read_json(path):
    return json.loads(track(path).read_text(encoding='utf-8'))


def read_csv(path):
    return pd.read_csv(track(path),float_precision='round_trip')


def difference(actual,expected,tolerance=1e-9):
    actual,expected=np.asarray(actual),np.asarray(expected)
    assert actual.shape==expected.shape,(actual.shape,expected.shape)
    if actual.dtype.kind in 'OUSb' or expected.dtype.kind in 'OUSb':
        np.testing.assert_array_equal(actual,expected)
        return 0.
    maximum=float(np.max(np.abs(actual-expected))) if actual.size else 0.
    assert maximum<=tolerance,(maximum,tolerance)
    return maximum


def run():
    main_audit=read_json(OUT/'integrity_audit.json')
    assert main_audit['verified'] and main_audit['no_audit_preprocessing_or_model_fit_calls']
    track(ROOT/'audit_smooth_tail_20261015.py')
    diagnostic=read_json(DEST/'peak_timing_diagnostic_audit.json')
    assert diagnostic['new_fits']==0 and diagnostic['case_dates_selected_after_observation']
    for key in ['diagnostic_only','not_used_for_training_or_selection','not_a_causal_attribution','all_sources_unchanged']:
        assert diagnostic[key]
    for path,digest in diagnostic['source_sha256'].items():
        assert sha(track(path))==digest
    assert diagnostic['basis_rows']==1131 and diagnostic['composite_rows']==3
    track(ROOT/'diagnose_smooth_peak_timing_20261015.py')
    track(independent.SOURCE)
    # Independent prefix reader explicitly avoids parsing old test target rows.
    data=independent.load_data('2023-08-31')
    dates=['2023-01-10','2023-01-11']
    frame=data.loc[data.date.isin(pd.to_datetime(dates))].copy()
    assert frame.date.dt.strftime('%Y-%m-%d').tolist()==dates
    names=independent.NAMES
    x=frame[names].to_numpy(float)
    trace=read_csv(DEST/'peak_two_day_actual_input_trace.csv')
    assert trace.columns.tolist()==['date','PM25']+names
    difference(trace.date.to_numpy(),np.asarray(dates),0.)
    input_trace_max=difference(trace[['PM25']+names],frame[['PM25']+names],0.)
    table=read_csv(DEST/'peak_two_day_basis_decomposition_all_terms.csv')
    means=read_csv(DEST/'peak_two_day_basis_decomposition_mean_ranked.csv')
    composite=read_csv(DEST/'peak_two_day_composite_decomposition.csv')
    assert len(table)==1131 and len(means)==377 and len(composite)==3
    assert not table.duplicated(['seed','basis']).any() and not means.basis.duplicated().any()
    assert set(table.seed)==set(composite.seed)=={42,2026,3407}
    terms=[(j,) for j in range(26)]+list(combinations_with_replacement(range(26),2))
    term_names=[names[t[0]] if len(t)==1 else
        names[t[0]]+'^2' if t[0]==t[1] else names[t[0]]+' '+names[t[1]] for t in terms]
    assert len(term_names)==377 and len(set(term_names))==377
    basis_max=contribution_max=delta_max=raw_sum_max=composite_max=decomposition_max=0.
    all_contributions=[]
    decomposition_rows=[]
    for seed in [42,2026,3407]:
        path=OUT/'fold_main'/f'seed_{seed}'/'parent_epoch100/quadratic_ridge/predictor.joblib'
        model=joblib.load(track(path))['model']
        state=independent.semantic_hash(model)
        tail=model.tail
        assert tail.degree==2 and tail.n_output_features_==377
        assert model.feature_names==names and model.spec['mode']=='gate' and model.spec['power']==1
        z=(x-tail.input_scaler_.mean_)/tail.input_scaler_.scale_
        columns=[]
        for term in terms:
            column=z[:,term[0]].copy()
            for index in term[1:]:
                column*=z[:,index]
            columns.append(column)
        raw_basis=np.column_stack(columns)
        design=(raw_basis-tail.basis_scaler_.mean_)/tail.basis_scaler_.scale_
        contribution=design*tail.ridge_.coef_
        delta=contribution[1]-contribution[0]
        raw=design@tail.ridge_.coef_+tail.ridge_.intercept_
        raw_sum_max=max(raw_sum_max,difference(contribution.sum(axis=1)+tail.ridge_.intercept_,raw))
        difference(tail.predict_raw(x),raw)
        rows=table.loc[table.seed.eq(seed)]
        difference(rows.basis.to_numpy(),np.asarray(term_names),0.)
        difference(rows.coefficient,tail.ridge_.coef_,0.)
        basis_max=max(basis_max,difference(rows[['basis_A','basis_B']].to_numpy().T,design,0.))
        contribution_max=max(contribution_max,difference(rows[['contribution_A','contribution_B']].to_numpy().T,contribution,0.))
        delta_max=max(delta_max,difference(rows.delta_contribution,delta,0.))
        all_contributions.append(np.column_stack([contribution.T,delta]))
        base=model.base.predict(x)
        gate=model.gate.predict_proba(x)[:,1]
        high=np.maximum(0.,raw)
        prediction=base+gate*(high-base)
        returned=model.predict_components(x)
        for actual,expected in zip(returned,[prediction,base,high,gate,gate]):
            composite_max=max(composite_max,difference(actual,expected))
        expected=dict(observed_A=frame.PM25.iloc[0],observed_B=frame.PM25.iloc[1],
            prediction_A=prediction[0],prediction_B=prediction[1],raw_tail_A=raw[0],raw_tail_B=raw[1],
            prediction_B_minus_A=prediction[1]-prediction[0],
            exact_decomposition_base_change=(1-gate[1])*(base[1]-base[0]),
            exact_decomposition_tail_change=gate[1]*(high[1]-high[0]),
            exact_decomposition_gate_change=(gate[1]-gate[0])*(high[0]-base[0]))
        row=composite.loc[composite.seed.eq(seed)]
        assert len(row)==1
        row=row.iloc[0]
        assert row.date_A==dates[0] and row.date_B==dates[1] and bool(row.decomposition_is_representation_dependent_not_causal)
        for key,value in expected.items():
            composite_max=max(composite_max,difference(row[key],value))
        decomposed=sum(expected[key] for key in ['exact_decomposition_base_change','exact_decomposition_tail_change','exact_decomposition_gate_change'])
        decomposition_max=max(decomposition_max,difference(decomposed,expected['prediction_B_minus_A']))
        # Saved whole-window rows agree with this independently reconstructed case.
        saved=read_csv(path.parent/'predictions.csv')
        case=saved.loc[saved.date.isin(dates)]
        difference(case.date,np.asarray(dates),0.)
        difference(case.observed_pm25,frame.PM25.to_numpy(),0.)
        difference(case.predicted_pm25,prediction)
        difference(case.raw_tail_prediction,raw)
        difference(case.tail_prediction,high)
        difference(case.gate_probability,gate,0.)
        assert independent.semantic_hash(model)==state
        decomposition_rows.append(dict(seed=seed,gate_A=float(gate[0]),gate_B=float(gate[1]),
            base_A=float(base[0]),base_B=float(base[1]),tail_A=float(high[0]),tail_B=float(high[1]),
            **{key:float(value) for key,value in expected.items()}))
    expected_mean=np.mean(np.asarray(all_contributions),axis=0)
    indexed=means.set_index('basis').loc[term_names]
    mean_max=difference(indexed[['contribution_A','contribution_B','delta_contribution']],expected_mean)
    absolute_mean_max=difference(indexed.absolute_mean_delta,np.abs(expected_mean[:,2]))
    assert means.absolute_mean_delta.is_monotonic_decreasing
    for path,digest in SOURCES.items():
        assert sha(path)==digest,path
    result=dict(verified=True,status='passed',audit_addendum_only=True,new_model_fits=0,
        new_preprocessing_fits=0,main_audit_and_models_unchanged=True,dates=dates,
        all_basis_rows_verified=1131,all_mean_basis_rows_verified=377,composite_rows_verified=3,
        exact_real_source_input_trace_max_abs_difference=input_trace_max,
        standardized_basis_max_abs_difference=basis_max,contribution_max_abs_difference=contribution_max,
        delta_contribution_max_abs_difference=delta_max,raw_tail_basis_sum_max_abs_difference=raw_sum_max,
        mean_and_ranked_contribution_max_abs_difference=mean_max,absolute_mean_delta_max_abs_difference=absolute_mean_max,
        composite_fields_max_abs_difference=composite_max,exact_composite_delta_max_abs_difference=decomposition_max,
        decomposition_formula='delta_p=(1-g_B)*delta_base+g_B*delta_tail+delta_g*(tail_A-base_A)',
        representation_dependent_algebraic_decomposition=True,not_causal_attribution=True,
        post_hoc_case_selection=True,not_used_for_training_or_model_selection=True,
        no_old_test_targets_after_20230831_parsed=True,independent_decompositions=decomposition_rows,
        source_sha256=SOURCES,auditor_script_sha256=sha(__file__))
    target=DEST/'peak_timing_independent_audit_addendum.json'
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({key:value for key,value in result.items() if key not in ['source_sha256','independent_decompositions']},ensure_ascii=False,indent=2))


if __name__=='__main__':
    with threadpool_limits(4):
        run()
