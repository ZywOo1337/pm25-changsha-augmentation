"""Independent zero-fit, single-predictor audit of the posthoc regional mean."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import audit_local_residual_factorial_20261019 as oracle

ROOT=Path(__file__).resolve().parent
DEST=ROOT/'diagnostics/local_residual_factorial_review_20261019'
INTERPRET=ROOT/'diagnostics/local_residual_factorial_interpretation_20261019'
SOURCES={}


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def track(p):
    p=Path(p).resolve();h=sha(p);assert str(p) not in SOURCES or SOURCES[str(p)]==h
    SOURCES[str(p)]=h;return p
def js(p):return json.loads(track(p).read_text(encoding='utf-8-sig'))
def csv(p):return pd.read_csv(track(p),float_precision='round_trip')
def write(p,x):
    assert not p.exists(),p
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def main():
    assert not (DEST/'deterministic_base_audit_receipt.json').exists()
    assert js(DEST/'audit_receipt.json')['verified']
    protocol=js(INTERPRET/'deterministic_base_protocol_before_diagnostic.json')
    assert protocol['new_fits']==0 and protocol['not_an_adoption_gate'] and protocol['not_a_three_seed_fit']
    assert protocol['computed_predictors']==1 and protocol['numeric_cap']=='2021-02-21'
    done=js(INTERPRET/'completion_receipt.json')
    assert done['completed'] and done['passed'] and done['new_fits']==0 and done['gate_unchanged']
    assert done['deterministic_baselines_computed']==1 and done['deterministic_baseline_events']==54
    for p,h in done['products'].items():assert sha(track(p))==h,p
    manifest=js(oracle.PREFIX/'source_manifest.json');frames={};entries={r['city']:r for r in manifest['workbooks']}
    for city in oracle.shared.CITIES:
        p=oracle.PREFIX/f'{city}.csv';assert sha(track(p))==entries[city]['prefix_sha256'];frames[city]=csv(p)
    dates=frames['长沙'].Date.to_numpy(str)
    np.testing.assert_array_equal(dates,pd.date_range('2015-03-01','2021-02-21').strftime('%Y-%m-%d').to_numpy(str))
    for frame in frames.values():np.testing.assert_array_equal(frame.Date.to_numpy(str),dates)
    y=frames['长沙'].PM25.to_numpy(float)
    base=(frames['湘潭'].PM25.to_numpy(float)+frames['株洲'].PM25.to_numpy(float))/2
    actual_days=oracle.normfold(csv(INTERPRET/'deterministic_spatial_base_all1089days.csv'))
    actual_folds=oracle.normfold(csv(INTERPRET/'deterministic_spatial_base_fold_metrics.csv'))
    actual_events=oracle.normfold(csv(INTERPRET/'deterministic_spatial_base_all54events.csv'))
    assert not any('seed' in frame.columns for frame in [actual_days,actual_folds,actual_events])
    rows=[];metrics=[];events=[]
    for fold,start,end in oracle.FOLDS:
        ids=np.flatnonzero((dates>=start)&(dates<=end));pred=np.maximum(base[ids],0)
        error=pred-y[ids]
        expected=pd.DataFrame(dict(fold=fold,date=dates[ids],observed_pm25=y[ids],observed_lag1=y[ids-1],spatial_base=base[ids],
            predicted_pm25=pred,error=error,squared_error=error**2))
        part=actual_days[actual_days.fold.eq(fold)];oracle.equalframes(part,expected);rows.append(expected)
        m,ee=oracle.shared.metric_oracle.scores(dates[ids],y[ids],y[ids-1],pred)
        record=actual_folds[actual_folds.fold.eq(fold)];assert len(record)==1
        assert set(m)-set(record.columns)=={'n_all','mae_all','bias_all'}
        assert set(record.columns)-set(m)=={'fold','baseline','deterministic','new_fits'}
        assert record.iloc[0].baseline=='B0_spatial_mean' and record.iloc[0].deterministic and record.iloc[0].new_fits==0
        for key,value in m.items():
            if key in record.columns:oracle.field_error(record.iloc[0][key],value)
        metrics.append(dict(fold=fold,**m))
        selected_events=actual_events[actual_events.fold.eq(fold)].sort_values('event_id');assert len(selected_events)==len(ee)
        for (_,actual),expected_event in zip(selected_events.iterrows(),ee):
            for key,value in expected_event.items():oracle.field_error(actual[key],value)
            assert actual.arm=='B0_spatial_mean' and actual.policy=='deterministic_no_fit' and actual.deterministic and actual.new_fits==0
            events.append(dict(fold=fold,**expected_event))
    daily=pd.concat(rows,ignore_index=True)
    assert len(daily)==1089 and daily.date.is_unique and daily.date.max()=='2021-02-21'
    assert len(events)==54 and len(actual_days)==1089 and len(actual_folds)==3 and len(actual_events)==54
    summary=oracle.pool(daily,events,metrics);summary.pop('matched_peak_time_mae');summary['n_all']=len(daily)
    pool=csv(INTERPRET/'deterministic_spatial_base_pooled_one_predictor.csv')
    assert len(pool)==1 and set(pool)==set(summary)|{'baseline','deterministic','new_fits'}
    assert pool.iloc[0].baseline=='B0_spatial_mean' and pool.iloc[0].deterministic and pool.iloc[0].new_fits==0
    for key,value in summary.items():oracle.field_error(pool.iloc[0][key],value)
    # This extra diagnostic never rewrites the frozen adoption gate or study.
    for manifest_path in [oracle.OUT/'source_hashes.json',oracle.OUT/'legacy_protection_hashes.json']:
        for p,h in js(manifest_path).items():assert sha(track(p))==h,p
    track(ROOT/'audit_local_residual_factorial_20261019.py');track(ROOT/'audit_peak_window_timing_20261018.py')
    receipt=dict(verified=True,audit_fits=0,computed_predictors=1,seed_replications=0,numeric_cap='2021-02-21',
        raw_capped_city_CSVs_independently_rebuilt=True,target_current_PM_not_used=True,final_floor_zero_only=True,
        unique_dates=1089,folds=3,events=54,all_daily_values_errors_squared_errors_and_original_event_matches_verified=True,
        all_fold_and_pooled_group_errors_and_dates_recomputed=True,summary=summary,
        posthoc_exploratory_diagnostic_not_new_adoption_gate=True,frozen_study_and_historical_sources_unchanged=True,
        old_internal_validation_read=False,outer_evaluation=False,original_workbooks_opened=0,
        sources_verified=len(SOURCES),auditor_sha256=sha(__file__))
    write(DEST/'deterministic_base_source_hashes.json',SOURCES)
    write(DEST/'deterministic_base_audit_receipt.json',receipt)
    print(json.dumps(receipt,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
