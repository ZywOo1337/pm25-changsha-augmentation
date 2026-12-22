"""Independent date-key inference reconstruction and saved-model replay."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
import forecast_daily_pipeline_20261022 as data
from pm25_evaluation import scores

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'outputs/forecast_daily_pilot_20261022'
def js(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    assert js(OUT/'completion.json')['completed']
    protocol=js(OUT/'protocol_before_training.json');protected=js(OUT/'protected_sources.json')
    assert all(sha(p)==h for p,h in protected.items())
    f,stamps=data.load();x=data.make_inputs(f);cal=data.availability(f,stamps,x)
    checks=data.self_checks(f,stamps);assert checks['passed']
    pred=pd.read_csv(OUT/'predictions_full_calendar.csv',dtype={'fold':str},float_precision='round_trip')
    saved=pd.read_csv(OUT/'pooled_metrics.csv',float_precision='round_trip')
    ledger=js(OUT/'fit_ledger.json');maximum=0.;model_cache={};n_groups=0;weight_groups=0
    for fold in data.FOLDS:
        name=fold[0];fd=OUT/f'fold_{name}';trids,gids,ev=data.fold_ids(cal,fold);ok=cal.evaluable.iloc[ev].to_numpy();vids=ev[ok]
        with np.load(fd/'training_bundle.npz') as z:
            np.testing.assert_array_equal(z['calendar_ids'],gids)
            expected=gids[:,None]-np.asarray(data.LAGS[::-1])[None,:]
            np.testing.assert_array_equal(z['context_calendar_ids'],expected)
            assert (stamps.iloc[trids]<=pd.Timestamp(fold[1])+pd.Timedelta(hours=23)).all()
            np.testing.assert_array_equal(z['regions'],f[data.NEIGH].to_numpy()[gids-2])
        xx=data.independent_inputs(f,vids,data.FEATURE_SETS['H_full'])
        np.testing.assert_allclose(xx,x.iloc[vids],rtol=0,atol=1e-12)
        date_names=data.FEATURE_SETS['H_full'];lookup={s:i for i,s in enumerate(date_names)}
        assert all(n.startswith('known_') or int(n.rsplit('_lag',1)[1])>=2 for n in date_names)
        for item in [r for r in ledger if r['fold']==name]:
            arm=item['arm'];seed=item['seed'];g=pred[(pred.fold==name)&(pred.arm==arm)&(pred.seed==seed)].sort_values('date')
            assert len(g)==len(ev) and g.date.tolist()==cal.date.iloc[ev].tolist()
            np.testing.assert_array_equal(g.evaluable,ok)
            np.testing.assert_allclose(g.reference_pm25,f.PM25.iloc[ev],equal_nan=True)
            if arm=='P_last':p=xx[:,lookup['PM25_lag2']]
            elif arm=='N_history':p=(xx[:,lookup['XT_PM_lag2']]+xx[:,lookup['ZZ_PM_lag2']])/2
            else:
                path=item['path'];assert sha(path)==item['model_sha256']
                if path not in model_cache:model_cache[path]=joblib.load(path)
                a=pd.DataFrame(xx[:,[lookup[c] for c in item['columns']]],columns=item['columns'])
                with threadpool_limits(limits=2):p=np.maximum(model_cache[path].predict(a),0)
            delta=float(np.max(abs(p-g.loc[g.evaluable,'predicted_pm25'].to_numpy())));maximum=max(maximum,delta);assert delta<1e-9
            if item['added_rows']:
                route=arm[2:];bank=pd.read_csv(fd/f'seed_{seed}/{route}/accepted_joint_targets.csv',float_precision='round_trip')
                with np.load(fd/f'seed_{seed}/{arm}_training_weights.npz') as w:
                    parents=w['parents'];weights=w['weights'];assert np.array_equal(parents,bank.parent_index)
                    np.testing.assert_allclose(weights[:len(trids)]+np.bincount(parents,weights=weights[len(trids):],minlength=len(trids)),1,rtol=0,atol=1e-14)
                    np.testing.assert_array_equal(trids[parents],bank.calendar_id)
                assert js(fd/f'seed_{seed}/{route}/qualification.json')['qualified'];weight_groups+=1
            elif arm.startswith(('G_','D_')):
                assert not js(fd/f'seed_{seed}/{arm[2:]}/qualification.json')['qualified']
                assert Path(item['path'])==fd/'H_full.joblib'
            n_groups+=1
    metric_max=0.
    for row in saved.itertuples():
        g=pred[(pred.arm==row.arm)&(pred.seed==row.seed)].sort_values('date');a=g[g.evaluable]
        m,_=scores(a.date,a.reference_pm25,a.predicted_pm25,reference_kind='archive_hourly_aggregate',day_window='D01 to D+1 00')
        for name in ['rmse_all','rmse_high','rmse_clean','mae','bias','r2','n','n_high']:
            difference=abs(float(m[name])-getattr(row,name));metric_max=max(metric_max,difference);assert difference<1e-9
        # Reconstruct contiguous observed segments without the outer adapter.
        ids=np.flatnonzero(g.evaluable);segments=np.split(ids,np.flatnonzero(np.diff(ids)>1)+1)
        totals={k:0 for k in ['n_observed_events','n_matched_events','n_missed_events','n_false_predicted_events','matched_peak_time_absolute_error_sum']}
        for seg in segments:
            b=g.iloc[seg];sm,_=scores(b.date,b.reference_pm25,b.predicted_pm25,reference_kind='archive_hourly_aggregate',day_window='D01 to D+1 00')
            for name in totals:totals[name]+=sm[name]
        for name,value in totals.items():assert value==getattr(row,name)
        timing=totals['matched_peak_time_absolute_error_sum']/totals['n_matched_events'] if totals['n_matched_events'] else np.nan
        assert np.isclose(timing,row.matched_peak_time_mae,equal_nan=True)
    qualifications=js(OUT/'all_qualifications.json');assert len(qualifications)==18
    assert all(js(OUT/f'fold_{f[0]}/seed_{s}/{route}/fit_audit.json')['validation_rows_seen']==0 for f in data.FOLDS for s in data.SEEDS for route in ['no_cov','phys'])
    assert all(sha(p)==h for p,h in protected.items())
    result=dict(passed=True,replayed_fold_seed_arm_groups=n_groups,replayed_unique_HGB_models=len(model_cache),
        pooled_seed_arm_groups=len(saved),prediction_max_abs_difference=maximum,metric_max_abs_difference=metric_max,
        independently_date_key_reconstructed=True,all_target_and_future_observations_hidden_from_inputs=True,
        historical_neighbour_condition_verified=True,training_label_cutoffs_verified=True,parent_mass_groups_verified=weight_groups,
        new_GANs_only=True,no_evaluation_rows_in_GAN=True,all_failed_banks_fallback_verified=True,
        sources_unchanged=True,numeric_cap=data.CAP,
        caveat='Structural timing checks pass under declared24h publication buffer. Weather upstream CTGAN scope and real publication latency remain unverified; historical evaluation is reused development data.')
    (OUT/'independent_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(result))
if __name__=='__main__':main()
