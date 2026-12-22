"""Independent date-key features, eligibility, replay, metrics and CLI provenance audit."""
from pathlib import Path
import hashlib,json,subprocess,sys
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
import forecast_repair_20261024 as d
from pm25_evaluation import scores
from predict_forecast_repair_20261024 import forecast_one,validate_request


def js(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def independent_features(frame, columns):
    """Use date lookup and scalar statistics; no pandas.shift/production feature call."""
    dates=pd.to_datetime(frame.Date)
    lookup={day:i for i,day in enumerate(dates)}
    values=frame[d.prior.FULL+d.prior.NEIGH].to_numpy(float)
    positions={name:i for i,name in enumerate(d.prior.FULL+d.prior.NEIGH)}
    if np.isinf(values).any():raise AssertionError('Infinite observations need an explicit repair')
    result=[];available=[]
    for day in dates:
        offsets=np.asarray([-lag for lag in d.prior.LAGS],float)
        hist=[]
        for lag in d.prior.LAGS:
            k=lookup.get(day-pd.Timedelta(days=lag))
            hist.append(values[k] if k is not None else np.full(values.shape[1],np.nan))
        hist=np.asarray(hist)
        row={f'{v}_lag{lag}':hist[j,i] for j,lag in enumerate(d.prior.LAGS)
             for i,v in enumerate(positions)}
        phase=2*np.pi*(day.dayofyear-1)/365.25
        row.update(known_doy_sin=np.sin(phase),known_doy_cos=np.cos(phase))
        for col in d.PROCESS:
            a=hist[:,positions[col]];ok=np.isfinite(a);valid=a[ok]
            recent=a[:3][np.isfinite(a[:3])];older=a[3:][np.isfinite(a[3:])]
            mean=lambda x:float(np.mean(x)) if len(x) else np.nan
            r={
                'last':valid[0] if len(valid) else np.nan,
                'age':float(np.asarray(d.prior.LAGS)[ok][0]) if len(valid) else np.nan,
                'count7':len(valid),'mean3':mean(recent),'mean7':mean(valid),
                'min7':float(min(valid)) if len(valid) else np.nan,
                'max7':float(max(valid)) if len(valid) else np.nan,
                'recent_old_delta':mean(recent)-mean(older),
                'curvature':a[0]-2*a[1]+a[2],
                'slope7':np.nan}
            if ok.sum()>=2:
                tt=offsets[ok];tc=tt-tt.mean()
                r['slope7']=float(np.dot(tc,valid-valid.mean())/np.dot(tc,tc))
            row.update({f'{col}_{key}':value for key,value in r.items()})
        for lag in d.prior.LAGS:
            for city in d.prior.NEIGH:
                row[f'{city}_minus_CS_lag{lag}']=row[f'{city}_lag{lag}']-row[f'PM25_lag{lag}']
        result.append([row[name] for name in columns])
        available.append(np.isfinite(hist[:,[positions[n] for n in ['PM25']+d.prior.NEIGH]]).any())
    return np.asarray(result,float),np.asarray(available,bool)


def independent_eligibility(frame,times,anypm):
    dates=pd.to_datetime(frame.Date);lookup={day:i for i,day in enumerate(dates)}
    ready=[]
    for i,day in enumerate(dates):
        stamps=[times.iloc[lookup[day-pd.Timedelta(days=k)]]
                if day-pd.Timedelta(days=k) in lookup else pd.NaT for k in d.prior.LAGS]
        valid=all(pd.notna(t) and t+pd.Timedelta(hours=24)<=day for t in stamps)
        ready.append(valid and anypm[i])
    return np.asarray(ready,bool)


def segment_metrics(group,ok):
    ids=np.flatnonzero(ok);sc=group.iloc[ids]
    kw=dict(reference_kind='archive_hourly_aggregate',day_window='D01 through D+1 00')
    m,_=scores(sc.date,sc.reference_pm25,sc.predicted_pm25,**kw)
    segments=np.split(ids,np.flatnonzero(np.diff(ids)>1)+1)
    sumkeys=['n_observed_events','n_predicted_events','n_matched_events','n_missed_events',
             'n_false_predicted_events','matched_peak_time_absolute_error_sum','on_time_events']
    totals={key:0 for key in sumkeys};events=[];boundary=0
    for seg in segments:
        g=group.iloc[seg];mm,ee=scores(g.date,g.reference_pm25,g.predicted_pm25,**kw)
        for key in sumkeys:totals[key]+=mm[key]
        for e in ee:
            boundary+=int(e['observed_start']==g.date.iloc[0] or e['observed_end']==g.date.iloc[-1])
        events.extend(ee)
    m.update(totals)
    m.update(calendar_n=len(group),available_n=len(ids),excluded_n=len(group)-len(ids),
             n_contiguous_segments=len(segments),n_boundary_censored_events=boundary,
             matched_peak_time_mae=totals['matched_peak_time_absolute_error_sum']/totals['n_matched_events'] if totals['n_matched_events'] else None,
             on_time_fraction=totals['on_time_events']/len(events) if events else None)
    top=max(events,key=lambda e:e['observed_peak']) if events else None
    m.update(highest_event_matched=top['matched'] if top else None,
             highest_event_offset_days=top['peak_offset_days'] if top else None)
    if events:
        w=np.array([max(e['observed_peak']-75,1) for e in events])
        costs=np.array([abs(e['peak_offset_days']) if e['matched'] else 3 for e in events])
        on=np.array([e['matched'] and e['peak_offset_days']==0 for e in events])
        m.update(weighted_timing_cost=float(w@costs/w.sum()),weighted_on_time_fraction=float(w@on/w.sum()),
                 event_peak_amplitude_rmse=float(np.sqrt(np.mean([e['amplitude_error_at_observed_peak']**2 for e in events]))))
    return m


def main():
    assert js(d.OUT/'completion.json')['completed']
    protected=js(d.OUT/'protected_sources.json')
    assert all(sha(p)==digest for p,digest in protected.items())
    frame,times=d.prior.load();x,sets=d.make_inputs(frame);cal=d.calendar(frame,times,x)
    xx,anypm=independent_features(frame,list(x.columns))
    np.testing.assert_allclose(xx,x.to_numpy(),rtol=1e-12,atol=1e-8,equal_nan=True)
    ready=independent_eligibility(frame,times,anypm)
    np.testing.assert_array_equal(ready,cal.input_available)
    target=np.isfinite(frame.PM25.to_numpy());np.testing.assert_array_equal(ready&target,cal.evaluable)
    # No target-day/future mutation may affect inputs OR whether a forecast is issued.
    candidate=np.flatnonzero(ready)
    queries=set(candidate[np.linspace(0,len(candidate)-1,9,dtype=int)].tolist())
    for date in ['2019-09-21','2021-01-05']:
        queries.add(int(np.flatnonzero(frame.Date.eq(date))[0]))
    for i in sorted(queries):
        for value in [np.nan,987654.321]:
            altered=frame.copy();altered.loc[i:,d.prior.FULL+d.prior.NEIGH]=value
            ax,_=d.make_inputs(altered);ac=d.calendar(altered,times,ax)
            np.testing.assert_allclose(ax.iloc[i],xx[i],rtol=1e-12,atol=1e-8,equal_nan=True)
            assert bool(ac.input_available.iloc[i])==bool(ready[i])
    # A missing middle day must keep its true calendar offset, not compress time.
    i=next(k for k in candidate if np.isfinite(x.PM25_lag4.iloc[k]))
    altered=frame.copy();altered.loc[i-4,'PM25']=np.nan
    ax,_=d.make_inputs(altered);aa,_=independent_features(altered,list(x.columns))
    assert pd.isna(ax.PM25_lag4.iloc[i])
    np.testing.assert_allclose(ax.iloc[i],aa[i],rtol=1e-12,atol=1e-8,equal_nan=True)
    try:d.make_inputs(frame.drop(index=i-4).reset_index(drop=True))
    except ValueError:pass
    else:raise AssertionError('Missing calendar date was silently compressed')

    pred=pd.read_csv(d.OUT/'predictions_full_calendar.csv',dtype={'fold':str},float_precision='round_trip')
    ledger=js(d.OUT/'fit_ledger.json');models={};max_pred_diff=0.;weight_groups=0;smoothing_groups=0
    lookup={name:i for i,name in enumerate(x.columns)}
    for fold in d.prior.FOLDS:
        name,cutoff,start,stop=fold;fd=d.OUT/f'fold_{name}'
        dates=pd.to_datetime(frame.Date)
        tr=np.flatnonzero(ready&target&dates.le(pd.Timestamp(cutoff)).to_numpy()&times.le(pd.Timestamp(cutoff)+pd.Timedelta(hours=23)).to_numpy())
        np.testing.assert_array_equal(np.load(fd/'training_calendar_ids.npy'),tr)
        ev=np.flatnonzero(frame.Date.between(start,stop));infer=ev[ready[ev]]
        assert times.iloc[tr].max()<pd.Timestamp(start)
        for item in [v for v in ledger if v['fold']==name]:
            arm=item['arm'];seed=item['seed'];g=pred[(pred.fold==name)&(pred.arm==arm)&(pred.seed==seed)].sort_values('date')
            assert len(g)==len(ev) and g.date.tolist()==frame.Date.iloc[ev].tolist()
            np.testing.assert_array_equal(g.input_available,ready[ev])
            np.testing.assert_array_equal(g.evaluable,(ready&target)[ev])
            np.testing.assert_array_equal(g.previous_evaluable,cal.previous_evaluable.iloc[ev])
            np.testing.assert_array_equal(g.recovered,cal.recovered.iloc[ev])
            np.testing.assert_allclose(g.reference_pm25,frame.PM25.iloc[ev],equal_nan=True)
            np.testing.assert_array_equal(np.isfinite(g.predicted_pm25),ready[ev])
            path=item['path'];assert sha(path)==item['sha256']
            if path not in models:models[path]=joblib.load(path)
            model=models[path];assert list(model.feature_names_in_)==item['columns']
            a=pd.DataFrame(xx[infer][:,[lookup[c] for c in item['columns']]],columns=item['columns'])
            with threadpool_limits(limits=2):p=np.maximum(model.predict(a),0)
            difference=float(np.max(abs(p-g.loc[g.input_available,'predicted_pm25'].to_numpy())))
            max_pred_diff=max(max_pred_diff,difference);assert difference<1e-9
            if arm.startswith(('G_','D_','S_')):
                bank=d.OLD/f'fold_{name}'/f'seed_{seed}'/arm[2:]
                qa=js(bank/'qualification.json');assert item['qualified']==qa['qualified']
                if not qa['qualified']:
                    assert item['added']==0 and Path(path)==fd/'M_process.joblib'
                    continue
                targets=pd.read_csv(bank/'accepted_joint_targets.csv',float_precision='round_trip')
                with np.load(fd/f'seed_{seed}'/f'{arm}_weights.npz') as w:
                    par=w['parents'];ids=w['calendar_ids'];weights=w['weights']
                    np.testing.assert_array_equal(ids,targets.calendar_id)
                    np.testing.assert_array_equal(tr[par],ids)
                    # Recorded old parent positions must refer to exactly those calendar dates.
                    with np.load(d.OLD/f'fold_{name}'/'training_bundle.npz') as old:
                        np.testing.assert_array_equal(old['train_calendar_ids'][targets.parent_index.to_numpy(int)],ids)
                    assert item['added']==len(ids)
                    counts=np.bincount(par,minlength=len(tr));yr=frame.PM25.to_numpy()[tr];ys=targets.PM25.to_numpy()
                    if arm.startswith('S_'):
                        np.testing.assert_array_equal(weights,np.ones(len(tr)))
                        f=np.linspace(0,200,len(tr));mean=(yr+np.bincount(par,weights=ys,minlength=len(tr)))/(1+counts)
                        mass=1/(1+counts)
                        original=np.sum(mass*(yr-f)**2)+np.sum(mass[par]*(ys-f[par])**2)
                        simplified=np.sum((mean-f)**2)
                        constant=np.sum(mass*(yr-mean)**2)+np.sum(mass[par]*(ys-mean[par])**2)
                        assert np.isclose(original,simplified+constant,rtol=1e-12,atol=1e-8)
                        smoothing_groups+=1
                    else:
                        np.testing.assert_allclose(weights[:len(tr)],1/(1+counts),rtol=0,atol=1e-14)
                        np.testing.assert_allclose(weights[:len(tr)]+np.bincount(par,weights=weights[len(tr):],minlength=len(tr)),1,rtol=0,atol=1e-14)
                        weight_groups+=1

    old=pd.read_csv(d.OLD/'predictions_full_calendar.csv',dtype={'fold':str},float_precision='round_trip')
    old=old[old.arm.isin(['H_full','P_last','H_poll_region','G_phys'])].copy()
    old['arm']='OLD_'+old.arm;old['previous_evaluable']=old.evaluable;old['recovered']=False
    allp=pd.concat([pred,old],ignore_index=True)
    saved=pd.read_csv(d.OUT/'metrics.csv',dtype={'fold':str},float_precision='round_trip')
    max_metric_diff=0.;metric_checks=0
    for row in saved.to_dict('records'):
        g=allp[(allp.arm==row['arm'])&(allp.seed==row['seed'])]
        if row['fold']!='pooled':g=g[g.fold==row['fold']]
        g=g.sort_values('date');column={'common':'previous_evaluable','all_available':'evaluable','recovered':'recovered'}[row['scope']]
        calculated=segment_metrics(g,g[column].to_numpy(bool))
        for key,value in calculated.items():
            if key not in row or isinstance(value,str):continue
            actual=row[key]
            if value is None:assert pd.isna(actual),(row['arm'],key,actual)
            else:
                delta=abs(float(value)-float(actual));max_metric_diff=max(max_metric_diff,delta)
                assert delta<1e-8,(row['arm'],row['scope'],key,value,actual)
        metric_checks+=1

    cli_checks=[]
    for fold in d.prior.FOLDS:
        name,cutoff,start,stop=fold
        g=pred[(pred.fold==name)&(pred.arm=='M_process')&(pred.seed==42)&pred.input_available].sort_values('date')
        # Include reference-unavailable days: predictions never require their target value.
        chosen=g.iloc[np.linspace(0,len(g)-1,3,dtype=int)]
        for row in chosen.itertuples():
            result=forecast_one(row.date,name,'M_process',42,frame=frame,source_times=times)
            diff=abs(result['predicted_pm25']-row.predicted_pm25);assert diff<1e-9
            cli_checks.append(dict(date=row.date,fold=name,replay_difference=diff))
        try:validate_request(None,str(pd.Timestamp(start)-pd.Timedelta(days=1)),name,'M_process',42)
        except ValueError:pass
        else:raise AssertionError('Future-trained model accepted a pre-fold target')
    # Validate a supplied model path as well as date/fold provenance.
    try:validate_request(d.OUT/'fold_2020/M_process.joblib','2018-12-01','2018','M_process',42)
    except ValueError as exc:assert 'does not match' in str(exc)
    else:raise AssertionError('Cross-fold supplied model path was accepted')
    try:validate_request(None,'2021-02-22','2020','M_process',42)
    except ValueError as exc:assert 'access cap' in str(exc)
    else:raise AssertionError('Post-cap date was accepted')
    special=[]
    for date,fold in [('2019-09-21','2019'),('2021-01-05','2020')]:
        r=pred[(pred.date==date)&(pred.fold==fold)&(pred.arm=='M_process')&(pred.seed==42)].iloc[0]
        result=forecast_one(date,fold,'M_process',42,frame=frame,source_times=times)
        difference=abs(result['predicted_pm25']-r.predicted_pm25);assert difference<1e-9
        special.append(dict(date=date,reference_available=bool(np.isfinite(r.reference_pm25)),
                            evaluable=bool(r.evaluable),recovered=bool(r.recovered),replay_difference=difference))
    assert not special[0]['reference_available'] and not special[0]['evaluable']
    assert special[1]['reference_available'] and special[1]['recovered']
    cli=Path(__file__).with_name('predict_forecast_repair_20261024.py')
    rejection=subprocess.run([sys.executable,str(cli),'--date','2018-12-01','--fold','2020'],capture_output=True,text=True)
    assert rejection.returncode==2 and 'outside the model frozen evaluation fold' in rejection.stderr
    assert all(sha(p)==digest for p,digest in protected.items())
    result=dict(passed=True,numeric_cap=d.prior.CAP,independently_reconstructed_features=xx.shape[1],
        feature_rows=len(frame),future_mutation_queries=len(queries),independent_input_availability=True,
        missing_calendar_days_never_compressed=True,unknown_targets_not_required_for_inference=True,
        replayed_fold_seed_arm_groups=len(ledger),unique_HGB_models=len(models),prediction_max_abs_difference=max_pred_diff,
        recomputed_metric_groups=metric_checks,metric_max_abs_difference=max_metric_diff,
        parent_mass_groups_verified=weight_groups,smoothing_objective_groups_verified=smoothing_groups,
        frozen_bank_calendar_remapping_and_fallback_verified=True,standalone_replays=cli_checks,
        special_missing_reference_and_history_replays=special,
        premature_model_CLI_rejected=True,cross_fold_model_path_rejected=True,post_cap_request_rejected=True,
        protected_sources_unchanged=True,
        limitation='Structural causality under assumed24h publicationbuffer; unknown upstream weather preprocessing and reused development years remain unresolved')
    (d.OUT/'independent_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
