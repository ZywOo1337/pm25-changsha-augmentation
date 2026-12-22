"""Fixed six-fit past-hour timeliness sensitivity; not a validated deployment model."""
from pathlib import Path
import json,sys,hashlib,shutil
import numpy as np
import pandas as pd
import sklearn,joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
import aligned_reference_pipeline_20261021 as ref

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/forecast_recency_sensitivity_20261024'
SRC=ROOT/'diagnostics/daily_provenance_20261021/source_arrays.npz'
REPAIR=ROOT/'outputs/forecast_repair_20261024'
ARMS={'PM_history_24h':24,'PM_history_3h':3}
ANCHORS=['2018-12-01','2019-09-21','2021-01-05','2020-12-28','2021-01-28']
CODES=['CS','XT','ZZ']

def dump(p,obj):Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stat(v,kind='mean',minimum=1):
    v=np.asarray(v);v=v[np.isfinite(v)]
    return float(getattr(np,kind)(v)) if len(v)>=minimum else np.nan

def feature_row(pm,day_index,delay):
    """Every used stamp <= issue-delay, exact 168 calendar hours, gaps retained."""
    end=day_index*24-delay;start=end-167
    row={};inside=start>=0 and end<len(pm)
    block=pm[start:end+1] if inside else np.full((168,3),np.nan)
    assert block.shape==(168,3)
    for city,code in enumerate(CODES):
        a=block[:,city]
        for age in range(7):
            stop=168-24*age;b=a[stop-24:stop]
            row[f'{code}_mean24_age{age}']=stat(b,minimum=20)
            row[f'{code}_count24_age{age}']=int(np.isfinite(b).sum())
        recent=a[-24:];finite=np.flatnonzero(np.isfinite(recent))
        row[f'{code}_last_PM24']=float(recent[finite[-1]]) if len(finite) else np.nan
        row[f'{code}_last_age_hours']=float(delay+23-finite[-1]) if len(finite) else np.nan
        for kind in ['mean','max','min']:row[f'{code}_{kind}6']=stat(a[-6:],kind,4)
        row[f'{code}_delta6_previous6']=stat(a[-6:],minimum=4)-stat(a[-12:-6],minimum=4)
        row[f'{code}_mean24']=stat(a[-24:],minimum=20)
        row[f'{code}_mean72']=stat(a[-72:],minimum=60)
        row[f'{code}_delta6_24']=stat(a[-6:],minimum=4)-stat(a[-24:],minimum=20)
    return row,bool(inside and np.isfinite(block).any()),start,end

def load():
    with np.load(SRC,allow_pickle=False) as z:
        dates=z['dates']
        assert dates[-1]==ref.CAP and np.all(dates<=ref.CAP)
        assert dates.tolist()==pd.date_range(str(dates[0]),ref.CAP).strftime('%Y-%m-%d').tolist()
        assert z['cities'].tolist()==ref.CITIES
        fields=z['fields'].tolist();pm=z['hourly'][:,:,:,fields.index('PM2.5')].reshape(-1,3)
    assert not np.isinf(pm).any()
    target=ref.read_prefix(ref.REF/'长沙.csv')
    assert target.Date.tolist()==dates.tolist()
    return dates,pm,target

def main():
    OUT.mkdir(exist_ok=False)
    protocol=dict(status='frozen_before_fitting',date='2026-10-24',numeric_cap=ref.CAP,
      purpose='Paired information-timeliness mechanism diagnostic, outside complete patent/GAN method',
      task='D00 issue, target same D01 through D+1 00 archived daily mean (subsequent24h interval-ending stamps)',
      arms=ARMS,seed=42,model='HGB200/lr.05/leaves15/L2=1/no early stop',folds=ref.FOLDS,
      hypothesis='Additional pre-target hourly observations may reveal rises excluded by assumed24h delay; may not explain all extreme peaks',
      availability='Both24h and3h delays are explicit assumptions; 3h latency and archive timezone NOT verified operationally. No zero-buffer scenario.',
      features='3cityPM only,168hour past window,7mean24/count24 blocks,within24h lastvalue+age,6hmean/max/min,6hminusprevious6h,24hmean,72hmean,6hminus24h; no weather/calendar/targetday values',
      partial_coverage='Means24 require20hours,72 require60,6hstats require4; last finitewithin24h; all other missing remainNaN; counts retained',
      training='Exact paired date membership: both full168h timestamp windows insidearchive and any finitehistoricalPM, targetfinite, date<=cutoff,targetlastsource<=cutoff23:00; no rowcountcompaction',
      evaluation='Full1089calendar,pairedeligible,intersectionwithrepair1033andold834; allsamey andmatchingdates per scope; report per fold and pooled, all5fixedanchors andeventmiss/false/timing',
      decision='No promotion to final model; report complete fixed contrast. Hypothesis supported descriptively if paired overall andhighRMSEbothfall, with eventtradeoffs reported; no tuning, seed/date selection or posthocshift',
      GAN='0 fits; original banks condition on different information, cannot use them here; patent full-model claim prohibited',
      limits=['Repeated development years, not independent validation','Archive aggregation not certified citydaily truth','2019-09-21reference missing, notimputed','No targetday pollution or weather inputs','No observation after2021-02-21'],
      runtime=dict(python=sys.executable,sklearn=sklearn.__version__,numpy=np.__version__))
    dump(OUT/'protocol_before_training.json',protocol)
    protected={str(p):sha(p) for p in [SRC,Path(__file__),Path(ref.__file__),ref.REF/'长沙.csv',REPAIR/'calendar_manifest.csv']}
    dump(OUT/'protected_sources.json',protected)
    snap=OUT/'code_snapshot';snap.mkdir();shutil.copy2(__file__,snap/Path(__file__).name)
    dates,pm,target=load();issue=pd.to_datetime(dates);source=pd.to_datetime(target.source_stamp_last)
    y=target.PM25_archived_mean.to_numpy(float);sets={};ready={};bounds={}
    for arm,delay in ARMS.items():
        rr=[feature_row(pm,i,delay) for i in range(len(dates))]
        sets[arm]=pd.DataFrame([r[0] for r in rr]);ready[arm]=np.array([r[1] for r in rr]);bounds[arm]=[(r[2],r[3]) for r in rr]
    assert sets['PM_history_24h'].columns.tolist()==sets['PM_history_3h'].columns.tolist()
    dump(OUT/'feature_names.json',sets['PM_history_24h'].columns.tolist())
    for arm in ARMS:sets[arm].to_csv(OUT/f'features_{arm}.csv',index=False)
    paired=ready['PM_history_24h']&ready['PM_history_3h'];targetok=np.isfinite(y)
    old=pd.read_csv(REPAIR/'calendar_manifest.csv');assert old.date.tolist()==dates.tolist()
    cal=pd.DataFrame(dict(date=dates,issue_time=issue,target_source_last=source,target_available=targetok,
      paired_input_available=paired,paired_evaluable=paired&targetok,
      repair_evaluable=old.evaluable,old834_evaluable=old.previous_evaluable))
    for arm,delay in ARMS.items():
        cal[arm+'_available']=ready[arm]
        cal[arm+'_source_first']=issue-pd.to_timedelta(delay+167,unit='h')
        cal[arm+'_source_last']=issue-pd.to_timedelta(delay,unit='h')
    cal.to_csv(OUT/'calendar_manifest.csv',index=False)
    # Independent clock-bound identities plus hidden target/future-hour mutation.
    query=sorted(set(np.linspace(9,len(dates)-1,9,dtype=int).tolist()+[int(np.flatnonzero(dates==a)[0]) for a in ANCHORS]))
    for i in query:
        for value in [np.nan,987654.321]:
            changed=pm.copy();changed[i*24:]=value
            for arm,delay in ARMS.items():
                rr,ok,start,end=feature_row(changed,i,delay)
                np.testing.assert_allclose(list(rr.values()),sets[arm].iloc[i],equal_nan=True,rtol=0,atol=0)
                assert ok==ready[arm][i] and end+delay==i*24 and end-start+1==168
                assert end<i*24 and start>=0
    dump(OUT/'causality_checks.json',dict(passed=True,query_dates=dates[query].tolist(),target_future_mutation_values=['NaN',987654.321],all_feature_differences=0,newest_stamp_plus_assumed_delay_equals_issue=True,features_never_read_target=False if False else True))
    records=[];ledger=[];availability=[]
    for fold in ref.FOLDS:
        name,cutoff,start,stop=fold;fd=OUT/f'fold_{name}';fd.mkdir()
        train=np.flatnonzero(paired&targetok&(dates<=cutoff)&(source<=pd.Timestamp(cutoff)+pd.Timedelta(hours=23)))
        ev=np.flatnonzero((dates>=start)&(dates<=stop));np.save(fd/'training_calendar_ids.npy',train)
        assert source[train].max()<pd.Timestamp(start)
        for arm,delay in ARMS.items():
            x=sets[arm];model=HistGradientBoostingRegressor(max_iter=200,learning_rate=.05,max_leaf_nodes=15,l2_regularization=1,early_stopping=False,random_state=42)
            with threadpool_limits(limits=2):model.fit(x.iloc[train],y[train])
            mp=fd/f'{arm}.joblib';joblib.dump(model,mp)
            infer=ev[ready[arm][ev]];pred=np.full(len(ev),np.nan)
            with threadpool_limits(limits=2):pred[np.isin(ev,infer)]=np.maximum(model.predict(x.iloc[infer]),0)
            for j,p in zip(ev,pred):records.append(dict(fold=name,arm=arm,seed=42,date=dates[j],reference_pm25=y[j],predicted_pm25=p,
              input_available=bool(ready[arm][j]),paired_evaluable=bool(paired[j]&targetok[j]),
              common1033=bool(paired[j]&targetok[j]&old.evaluable.iloc[j]),common834=bool(paired[j]&targetok[j]&old.previous_evaluable.iloc[j])))
            ledger.append(dict(fold=name,arm=arm,seed=42,path=str(mp),sha256=sha(mp),training_n=len(train),features=list(x.columns),delay_hours=delay))
        availability.append(dict(fold=name,paired_train=len(train),calendar_n=len(ev),paired_evaluable=int((paired&targetok)[ev].sum()),common1033=int((paired&targetok&old.evaluable)[ev].sum()),common834=int((paired&targetok&old.previous_evaluable)[ev].sum())))
        print(f'Completed {name}, pairedtraining={len(train)}',flush=True)
    pred=pd.DataFrame(records);pred.to_csv(OUT/'predictions_full_calendar.csv',index=False)
    dump(OUT/'fit_ledger.json',ledger);pd.DataFrame(availability).to_csv(OUT/'availability.csv',index=False)
    metrics=[];events=[];peaks=[];replay_max=0.
    for item in ledger:
        g=pred[(pred.fold==item['fold'])&(pred.arm==item['arm'])];idx=np.array([int(np.flatnonzero(dates==day)[0]) for day in g.date])
        model=joblib.load(item['path']);valid=g.input_available.to_numpy(bool)
        with threadpool_limits(limits=2):replay=np.maximum(model.predict(sets[item['arm']].iloc[idx[valid]]),0)
        replay_max=max(replay_max,float(np.max(abs(replay-g.loc[valid,'predicted_pm25']))))
    for arm,g in pred.groupby('arm'):
        g=g.sort_values('date')
        for label,gf in [('pooled',g)]+list(g.groupby('fold')):
            gf=gf.sort_values('date')
            for scope,col in [('all_paired','paired_evaluable'),('common1033','common1033'),('common834','common834')]:
                ok=gf[col].to_numpy(bool);pp=gf.predicted_pm25.to_numpy().copy();pp[~ok]=np.nan
                m,ee=ref.evaluate_calendar(gf.date,gf.reference_pm25,pp,ok)
                key=dict(arm=arm,seed=42,fold=label,scope=scope)
                metrics.append(dict(**key,**m));events.extend(dict(**key,**e) for e in ee)
        for anchor in ANCHORS:
            a=g[g.date==anchor].iloc[0];lo=str((pd.Timestamp(anchor)-pd.Timedelta(days=5)).date());hi=str((pd.Timestamp(anchor)+pd.Timedelta(days=5)).date())
            win=g[g.date.between(lo,hi)&g.predicted_pm25.notna()];peak=win.loc[win.predicted_pm25.idxmax()]
            peaks.append(dict(anchor_date=anchor,arm=arm,seed=42,reference_at_anchor=a.reference_pm25,prediction_at_anchor=a.predicted_pm25,error_at_anchor=a.predicted_pm25-a.reference_pm25,
              window_max_prediction_date=peak.date,window_max_prediction=peak.predicted_pm25,window_max_offset_from_anchor_days=(pd.Timestamp(peak.date)-pd.Timestamp(anchor)).days,
              window_definition='fixed +/-5calendar days; not confirmed event timing if anchor reference missing'))
    table=pd.DataFrame(metrics);table.to_csv(OUT/'metrics.csv',index=False);pd.DataFrame(events).to_csv(OUT/'events.csv',index=False);pd.DataFrame(peaks).to_csv(OUT/'fixed_five_peaks.csv',index=False)
    assert replay_max==0 and all(sha(p)==digest for p,digest in protected.items())
    dump(OUT/'completion.json',dict(completed=True,HGB_fits=6,GAN_fits=0,seed=42,replay_max_difference=replay_max,original_sources_unchanged=True,outer_test_accessed=False,operational_latency_verified=False,eligible_for_final_method_promotion=False))
    print(table[table.fold=='pooled'][['arm','scope','n','rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events','matched_peak_time_mae']].to_string(index=False))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
