"""Fixed natural probability gate and state-conditioned six-hour experts.

The state is a future label during fitting, never an inference-time input.
No second-stage model is fitted to in-sample forecasts.
"""
from pathlib import Path
import json,hashlib,shutil,sys
import numpy as np
import pandas as pd
import sklearn,joblib
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
import forecast_hourly_chem_20261027 as hist

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/forecast_regime_gate_20261027'
PREV=ROOT/'outputs/forecast_hourly_chem_20261027'
RATIO=ROOT/'outputs/forecast_retention_20261026'
TRAJ=ROOT/'outputs/forecast_trajectory_20261025'
ARMS=['GATE_MODEL','GATE_CONSTANT']
ANCHORS=['2018-12-01','2019-09-21','2021-01-05','2020-12-28','2021-01-28']
BASELINES=['CHEM_REGION','ENV_BLOCK6','RATIO_SHAPE']
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def reg():return HistGradientBoostingRegressor(max_iter=200,learning_rate=.05,max_leaf_nodes=15,l2_regularization=1,early_stopping=False,random_state=42)
def classifier():return HistGradientBoostingClassifier(max_iter=200,learning_rate=.05,max_leaf_nodes=15,l2_regularization=1,early_stopping=False,random_state=42)

def main():
    OUT.mkdir(exist_ok=False)
    protocol=dict(status='frozen_before_fitting',date='2026-10-27',numeric_cap='2021-02-21',
       task='D00 issue, subsequent D01..D+1 00; same assumed 3h PM/NO2/O3_8h and 24h historical environment delays, unknown publication latency and timezone',
       hypothesis='Natural probability of future daily PM>75 and condition-specific six-hour concentration may differ across pollution regimes; evaluate expected conditional mixture, not a true-label inference gate. Model cannot create information about unobserved future spikes.',
       inputs='126 CHEM_REGION features and NaN masks frozen 20261027; no target-day pollution/environment enters predictors',
       supervision='Three folds: exact old training ids 772/1058/1352, complete24-hour labels. C=1[future24hmean>75] is observed only for training and later scoring, not available at inference; all training labels precede fold cutoff.',
       models='One natural-weight HGBClassifier and 2x4 class-specific HGBRegressors per fold; fixed 200 iter, lr.05, leaves15, l2=1, no early stop, min leaf default20, seed42. High and low expert A²/mean(A² for full training fold) sample weights correspond to absolute concentration MSE. Fail before fitting on class count<40, do not modify thresholds.',
       target='Each expert fits six-hour block mean / A; A positive historical anchor as frozen 20261026; nonnegative clipped expert ratios are multiplied by A. Four blocks averaged equally; no target availability mask in prediction.',
       gate='GATE_MODEL: p(x) naturally trained classifier, predict_proba; p*high+(1-p)*low. GATE_CONSTANT: same saved experts and training empirical high-class prevalence; no extra fits. Class labels supervise experts only during fitting, never select inference branch. No second-stage learner or in-sample stacking.',
       baselines='Reuse frozen CHEM_REGION, RATIO_SHAPE, ENV_BLOCK6. Same 126 predictors, same trainingids and input-ready days for both candidate and CHEM_REGION. Evaluation masks all1036, complete904, old834.',
       evaluation='Every fold, pooled, all/high/ordinary RMSE and bias, day hit and false, event miss/false/weighted timing/matched timing, fixed five dates and global maximum. Probability gate Brier/reliability 0,.1,..1 and climatological training-prior baseline. Report sample sizes. Historical folds have already been reused repeatedly.',
       acceptance='Each candidate vs CHEM_REGION and ENV_BLOCK6 independently: pooled all RMSE improves >=2%, high>=5%, ordinary worsens <=1%, event misses/false/matched timing no worse, no fold high RMSE worsens >5%. GATE_MODEL additionally must beat GATE_CONSTANT on Brier and both all/high RMSE. All candidates retained, no automatic adoption.',
       physics='No new GAN, no new physical soft loss; same historic ENV inputs and patent-inspired original code retained. RI mixed dailyNO2/MDA8 proxy, not chemical conservation.',
       prior_work='Existing 20261018 phase-coupled decoder used true training phase and predicted softmax gate but same-day environmental estimates and failed; this is a binary threshold conditional expectation alternative with issue-time history, not a novel architecture.',
       literature=['https://proceedings.mlr.press/v238/ni24a.html'],
       planned_new_fits=dict(classifiers=3,regression_heads=24,GAN=0),seed=42,original_model_reuse=True,
       limitations=['3h PM/NO2/O3 publication/timezone not verified','O3_8h statistics provenance unknown','weather upstream CTGAN scope unknown','valid reference is archive estimate, not official verified daily','existing historical development years repeatedly used','no observations past2021-02-21','extreme >200 scarce in train'],
       runtime=dict(python=sys.executable,sklearn=sklearn.__version__,numpy=np.__version__))
    dump(OUT/'protocol_before_training.json',protocol)
    protected_files=[Path(__file__),Path(hist.__file__),PREV/'predictions_full_calendar.csv',PREV/'features_CHEM_REGION.csv',PREV/'fit_ledger.json',PREV/'independent_verification.json',TRAJ/'future_label_audit.npz',RATIO/'calendar_manifest.csv']
    protected_files+=list(PREV.glob('fold_*/CHEM_REGION_head*.joblib'))+list(RATIO.glob('fold_*/training_calendar_ids.npy'))
    protected={str(p):sha(p) for p in protected_files};dump(OUT/'protected_sources.json',protected)
    snap=OUT/'code_snapshot';snap.mkdir();shutil.copy2(__file__,snap/Path(__file__).name)
    with np.load(TRAJ/'future_label_audit.npz',allow_pickle=False) as z:
        dates=z['dates'];assert dates[-1]=='2021-02-21' and np.all(dates<='2021-02-21')
        hours=z['hourly_pm25'];y=z['daily_pm25'];complete=z['complete24']
    cal=pd.read_csv(RATIO/'calendar_manifest.csv',float_precision='round_trip');x=pd.read_csv(PREV/'features_CHEM_REGION.csv',float_precision='round_trip')
    assert cal.date.tolist()==dates.tolist() and len(x)==len(dates) and len(x.columns)==126
    ready=cal.paired_input_available.to_numpy(bool);anchor=cal.preissue_anchor.to_numpy(float);assert np.isfinite(anchor).all() and (anchor>=5).all()
    dump(OUT/'feature_names.json',x.columns.tolist())
    old=pd.read_csv(PREV/'predictions_full_calendar.csv',dtype={'fold':str},float_precision='round_trip')
    records=[];ledger=[];probrows=[];hourmetrics=[];count=0;folds=hist.retention.prior.daily.FOLDS
    for name,cut,start,stop in folds:
        fd=OUT/f'fold_{name}';fd.mkdir();tr=np.load(RATIO/f'fold_{name}/training_calendar_ids.npy');np.save(fd/'training_calendar_ids.npy',tr)
        assert dates[tr[-1]]<=cut and bool(complete[tr].all()) and np.isfinite(hours[tr]).all() and np.isfinite(y[tr]).all() and ready[tr].all()
        expected=np.flatnonzero(ready&np.isfinite(y)&complete&(dates<=cut)&(pd.to_datetime(cal.target_source_last)<=pd.Timestamp(cut)+pd.Timedelta(hours=23)))
        np.testing.assert_array_equal(tr,expected);np.testing.assert_allclose(hours[tr].mean(1),y[tr],rtol=0,atol=1e-12)
        labels=(y[tr]>75).astype(int);n0=int((labels==0).sum());n1=int((labels==1).sum());assert n0>=40 and n1>=40
        prevalence=float(labels.mean());labels4=hours[tr].reshape(-1,4,6).mean(2);weights=anchor[tr]**2/np.mean(anchor[tr]**2)
        np.savez_compressed(fd/'training_supervision.npz',calendar_ids=tr,class_label=labels,anchor=anchor[tr],future_block_means=labels4,ratio_weights=weights)
        ev=np.flatnonzero((dates>=start)&(dates<=stop));infer=ev[ready[ev]]
        c=classifier()
        with threadpool_limits(limits=2):c.fit(x.iloc[tr],labels);prob=c.predict_proba(x.iloc[infer])[:,1]
        assert c.classes_.tolist()==[0,1] and np.isfinite(prob).all() and (prob>=0).all() and (prob<=1).all()
        cpath=fd/'gate_classifier.joblib';joblib.dump(c,cpath);count+=1
        expert=[];expert_entries=[]
        for state in [0,1]:
            u=labels==state;outputs=[]
            for j in range(4):
                m=reg()
                with threadpool_limits(limits=2):m.fit(x.iloc[tr[u]],labels4[u,j]/anchor[tr[u]],sample_weight=weights[u]);p=np.maximum(m.predict(x.iloc[infer]),0)*anchor[infer]
                mp=fd/f'expert_state{state}_head{j}.joblib';joblib.dump(m,mp);count+=1;outputs.append(p);expert_entries.append(dict(state=state,head=j,path=str(mp),sha256=sha(mp),training_n=int(u.sum())))
            expert.append(np.column_stack(outputs))
        expert=np.stack(expert,axis=1)
        assert expert.shape==(len(infer),2,4)
        joined={};loc=np.isin(ev,infer)
        for arm in ARMS:
            gate=prob if arm=='GATE_MODEL' else np.full(len(infer),prevalence)
            blocks=expert[:,0,:]*(1-gate[:,None])+expert[:,1,:]*gate[:,None]
            th=np.repeat(blocks,6,axis=1);p=th.mean(1);whole=np.full(len(ev),np.nan);whole[loc]=p
            wh=np.full((len(ev),24),np.nan);wh[loc]=th;joined[arm]=wh
            for j,v in zip(ev,whole):
                records.append(dict(fold=name,arm=arm,seed=42,date=str(dates[j]),reference_pm25=float(y[j]),predicted_pm25=float(v),input_available=bool(ready[j]),evaluable=bool(cal.paired_evaluable.iloc[j]),complete24=bool(cal.paired_evaluable.iloc[j]&complete[j]),common834=bool(cal.paired_evaluable.iloc[j]&cal.old834_evaluable.iloc[j]),preissue_anchor=float(anchor[j])))
            for scope,mask in [('all_available',cal.paired_evaluable.iloc[ev].to_numpy()),('complete24',(cal.paired_evaluable&cal.complete24_target).iloc[ev].to_numpy())]:
                for h in range(24):
                    ok=mask&np.isfinite(hours[ev,h])&np.isfinite(wh[:,h]);err=wh[ok,h]-hours[ev[ok],h]
                    hourmetrics.append(dict(fold=name,arm=arm,scope=scope,horizon=h+1,n=int(ok.sum()),rmse=float(np.sqrt(np.mean(err**2))),bias=float(err.mean())))
        allprob=np.full(len(ev),np.nan);allprob[loc]=prob
        for j,p in zip(ev,allprob):probrows.append(dict(fold=name,date=str(dates[j]),input_available=bool(ready[j]),evaluable=bool(cal.paired_evaluable.iloc[j]),reference_pm25=float(y[j]),natural_probability=float(p),train_frequency=prevalence))
        np.savez_compressed(fd/'predicted_hour_trajectories.npz',dates=dates[ev],reference_hours=hours[ev],inference_calendar_ids=infer,probability=prob,training_frequency=prevalence,expert_blocks=expert,**joined)
        ledger.append(dict(fold=name,train_n=len(tr),low_n=n0,high_n=n1,train_frequency=prevalence,training_ids_sha256=sha(fd/'training_calendar_ids.npy'),feature_columns=list(x.columns),classifier=dict(path=str(cpath),sha256=sha(cpath)),experts=expert_entries))
        dump(OUT/'fit_ledger_partial.json',ledger);pd.DataFrame(records).to_csv(OUT/'predictions_partial.csv',index=False)
        print(f'Completed {name}: {n0}/{n1} low/high; {count}/27 models',flush=True)
    pred=pd.DataFrame(records);prior=old[old.arm.isin(BASELINES)];pred=pd.concat([pred,prior[pred.columns]],ignore_index=True);pred.to_csv(OUT/'predictions_full_calendar.csv',index=False)
    probdf=pd.DataFrame(probrows);probdf.to_csv(OUT/'gate_probabilities_full_calendar.csv',index=False);dump(OUT/'fit_ledger.json',ledger);pd.DataFrame(hourmetrics).to_csv(OUT/'hourly_metrics.csv',index=False)
    metrics=[];events=[];peaks=[];probmetrics=[];reliability=[]
    for arm,g in pred.groupby('arm'):
        for fold,gf in [('pooled',g)]+list(g.groupby('fold')):
            gf=gf.sort_values('date')
            for scope,col in [('all_available','evaluable'),('complete24','complete24'),('common834','common834')]:
                mask=gf[col].to_numpy(bool);pp=gf.predicted_pm25.to_numpy().copy();pp[~mask]=np.nan
                m,ee=hist.retention.prior.daily.evaluate_calendar(gf.date,gf.reference_pm25,pp,mask);key=dict(arm=arm,fold=str(fold),seed=42,scope=scope)
                metrics.append(dict(**key,**m));events.extend(dict(**key,**e) for e in ee)
        for date in ANCHORS:
            row=g[g.date==date].iloc[0];q=pd.Timestamp(date);w=g[g.date.between(str((q-pd.Timedelta(days=5)).date()),str((q+pd.Timedelta(days=5)).date()))&g.predicted_pm25.notna()]
            top=w.loc[w.predicted_pm25.idxmax()];known=bool(np.isfinite(row.reference_pm25))
            peaks.append(dict(arm=arm,anchor_date=date,reference_at_anchor=row.reference_pm25,prediction_at_anchor=row.predicted_pm25,window_max_prediction_date=top.date,window_max_prediction=top.predicted_pm25,window_max_offset_from_anchor_days=(pd.Timestamp(str(top.date))-q).days if known else np.nan,reference_anchor_available=known))
    for fold,g in [('pooled',probdf)]+list(probdf.groupby('fold')):
        g=g[g.evaluable].copy();truth=(g.reference_pm25.to_numpy()>75).astype(int)
        for kind in ['natural_probability','train_frequency']:
            pp=g[kind].to_numpy(float);probmetrics.append(dict(fold=str(fold),kind=kind,n=len(g),n_high=int(truth.sum()),brier=float(np.mean((pp-truth)**2)),mean_probability=float(pp.mean()),observed_frequency=float(truth.mean())))
            groups=np.minimum((pp*10).astype(int),9)
            for binid in range(10):
                ix=groups==binid;reliability.append(dict(fold=str(fold),kind=kind,bin=binid,left=binid/10,right=(binid+1)/10,n=int(ix.sum()),mean_probability=float(pp[ix].mean()) if ix.any() else np.nan,observed_frequency=float(truth[ix].mean()) if ix.any() else np.nan))
    met=pd.DataFrame(metrics);met.to_csv(OUT/'metrics.csv',index=False);pd.DataFrame(events).to_csv(OUT/'events.csv',index=False);pd.DataFrame(peaks).to_csv(OUT/'fixed_five_peaks.csv',index=False)
    pd.DataFrame(probmetrics).to_csv(OUT/'probability_metrics.csv',index=False);pd.DataFrame(reliability).to_csv(OUT/'probability_reliability.csv',index=False)
    pool=met[(met.fold=='pooled')&(met.scope=='all_available')].set_index('arm');checks=[]
    for arm in ARMS:
        for base in ['CHEM_REGION','ENV_BLOCK6']:
            a,b=pool.loc[arm],pool.loc[base]
            flags=dict(all_gain2pct=bool(a.rmse_all<=.98*b.rmse_all),high_gain5pct=bool(a.rmse_high<=.95*b.rmse_high),ordinary_no_over1pct=bool(a.rmse_clean<=1.01*b.rmse_clean),misses_not_worse=bool(a.n_missed_events<=b.n_missed_events),false_not_worse=bool(a.n_false_predicted_events<=b.n_false_predicted_events),timing_not_worse=bool(a.matched_peak_time_mae<=b.matched_peak_time_mae))
            fa=met[(met.arm==arm)&(met.fold!='pooled')&(met.scope=='all_available')].set_index('fold');fb=met[(met.arm==base)&(met.fold!='pooled')&(met.scope=='all_available')].set_index('fold')
            flags['no_fold_high_over5pct_worse']=bool((fa.rmse_high<=1.05*fb.rmse_high).all());checks.append(dict(arm=arm,baseline=base,**flags,passed=all(flags.values())))
    pp=pd.DataFrame(probmetrics);brier=pp[(pp.fold=='pooled')].set_index('kind');p0,p1=pool.loc['GATE_MODEL'],pool.loc['GATE_CONSTANT']
    gate_vs_constant=dict(brier_better=bool(brier.loc['natural_probability','brier']<brier.loc['train_frequency','brier']),all_better=bool(p0.rmse_all<p1.rmse_all),high_better=bool(p0.rmse_high<p1.rmse_high))
    accepted=[a for a in ARMS if all(z['passed'] for z in checks if z['arm']==a) and (a!='GATE_MODEL' or all(gate_vs_constant.values()))]
    dump(OUT/'adoption_decision.json',dict(accepted_candidates=accepted,checks=checks,gate_vs_constant=gate_vs_constant,operational_model_adopted=False))
    assert count==27 and all(sha(p)==h for p,h in protected.items())
    dump(OUT/'completion.json',dict(completed=True,classifier_fits=3,regression_head_fits=24,new_GAN_fits=0,cap='2021-02-21',outer_test_accessed=False,independent_audit_pending=True))
    print(pool[['n','rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events','matched_peak_time_mae']].round(4).to_string())
    print(pd.DataFrame(probmetrics)[['fold','kind','n','brier']].to_string(index=False),flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
