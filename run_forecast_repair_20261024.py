"""Fixed structural ablation; preserve old outputs and reuse qualified GAN banks."""
from pathlib import Path
import json,sys,hashlib,shutil
import numpy as np
import pandas as pd
import sklearn,joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
import forecast_repair_20261024 as d

def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def js(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def model(seed):return HistGradientBoostingRegressor(max_iter=200,learning_rate=.05,max_leaf_nodes=15,l2_regularization=1,early_stopping=False,random_state=seed)

def main():
    out=d.OUT;out.mkdir(exist_ok=False)
    protocol=dict(status='frozen_before_fitting',date='2026-10-24',task='target day00 forecast next24h',
        purpose='Repair unnecessary complete-history rejection; test explicit process summaries instead of hyperparameter search',
        numeric_cap=d.prior.CAP,folds=d.prior.FOLDS,seeds=d.prior.SEEDS,lags=d.prior.LAGS,publication_buffer_hours=24,
        input_policy='NaNs retained, no target imputation, require at least one PM observation among3cities in lag2..8; metadata all available at issue',
        arms=['M_native','M_process','M_compact','M_poll','G_no_cov','G_phys','D_no_cov','D_phys','S_no_cov','S_phys'],
        fixed_model='HGB200/lr.05/leaves15/L2=1/no early stopping',
        hypotheses=['M_native tests changing complete-case training only','M_process tests calendar-aware recent versus old changes, extrema, age, counts, slopes and curvature','M_compact removes redundant raw environment lags','M_poll isolates upstream-weather limitation'],
        synthesis='0 new GAN fits; reuse frozen18 forecast banks, same qualification and accepted rows. Append synthetic future PM labels to exact parent history; remap parents by calendar_id. Attach all banks to M_process. Whole-bank fail returns M_process.',
        weights='Each original parent plus all its children sum to1; exact matched real duplicates',
        smoothing_control='S_phys/S_no_cov fit each unique parent once with mean(real label + generated labels). This is the same squared-error objective up to a constant; G differs only in tree row/bin/leaf implementation effects. Current augmentation expands target variation, not predictor support.',
        comparison='Report old834date common cohort, all newly evaluable dates, and recovered-only; compare schemes only on identical masks. Predictions emitted even when target reference unavailable.',
        acceptance='Coverage repair: recover valid-reference dates without future dependence. Predictive replacement: common-date all RMSE improves>=2%, high>=5%, ordinary<=1% worse, missed/false/timing no worse, no fold high deteriorates>5%. Fixed hierarchy M_native then M_compact then M_process; no selection of favorable seeds. GAN also must beat matched duplicate/no_cov in each seed and all9banks qualify.',
        research_limits=['Historical validation repeatedly used, not independent test','24h publication buffer is assumed','Weather upstream CTGAN provenance unverified','RI NO2daily+MDA8 is mixed-operator proxy, not conservation','Forecast GAN AP B does not trigger, forced mechanism ablation','No original estimation RMSE comparison'],
        references=['https://scikit-learn.org/stable/modules/ensemble.html#histogram-based-gradient-boosting'],
        runtime=dict(python=sys.executable,sklearn=sklearn.__version__,numpy=np.__version__))
    dump(out/'protocol_before_training.json',protocol)
    protected={}
    paths=[Path(__file__),Path(d.__file__),Path(d.prior.__file__),d.OLD/'protocol_before_training.json',d.OLD/'predictions_full_calendar.csv']
    paths += list(d.OLD.glob('fold_*/seed_*/*/qualification.json'))+list(d.OLD.glob('fold_*/seed_*/*/accepted_joint_targets.csv'))
    paths += [d.prior.prior.REF/f'{c}.csv' for c in d.prior.prior.CITIES]+[d.prior.prior.OLD/'长沙.csv']
    for p in paths:protected[str(p)]=sha(p)
    dump(out/'protected_sources.json',protected)
    snap=out/'code_snapshot';snap.mkdir()
    for p in paths:
        if p.suffix=='.py':shutil.copy2(p,snap/p.name)
    frame,times=d.prior.load();x,sets=d.make_inputs(frame);cal=d.calendar(frame,times,x)
    cal.to_csv(out/'calendar_manifest.csv',index=False)
    dump(out/'feature_sets.json',sets)
    records=[];ledger=[];fit_count=0;availability=[]
    for fold in d.prior.FOLDS:
        name,cutoff,start,stop=fold;fd=out/f'fold_{name}';fd.mkdir()
        tr=d.train_ids(cal,fold);ev=np.flatnonzero(cal.date.between(start,stop));infer=ev[cal.input_available.iloc[ev].to_numpy()]
        y=frame.PM25.to_numpy();lookup={j:i for i,j in enumerate(tr)}
        np.save(fd/'training_calendar_ids.npy',tr);bases={}
        for arm,cols in sets.items():
            m=model(42)
            with threadpool_limits(limits=2):m.fit(x.iloc[tr][cols],y[tr])
            p=fd/f'{arm}.joblib';joblib.dump(m,p);bases[arm]=(m,p);fit_count+=1
        availability.append(dict(fold=name,n_train=len(tr),calendar_n=len(ev),predictions=len(infer),evaluable=int(cal.evaluable.iloc[ev].sum()),previous=int(cal.previous_evaluable.iloc[ev].sum()),recovered=int(cal.recovered.iloc[ev].sum())))
        for seed in d.prior.SEEDS:
            sd=fd/f'seed_{seed}';sd.mkdir()
            for arm in protocol['arms']:
                added=0;qa=None;cols=sets[arm] if arm in sets else sets['M_process']
                m,p=bases[arm] if arm in sets else bases['M_process']
                if arm not in sets:
                    route=arm[2:];bank=d.OLD/f'fold_{name}'/f'seed_{seed}'/route;qa=js(bank/'qualification.json')
                    if qa['qualified']:
                        targets=pd.read_csv(bank/'accepted_joint_targets.csv',float_precision='round_trip');ids=targets.calendar_id.to_numpy(int)
                        par=np.array([lookup[j] for j in ids]);counts=np.bincount(par,minlength=len(tr));wreal=1/(1+counts);w=np.r_[wreal,wreal[par]]
                        np.testing.assert_allclose(wreal+np.bincount(par,weights=wreal[par],minlength=len(tr)),1,atol=1e-14)
                        xx=pd.concat([x.iloc[tr][cols],x.iloc[ids][cols]],ignore_index=True)
                        yy=np.r_[y[tr],targets.PM25.to_numpy() if arm.startswith(('G_','S_')) else y[ids]]
                        if arm.startswith('S_'):
                            xx=x.iloc[tr][cols]
                            yy=(y[tr]+np.bincount(par,weights=targets.PM25.to_numpy(),minlength=len(tr)))/(1+counts)
                            w=np.ones(len(tr))
                        m=model(seed)
                        with threadpool_limits(limits=2):m.fit(xx,yy,sample_weight=w)
                        p=sd/f'{arm}.joblib';joblib.dump(m,p);fit_count+=1;added=len(ids)
                        np.savez_compressed(sd/f'{arm}_weights.npz',parents=par,calendar_ids=ids,weights=w)
                with threadpool_limits(limits=2):pred=np.maximum(m.predict(x.iloc[infer][cols]),0)
                whole=np.full(len(ev),np.nan);whole[np.isin(ev,infer)]=pred
                records.extend(dict(fold=name,seed=seed,arm=arm,date=str(cal.date.iloc[j]),reference_pm25=float(y[j]),predicted_pm25=float(v),
                    input_available=bool(cal.input_available.iloc[j]),evaluable=bool(cal.evaluable.iloc[j]),previous_evaluable=bool(cal.previous_evaluable.iloc[j]),recovered=bool(cal.recovered.iloc[j])) for j,v in zip(ev,whole))
                ledger.append(dict(fold=name,seed=seed,arm=arm,path=str(p),sha256=sha(p),columns=cols,added=added,qualified=qa['qualified'] if qa else None))
        print(f'Completed fold {name}: {len(tr)} training rows, {cal.evaluable.iloc[ev].sum()} valid-reference predictions',flush=True)
    pred=pd.DataFrame(records);pred.to_csv(out/'predictions_full_calendar.csv',index=False)
    pd.DataFrame(availability).to_csv(out/'availability.csv',index=False);dump(out/'fit_ledger.json',ledger)
    # Add previous controls only on their original dates; preserve missing predictions.
    old=pd.read_csv(d.OLD/'predictions_full_calendar.csv',dtype={'fold':str},float_precision='round_trip')
    old=old[old.arm.isin(['H_full','P_last','H_poll_region','G_phys'])].copy();old['arm']='OLD_'+old.arm
    old['previous_evaluable']=old.evaluable;old['recovered']=False
    allp=pd.concat([pred,old],ignore_index=True);metrics=[];events=[]
    for (arm,seed),g in allp.groupby(['arm','seed']):
        for foldlabel,gf in [('pooled',g)]+list(g.groupby('fold')):
            gf=gf.sort_values('date')
            for scope,mask in [('common',gf.previous_evaluable),('all_available',gf.evaluable),('recovered',gf.recovered)]:
                if arm.startswith('OLD_') and scope!='common':continue
                ok=mask.to_numpy(bool)
                if not ok.any():continue
                pp=gf.predicted_pm25.to_numpy().copy();pp[~ok]=np.nan
                m,ee=d.prior.evaluate_calendar(gf.date,gf.reference_pm25,pp,ok)
                key=dict(arm=arm,seed=int(seed),fold=str(foldlabel),scope=scope)
                metrics.append(dict(**key,**m));events.extend(dict(**key,**e) for e in ee)
    pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False);pd.DataFrame(events).to_csv(out/'events.csv',index=False)
    assert all(sha(p)==h for p,h in protected.items())
    dump(out/'completion.json',dict(completed=True,new_HGB_fits=fit_count,new_GAN_fits=0,reused_GAN_banks=18,original_sources_unchanged=True,outer_test_accessed=False))
    table=pd.DataFrame(metrics);table=table[(table.fold=='pooled')&(table.scope=='common')]
    print(table.groupby('arm')[['rmse_all','rmse_high','rmse_clean','n_missed_events','matched_peak_time_mae']].mean().round(4).to_string())

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
