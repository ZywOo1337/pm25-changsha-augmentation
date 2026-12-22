"""Fixed ablation: physical input projection and archive-coverage weights.

Shared residual expert only. Local direct expert stays frozen in all arms.
All targets retained; incomplete archive means are never model inputs/labels.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse,hashlib,json,time,shutil
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
import oof_spatial_meta_models_20261019 as meta
from audit_pipeline_bugs_20261020 import rebuild
from pm25_evaluation import scores

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/input_quality_trial_20261020'
OLD=ROOT/'outputs/oof_spatial_correction_20261019'
PREFIX=ROOT/'data/multicity_training_prefix_20261018'
REGISTRY=ROOT/'outputs/pipeline_bug_audit_20261020/reference_provenance_registry.csv'
ATTACHMENT=Path('E:/Wechatfiles/xwechat_files/LOCAL_USER/temp/RWTemp/2025-11/debbf66bc96ab1b9c33911395a9bfeef/cities_长株潭_长沙_ctgan_imputed_anomaly.xlsx')
SEEDS=[42,2026,3407];CAP='2021-02-21';CITIES=['长沙','湘潭','株洲']
FOLDS=[('2017','2017-03-01','2018-02-28'),('2018','2018-03-01','2019-02-28'),('2019','2019-03-01','2020-02-29'),('2020','2020-03-01',CAP)]

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def csv(p):return pd.read_csv(p,float_precision='round_trip')
def bank(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def dump(p,obj):Path(p).write_text(json.dumps(meta.jsonable(obj),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def old_folder(seed,fold,role):return OLD/(f'inner_seed_{seed}/{role}' if fold=='2017' else f'final_experts/seed_{seed}/fold_{fold}/{role}')
def arrays():return bank(OUT/'training_features.npz')

def prepare():
    assert not OUT.exists(),'Use a new directory; do not overwrite trials'
    assert sha(ATTACHMENT)==js(PREFIX/'source_manifest.json')['workbooks'][0]['source_sha256']
    OUT.mkdir();protocol=dict(primary='Q_P',numeric_cap=CAP,seeds=SEEDS,folds=FOLDS,
        task='same-day concentration estimation; not day-ahead forecasting',
        B='Shared R59 residual expert: project negative PM25 and MDA8 inputs to zero, RH to [0,100], then rebuild history and contrasts. Original absolute targets unchanged.',
        Q='Same B, with training weights .25 when that city/date archive PM2.5 coverage <20 hours, otherwise1. Normalize weights to mean1. Archive concentrations are NEVER read as features or targets.',
        caveat='Archive coverage is only an uncertain reliability proxy. It is NOT an imputation flag or proof a label is erroneous; day windows remain unknown.',
        frozen_components='L56 direct expert and original neighbour baseline remain identical across arms; this trial repairs the shared residual branch, not the entire historical data pipeline.',
        parameters=js(OLD/'protocol_before_training.json')['protocol']['parameters'],
        base_control='Original C_oof_simplex, A_oof_additive, P_oof_softphysics; B/Q use same 1200-tree Ordered parameters and same seeds. Reuse a fitted tree only if X,y,weight match exactly.',
        meta='Past OOF only, 7-day embargo; C simplex, A additive, P same additive with original .2 soft directional penalty; Q also weights meta loss by its own past CS coverage. No uncertainty feature at inference.',
        primary_gate='Q_P vs original C, in EVERY seed pooled: overall/ordinary RMSE no higher, high RMSE strictly lower, missed/false events no more, matched timing sum no larger.',
        secondary_gate='Same fixed gate reported for each B/Q head, no best-seed/date choice. Any apparent winner remains exploratory and is not blind validation.',
        peak_gate='All nine fold/seed highest-reference events matched on same date and annual maximum date equal; report amplitude too.',
        target_policy='All CS reference values retained. Only already-established absolute-negative auxiliary training targets excluded. No deletion of difficult evaluation days.',
        no_new_GAN=True,GAN_provenance='Existing generation histories remain untouched; these tree fits use real provided-table rows only. Not a complete patent GAN reproduction.',
        physical_limit='NO2+MDA8 is a proxy with mismatched averaging windows; soft coefficient prior is not conservation or global model monotonicity.',
        repeatedly_used_historical_folds=True,outer_test_read=False,old_internal_validation_read=False)
    dump(OUT/'protocol_before_training.json',protocol)
    source_paths=[ATTACHMENT,REGISTRY,ROOT/'run_input_quality_trial_20261020.py',ROOT/'audit_pipeline_bugs_20261020.py',ROOT/'oof_spatial_meta_models_20261019.py',ROOT/'pm25_evaluation.py',OLD/'all_daily_predictions.csv']
    frames=[];changes=[]
    for city in CITIES:
        path=PREFIX/f'{city}.csv';source_paths.append(path);f=csv(path);assert f.Date.max()==CAP
        frames.append(f)
    original=rebuild(frames);fixed=[f.copy() for f in frames]
    for city,f in zip(CITIES,fixed):
        for name in ['PM25','MDA8','RH']:
            values=f[name].clip(0,100 if name=='RH' else None)
            for i in np.flatnonzero(values.to_numpy()!=f[name].to_numpy()):changes.append(dict(city=city,date=f.Date.iloc[i],column=name,before=f[name].iloc[i],after=values.iloc[i]))
            f[name]=values
    a=rebuild(fixed);a['y']=original['y'].copy();a['old_base']=np.maximum(original['base'],0);a['lag']=original['X'][:,:,20]
    registry=csv(REGISTRY);a['coverage']=np.column_stack([registry[registry.city.eq(city)].set_index('date').loc[a['dates'],'archive_valid_hours'].to_numpy(int) for city in CITIES])
    a['quality']=np.where(a['coverage']<20,.25,1.)
    a['X']=a['X'] # semantic inputs rebuilt; raw CS/aux labels explicitly preserved
    np.savez_compressed(OUT/'training_features.npz',**a)
    pd.DataFrame(changes).to_csv(OUT/'physical_input_changes.csv',index=False)
    jobs=[]
    for fold,start,end in FOLDS:
        cut=str(np.datetime64(start)-np.timedelta64(8,'D'));tr=np.flatnonzero(a['dates']<=cut);ev=np.flatnonzero((a['dates']>=start)&(a['dates']<=end))
        rows=(tr[:,None]*3+np.arange(3)).ravel();rows=rows[a['y'].ravel()[rows]>=0]
        np.savez_compressed(OUT/f'split_{fold}.npz',train_days=tr,train_rows=rows,evaluation_days=ev)
        for seed in SEEDS:
            for role in ['L56_local','R59_shared_residual']:
                folder=old_folder(seed,fold,role)
                source_paths.extend([folder/n for n in ['fit_arrays.npz','model.cbm','model.json','predictions.csv']])
            for branch in ['B','Q']:jobs.append(dict(seed=seed,fold=fold,branch=branch))
    dump(OUT/'source_hashes.json',{str(p.resolve()):sha(p) for p in source_paths})
    dump(OUT/'prepared.json',dict(completed=True,potential_tree_jobs=len(jobs),input_changes=changes,source_identity_verified=True,
        unchanged_targets=True,shape=a['X'].shape,planned_meta_fits=54,maximum_numeric_date=max(a['dates'])))
    dump(OUT/'jobs.json',jobs)

def worker(job):
    seed=job['seed'];fold=job['fold'];branch=job['branch'];folder=OUT/f'experts/seed_{seed}/fold_{fold}/{branch}'
    folder.mkdir(parents=True,exist_ok=False);a=arrays();sp=bank(OUT/f'split_{fold}.npz');rows=sp['train_rows'];vi=sp['evaluation_days']
    X=a['X'].reshape(-1,65)[rows,:59];y=a['y'].ravel()[rows]-a['base'].ravel()[rows]
    weight=a['quality'].ravel()[rows].copy() if branch=='Q' else np.ones(len(y));weight/=weight.mean()
    prior=bank(old_folder(seed,fold,'R59_shared_residual')/'fit_arrays.npz')
    # Explicit slice reconstruction differs from rolling only at rounding scale.
    # Reuse requires bitwise identity; no approximate reuse of fitted inputs.
    reused=all(np.array_equal(v,prior[k]) for k,v in [('X',X),('y',y),('weight',weight)])
    np.savez_compressed(folder/'fit_arrays.npz',X=X,y=y,weight=weight,row_ids=rows)
    params=js(OUT/'protocol_before_training.json')['parameters'];params['random_seed']=seed
    model=CatBoostRegressor(**params);beg=time.perf_counter()
    if reused:model.load_model(str(old_folder(seed,fold,'R59_shared_residual')/'model.cbm'))
    else:model.fit(X,y,sample_weight=weight)
    model.save_model(str(folder/'model.cbm'));model.save_model(str(folder/'model.json'),format='json')
    raw=model.predict(a['X'][vi,0,:59])+a['base'][vi,0];pred=np.maximum(raw,0)
    pd.DataFrame(dict(date=a['dates'][vi],predicted_pm25=pred,unclipped_prediction=raw)).to_csv(folder/'predictions_NO_LABELS.csv',index=False)
    receipt=dict(**job,completed=True,reused=reused,new_tree_fits=int(not reused),seconds=time.perf_counter()-beg,train_rows=len(rows),
        train_max_date=str(max(a['dates'][rows//3])),prediction_start=str(a['dates'][vi[0]]),prediction_end=str(a['dates'][vi[-1]]),
        low_coverage_training_rows=int((a['coverage'].ravel()[rows]<20).sum()),weight_sum=float(weight.sum()),
        original_targets_unchanged=True,evaluation_supplied_to_fit=False,early_stopping=False,tree_count=model.tree_count_)
    dump(folder/'fit_receipt.json',receipt);return receipt

def train():
    receipts=[]
    with ProcessPoolExecutor(max_workers=6) as pool:
        futures=[pool.submit(worker,j) for j in js(OUT/'jobs.json')]
        for fut in as_completed(futures):
            receipt=fut.result();receipts.append(receipt);print(json.dumps(receipt),flush=True)
            dump(OUT/'training_progress.json',dict(completed_jobs=len(receipts),total_jobs=len(futures),receipts=receipts))
    dump(OUT/'training_complete.json',dict(completed=True,jobs=len(receipts),new_tree_fits=sum(r['new_tree_fits'] for r in receipts),receipts=receipts))

def calibrate():
    a=arrays();daily=[];fits=[]
    old=csv(OLD/'all_daily_predictions.csv');old['fold']=old.fold.astype(str)
    for source,arm in [('C_oof_simplex','old_C'),('A_oof_additive','old_A'),('P_oof_softphysics','old_P')]:
        part=old[old.arm.eq(source)][['date','seed','fold','observed_pm25','predicted_pm25']].copy();part['arm']=arm;daily.append(part)
    for seed in SEEDS:
        for branch in ['B','Q']:
            blocks=[]
            for fold,start,end in FOLDS:
                vi=bank(OUT/f'split_{fold}.npz')['evaluation_days']
                d=csv(old_folder(seed,fold,'L56_local')/'predictions.csv');r=csv(OUT/f'experts/seed_{seed}/fold_{fold}/{branch}/predictions_NO_LABELS.csv')
                assert d.date.tolist()==r.date.tolist()==a['dates'][vi].tolist()
                block=pd.DataFrame(dict(date=a['dates'][vi],origin=fold,expert_train_end=str(np.datetime64(start)-np.timedelta64(8,'D')),
                    y=a['y'][vi,0],pD=d.predicted_pm25.to_numpy(),pR=r.predicted_pm25.to_numpy(),base=a['old_base'][vi,0],quality=a['quality'][vi,0]))
                for j in range(3):block[f'chem{j}']=a['X'][vi,0,62+j]
                blocks.append(block)
            annual=pd.concat(blocks,ignore_index=True)
            for fold,start,end in FOLDS[1:]:
                cut=str(np.datetime64(start)-np.timedelta64(8,'D'));tr=annual[annual.date.le(cut)].copy();ev=annual[annual.origin.eq(fold)].copy()
                assert ((pd.to_datetime(tr.date)-pd.to_datetime(tr.expert_train_end)).dt.days>=8).all()
                chemistry=tr[['chem0','chem1','chem2']].to_numpy();stats=meta.statistics(chemistry,tr.y,tr.base)
                q=(tr.y.to_numpy()-tr.base.to_numpy())/float(stats['s']);w=tr.quality.to_numpy() if branch=='Q' else np.ones(len(tr));w=w/w.mean()
                for kind in ['C','A','P']:
                    folder=OUT/f'heads/seed_{seed}/fold_{fold}/{branch}_{kind}';folder.mkdir(parents=True,exist_ok=False)
                    H=meta.design(tr.pD,tr.pR,tr.base,chemistry,stats,kind);hw=H*np.sqrt(w[:,None]);qw=q*np.sqrt(w)
                    solved=meta.solve(hw,qw,kind);model=dict(kind=np.array(kind),theta=solved['theta'],**stats)
                    np.savez_compressed(folder/'model.npz',**model)
                    np.savez_compressed(folder/'fit_arrays.npz',H=H,q=q,weights=w,dates=tr.date.to_numpy(str),expert_train_end=tr.expert_train_end.to_numpy(str))
                    tr.to_csv(folder/'training_OOF_rows.csv',index=False)
                    ex=ev[['chem0','chem1','chem2']].to_numpy();pred=meta.predict(ev.pD,ev.pR,ev.base,ex,model)
                    np.savez_compressed(folder/'evaluation_NO_LABELS.npz',dates=ev.date.to_numpy(str),pD=ev.pD.to_numpy(),pR=ev.pR.to_numpy(),base=ev.base.to_numpy(),chemistry=ex)
                    rec=dict(seed=seed,fold=fold,branch=branch,kind=kind,train_rows=len(tr),train_max_date=tr.date.max(),
                        KKT_Linf=solved['KKT_Linf'],KKT_limit=solved['KKT_limit'],objective=solved['objective'],weighted=branch=='Q')
                    dump(folder/'fit_receipt.json',rec);fits.append(rec)
                    daily.append(pd.DataFrame(dict(date=ev.date.to_numpy(),seed=seed,fold=fold,arm=branch+'_'+kind,
                        observed_pm25=ev.y.to_numpy(),predicted_pm25=pred)))
    pd.concat(daily,ignore_index=True).to_csv(OUT/'all_daily_predictions.csv',index=False)
    dump(OUT/'meta_complete.json',dict(completed=True,fits=len(fits),receipts=fits))

def collect():
    df=csv(OUT/'all_daily_predictions.csv');df['fold']=df.fold.astype(str);assert df.date.max()==CAP
    mm=[];ee=[];pooled=[];peaks=[]
    for (seed,arm,fold),f in df.groupby(['seed','arm','fold']):
        f=f.sort_values('date');m,e=scores(f.date,f.observed_pm25,f.predicted_pm25,reference_kind='provided_final_table_unknown',day_window='unknown')
        keys=dict(seed=int(seed),arm=arm,fold=fold);mm.append(dict(**keys,**m));ee.extend(dict(**keys,**r) for r in e)
        peaks.append(dict(**keys,date=m['peak_date'],reference=m['peak_observed'],prediction=m['peak_prediction'],annual_max_date=m['maximum_prediction_date'],highest_event_matched=m['highest_event_matched'],highest_event_offset_days=m['highest_event_offset_days']))
    for (seed,arm),f in df.groupby(['seed','arm']):
        y=f.observed_pm25.to_numpy();err=f.predicted_pm25.to_numpy()-y
        rows=[r for r in mm if r['seed']==seed and r['arm']==arm]
        row=dict(seed=int(seed),arm=arm,n=len(f),rmse_all=float(np.sqrt(np.mean(err**2))),rmse_high=float(np.sqrt(np.mean(err[y>75]**2))),rmse_clean=float(np.sqrt(np.mean(err[y<=75]**2))))
        for k in ['n_missed_events','n_false_predicted_events','matched_peak_time_absolute_error_sum','n_matched_events']:row[k]=sum(r[k] for r in rows)
        row['matched_peak_time_mae']=row['matched_peak_time_absolute_error_sum']/row['n_matched_events'] if row['n_matched_events'] else None
        pooled.append(row)
    metrics=pd.DataFrame(mm);events=pd.DataFrame(ee);pool=pd.DataFrame(pooled)
    metrics.to_csv(OUT/'fold_metrics.csv',index=False);events.to_csv(OUT/'event_metrics.csv',index=False);pool.to_csv(OUT/'pooled_metrics.csv',index=False)
    pd.DataFrame(peaks).to_csv(OUT/'highest_peaks_all_seeds.csv',index=False)
    means=pool.groupby('arm').mean(numeric_only=True).drop(columns='seed');means.to_csv(OUT/'three_seed_means.csv')
    gates=[]
    for arm in ['B_C','B_A','B_P','Q_C','Q_A','Q_P']:
        for seed in SEEDS:
            c=pool[(pool.seed==seed)&(pool.arm=='old_C')].iloc[0];p=pool[(pool.seed==seed)&(pool.arm==arm)].iloc[0]
            checks={k:bool(p[k]<=c[k]+1e-10) for k in ['rmse_all','rmse_clean','n_missed_events','n_false_predicted_events','matched_peak_time_absolute_error_sum']}
            checks['rmse_high']=bool(p.rmse_high<c.rmse_high-1e-10)
            peakrows=[r for r in peaks if r['seed']==seed and r['arm']==arm]
            aligned=all(r['highest_event_matched'] and r['highest_event_offset_days']==0 and r['annual_max_date']==r['date'] for r in peakrows)
            gates.append(dict(arm=arm,seed=seed,checks=checks,passed=all(checks.values()),all_highest_peaks_aligned=aligned))
    decision=dict(primary='Q_P',primary_passed_all_three=all(r['passed'] for r in gates if r['arm']=='Q_P'),gates=gates,
        isolated_peak_solved=False,note='Peak repair must be judged from all seeds, amplitudes, missed/false events, not pooled RMSE alone')
    dump(OUT/'screening_decision.json',decision)
    for p,h in js(OUT/'source_hashes.json').items():assert sha(p)==h,p
    print(means.to_string(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','train','calibrate','collect']);args=p.parse_args()
    globals()[args.action]()
