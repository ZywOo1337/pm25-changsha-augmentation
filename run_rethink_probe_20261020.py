"""Frozen chronological identifiability probe and bounded-pair repair.

No new GAN samples, no held-out dates after 2021-02-21, no new expert fit.
Classifier is a diagnostic, never an oracle routing input to concentration.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json, shutil
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, log_loss
import context_pair_meta_models_20261019 as meta
import run_oof_spatial_correction_20261019 as old
import run_peak_timing_priority_20261018 as scoring

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/rethink_identifiability_20261020'
SRC=ROOT/'outputs/context_pair_correction_20261019_repaired'
BANK=ROOT/'outputs/chemistry_spatial_pilot_20261019/training_features.npz'
SEEDS=[42,2026,3407]
FOLDS=old.FOLDS
PARAMS=dict(iterations=400,depth=4,learning_rate=.03,l2_leaf_reg=5.,
    loss_function='MultiClass',boosting_type='Ordered',thread_count=4,
    allow_writing_files=False,use_best_model=False,verbose=False)
ARMS={'BK_bounded_pair':'K_pair_context','BKP_bounded_pair_soft':'KP_pair_context_soft'}
PRIMARY='BKP_bounded_pair_soft'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,x): Path(p).write_text(json.dumps(meta.jsonable(x),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def bank(p):
    with np.load(p,allow_pickle=False) as a: return {k:a[k].copy() for k in a.files}
def frame(p): return pd.read_csv(p,float_precision='round_trip')
def cat(r): return np.where(r < -25,0,np.where(r > 25,2,1))
def check_sources():
    for p,h in read(OUT/'source_hashes.json').items(): assert sha(p)==h,p
def views(x):
    # Never concatenate an entire peer tensor: its N*_same_day contains target PM.
    basic=x[:,0,list(range(56))+[59,60,61]]
    peers=np.concatenate([np.c_[x[:,c,:20],x[:,c,26:46]] for c in [1,2]],axis=1)
    return dict(current59=basic,peer_environment139=np.c_[basic,peers])

def prepare():
    assert not OUT.exists(), 'Unique directory required'
    assert read(SRC/'report/交付核验.json')['verified']
    OUT.mkdir(parents=True)
    dump(OUT/'protocol_before_training.json',dict(time=datetime.now(timezone.utc).isoformat(),
        task='Same-day concentration estimation',cap='2021-02-21',folds=FOLDS,seeds=SEEDS,
        exploratory='Previously inspected historical folds; not blind evaluation.',
        probe=dict(target='r=CS PM minus raw mean(XT,ZZ current PM); classes <-25, [-25,25], >25',
          features='current59 information-equivalent canonical view; add 2 peers own ENV20 and own changeENV20 only ->139',
          hypothesis='Lost individual peer environmental signals may identify local residual excursions.',
          natural_priors=True,no_class_weights=True,no_augmentation=True,catboost=PARAMS,
          logistic=dict(C=.1,solver='lbfgs',max_iter=3000,tol=1e-8,training_standardization=True),
          fits='18 CatBoost (2views*3folds*3seeds), 6 deterministic logistic fits (not triplicated)',
          metrics='Multiclass logloss/Brier; positive and negative one-v-rest AP/Brier; fixed p>=.1 and p>=.5 precision/recall/FP; per fold and pooled.',
          gate='Primary CB peer139 each seed: positive AP >2*pooled prevalence; Brier_positive and logloss <= training-prior predictor; positive recall at .1>=.5 and FPR<=.02; positive AP>fold prevalence in >=2folds. No threshold tuning.',
          downstream='Only if all seeds pass may a subsequent separately frozen specialist round be considered. No concentration labels used to route.'),
        repair=dict(primary=PRIMARY,arms=ARMS,problems=18,
          transformation='z=(kappa-ownOOFmean)/ownOOFstd; u=z/sqrt(1+z*z); standardize u on same legal OOF rows; replace only last3 of original H13',
          hypothesis='Bounded pairing removes unlimited pair extrapolation; it need not restore unseen local peaks.',
          solver='Exact existing objective/ridge/soft sign eta/simplex; one SLSQP call per fit, existing acceptance.',
          gate='Unchanged 9 vs L56, 5 vs B0, 5 vs C per seed; all9 highest process timing+annual maximum dates. No automatic adoption.',
          note='Only the pair contribution is bounded. Other context terms are unchanged; no global physics guarantee.'),
        provenance='0 GAN fits, no synthetic rows. Prior GAN artifacts preserved; final-table CTGAN fit scope/cell provenance unknown. RI=NO2+MDA8 proxy. Soft slopes not patent covariance loss.'))
    sources=[BANK,Path(__file__),ROOT/'context_pair_meta_models_20261019.py',ROOT/'run_oof_spatial_correction_20261019.py',ROOT/'run_peak_timing_priority_20261018.py']
    sources += [p for p in SRC.rglob('*') if p.is_file()]
    dump(OUT/'source_hashes.json',{str(p.resolve()):sha(p) for p in sources})
    a=bank(BANK); dates=a['dates']; assert dates[-1]=='2021-02-21'
    vv=views(a['X']); assert vv['current59'].shape==(2178,59) and vv['peer_environment139'].shape==(2178,139)
    # Direct target-PM-bearing peer columns are deliberately excluded.
    altered=a['X'].copy(); altered[:,1:,54:56]+=99999
    for k in vv: np.testing.assert_array_equal(vv[k],views(altered)[k])
    np.testing.assert_array_equal(a['X'][:,0,54:56].mean(axis=1),a['base'][:,0])
    for fold,start,end in FOLDS:
        ti=np.flatnonzero(dates<=str(np.datetime64(start)-np.timedelta64(8,'D')))
        vi=np.flatnonzero((dates>=start)&(dates<=end))
        folder=OUT/f'probe_inputs/{fold}';folder.mkdir(parents=True)
        target=cat(a['y'][ti,0]-a['base'][ti,0])
        np.savez_compressed(folder/'train.npz',dates=dates[ti],target=target,**{k:v[ti] for k,v in vv.items()})
        np.savez_compressed(folder/'evaluation_NO_LABELS.npz',dates=dates[vi],**{k:v[vi] for k,v in vv.items()})
        for seed in SEEDS:
            source=SRC/f'inputs/seed_{seed}/fold_{fold}'
            tr=bank(source/'fit_arrays.npz');ev=bank(source/'evaluation_inputs_NO_LABELS.npz')
            z=(tr['kappa']-tr['kappa_mean'])/tr['kappa_scale'];u=z/np.sqrt(1+z*z)
            center=u.mean(axis=0);scale=u.std(axis=0); assert (scale>0).all()
            ze=(ev['kappa']-tr['kappa_mean'])/tr['kappa_scale'];ue=ze/np.sqrt(1+ze*ze)
            ht=tr['H_K_pair_context'].copy();he=ev['H_K_pair_context'].copy()
            ht[:,-3:]=(u-center)/scale;he[:,-3:]=(ue-center)/scale
            dest=OUT/f'repair_inputs/seed_{seed}/fold_{fold}';dest.mkdir(parents=True)
            np.savez_compressed(dest/'train.npz',H=ht,q=tr['q'],s=tr['s'],base=tr['base'],dates=tr['dates'],
                center=center,scale=scale,kappa_mean=tr['kappa_mean'],kappa_scale=tr['kappa_scale'])
            np.savez_compressed(dest/'evaluation_NO_LABELS.npz',H=he,base=ev['base'],dates=ev['dates'])
    shutil.copyfile(__file__,OUT/Path(__file__).name)
    dump(OUT/'input_hashes.json',{str(p.resolve()):sha(p) for stem in ['probe_inputs','repair_inputs'] for p in (OUT/stem).rglob('*.npz')})
    dump(OUT/'prepared.json',dict(complete=True,new_fits=0,target_PM_peer_column_mutation_passed=True))
    check_sources()

def fit():
    check_sources(); assert not (OUT/'fit_started.json').exists(), 'No silent retries'
    dump(OUT/'fit_started.json',dict(time=datetime.now(timezone.utc).isoformat()))
    for p,h in read(OUT/'input_hashes.json').items(): assert sha(p)==h
    inventory=[]
    for fold,_,_ in FOLDS:
        tr=bank(OUT/f'probe_inputs/{fold}/train.npz');ev=bank(OUT/f'probe_inputs/{fold}/evaluation_NO_LABELS.npz')
        prior=np.bincount(tr['target'],minlength=3)/len(tr['target'])
        assert (prior>0).all()
        for view in ['current59','peer_environment139']:
            for seed in [0]+SEEDS:
                learner='logistic' if seed==0 else 'catboost'
                dest=OUT/f'probe_fits/{fold}/{view}/{learner}_{seed}';dest.mkdir(parents=True)
                if seed==0:
                    scaler=StandardScaler().fit(tr[view]);xt=scaler.transform(tr[view]);xe=scaler.transform(ev[view])
                    model=LogisticRegression(C=.1,max_iter=3000,tol=1e-8,solver='lbfgs').fit(xt,tr['target'])
                    assert max(model.n_iter_)<3000
                    prob=model.predict_proba(xe)
                    np.savez_compressed(dest/'model.npz',coef=model.coef_,intercept=model.intercept_,mean=scaler.mean_,scale=scaler.scale_,classes=model.classes_)
                else:
                    model=CatBoostClassifier(**PARAMS,random_seed=seed).fit(tr[view],tr['target'])
                    prob=model.predict_proba(ev[view]);model.save_model(str(dest/'model.cbm'))
                assert list(model.classes_)==[0,1,2] and np.isfinite(prob).all()
                pd.DataFrame(dict(date=ev['dates'],p_negative=prob[:,0],p_middle=prob[:,1],p_positive=prob[:,2],
                    prior_negative=prior[0],prior_middle=prior[1],prior_positive=prior[2])).to_csv(dest/'predictions_NO_LABELS.csv',index=False)
                rec=dict(kind='probe',fold=fold,view=view,learner=learner,seed=seed,n_train=len(tr['target']),class_counts=np.bincount(tr['target'],minlength=3),path=str(dest.resolve()))
                dump(dest/'fit_receipt.json',rec);inventory.append(rec)
                print(f'Completed classifier {fold} {view} {learner} {seed}',flush=True)
        for seed in SEEDS:
            inp=OUT/f'repair_inputs/seed_{seed}/fold_{fold}';trr=bank(inp/'train.npz');eve=bank(inp/'evaluation_NO_LABELS.npz')
            for arm,kind in ARMS.items():
                dest=OUT/f'repair_fits/seed_{seed}/fold_{fold}/{arm}';dest.mkdir(parents=True)
                result=meta.solve(trr['H'],trr['q'],kind);dump(dest/'fit_receipt.json',result)
                assert result['accepted'],str(dest)
                np.savez_compressed(dest/'model.npz',theta=result['theta'],s=trr['s'])
                raw=eve['base']+float(trr['s'])*(eve['H']@result['theta'])
                pd.DataFrame(dict(date=eve['dates'],predicted_pm25=np.maximum(raw,0),unclipped_prediction=raw)).to_csv(dest/'predictions_NO_LABELS.csv',index=False)
                inventory.append(dict(kind='repair',fold=fold,seed=seed,arm=arm,path=str(dest.resolve())))
                print(f'Completed repair {fold} {seed} {arm}',flush=True)
    dump(OUT/'fit_inventory.json',inventory); assert len(inventory)==42
    check_sources();dump(OUT/'fit_complete.json',dict(complete=True,classifier_fits=24,concentration_meta_fits=18,GAN_fits=0,expert_refits=0))

def classifier_metrics(d):
    y=d.target.to_numpy(int);p=d[['p_negative','p_middle','p_positive']].to_numpy(float);prior=d[['prior_negative','prior_middle','prior_positive']].to_numpy(float)
    one=np.eye(3)[y]
    m=dict(n=len(y),logloss=log_loss(y,p,labels=[0,1,2]),prior_logloss=log_loss(y,prior,labels=[0,1,2]),
        brier_multiclass=float(np.mean(np.sum((p-one)**2,axis=1))),prior_brier_multiclass=float(np.mean(np.sum((prior-one)**2,axis=1))))
    for label,name in [(0,'negative'),(2,'positive')]:
        t=y==label;n=int(t.sum());m[name+'_n']=n;m[name+'_prevalence']=float(t.mean())
        m[name+'_AP']=average_precision_score(t,p[:,label]) if n else np.nan
        m[name+'_brier']=float(np.mean((p[:,label]-t)**2));m[name+'_prior_brier']=float(np.mean((prior[:,label]-t)**2))
        for threshold in [.1,.5]:
            pred=p[:,label]>=threshold;tp=int((pred&t).sum());fp=int((pred&~t).sum());stem=f'{name}_t{threshold}'
            m.update({stem+'_tp':tp,stem+'_fp':fp,stem+'_recall':tp/n if n else np.nan,
                      stem+'_precision':tp/(tp+fp) if tp+fp else 0.,stem+'_fpr':fp/int((~t).sum())})
    return m

def collect():
    assert read(OUT/'fit_complete.json')['complete']; assert not (OUT/'complete.json').exists()
    a=bank(BANK); dates=a['dates']; oldd=frame(SRC/'all_daily_predictions.csv')
    oldm=frame(SRC/'fold_metrics.csv');olde=frame(SRC/'event_metrics.csv');oldp=frame(SRC/'pooled_metrics.csv')
    probe=[]
    for rec in read(OUT/'fit_inventory.json'):
        if rec['kind']!='probe':continue
        d=frame(Path(rec['path'])/'predictions_NO_LABELS.csv');ids=np.searchsorted(dates,d.date)
        np.testing.assert_array_equal(dates[ids],d.date)
        d['residual']=a['y'][ids,0]-a['base'][ids,0];d['target']=cat(d.residual)
        for k in ['fold','view','learner','seed']:d[k]=rec[k]
        probe.append(d)
    pr=pd.concat(probe,ignore_index=True);pr.to_csv(OUT/'probe_all_dates.csv',index=False)
    rows=[]
    for keys,d in pr.groupby(['view','learner','seed','fold']):rows.append(dict(zip(['view','learner','seed','fold'],keys),**classifier_metrics(d)))
    fm=pd.DataFrame(rows);fm.to_csv(OUT/'probe_fold_metrics.csv',index=False)
    rows=[]
    for keys,d in pr.groupby(['view','learner','seed']):rows.append(dict(zip(['view','learner','seed'],keys),**classifier_metrics(d)))
    pm=pd.DataFrame(rows);pm.to_csv(OUT/'probe_pooled_metrics.csv',index=False)
    pg=[]
    for seed in SEEDS:
        t=pm[(pm.view=='peer_environment139')&(pm.learner=='catboost')&(pm.seed==seed)].iloc[0]
        f=fm[(fm.view=='peer_environment139')&(fm.learner=='catboost')&(fm.seed==seed)]
        gates=dict(AP_gt_2base=t.positive_AP>2*t.positive_prevalence,brier_le_prior=t.positive_brier<=t.positive_prior_brier,
            logloss_le_prior=t.logloss<=t.prior_logloss,recall_ge_half=t['positive_t0.1_recall']>=.5,
            fpr_le_02=t['positive_t0.1_fpr']<=.02,AP_above_base_2folds=int((f.positive_AP>f.positive_prevalence).sum())>=2)
        pg.append(dict(seed=seed,criteria=gates,passed=all(gates.values())))
    dump(OUT/'probe_gate.json',dict(primary='catboost_peer_environment139',results=pg,pass_all=all(x['passed'] for x in pg),concentration_routing_used=False))
    newdaily=[];newmetrics=[];newevents=[]
    for seed in SEEDS:
        for fold,_,_ in FOLDS:
            ref=oldd[(oldd.seed==seed)&(oldd.fold==int(fold))&(oldd.arm=='C_oof_simplex')].copy()
            assert len(ref) in [365,366,358]
            for arm in ARMS:
                path=OUT/f'repair_fits/seed_{seed}/fold_{fold}/{arm}/predictions_NO_LABELS.csv';pred=frame(path)
                np.testing.assert_array_equal(ref.date,pred.date)
                d=ref[['date','observed_pm25','observed_lag1','b0','seed','fold']].copy()
                d['arm']=arm;d['predicted_pm25']=pred.predicted_pm25.to_numpy();d['unclipped_prediction']=pred.unclipped_prediction.to_numpy()
                m,e=scoring.scores(pd.to_datetime(d.date),d.observed_pm25.to_numpy(),d.observed_lag1.to_numpy(),d.predicted_pm25.to_numpy(),seed,arm,'fixed_bounded_pair')
                newmetrics.append(dict(seed=seed,fold=int(fold),arm=arm,**m));newevents.extend([dict(**row,fold=int(fold)) for row in e]);newdaily.append(d)
    dd=pd.concat(newdaily,ignore_index=True);mm=pd.DataFrame(newmetrics);ee=pd.DataFrame(newevents)
    pp=[]
    for (seed,arm),d in dd.groupby(['seed','arm']):
        mask=lambda f:(f.seed==seed)&(f.arm==arm)
        pp.append(dict(seed=seed,arm=arm,**old.pooled(d,ee[mask(ee)],mm[mask(mm)])))
    pp=pd.DataFrame(pp)
    for name,new,prev in [('all_daily_predictions.csv',dd,oldd),('fold_metrics.csv',mm,oldm),('event_metrics.csv',ee,olde),('pooled_metrics.csv',pp,oldp)]:
        pd.concat([prev,new],ignore_index=True).to_csv(OUT/name,index=False)
    pd.concat([oldp,pp]).groupby('arm',sort=False).mean(numeric_only=True).drop(columns='seed').to_csv(OUT/'three_seed_means.csv')
    # Preserve previous exact gate implementation, replacing only primary identifier in memory.
    import run_context_pair_correction_20261019_repaired as gate_module
    gate_module.PRIMARY=PRIMARY
    gate=gate_module.decision(pd.concat([oldm,mm]),pd.concat([oldp,pp]),frame(SRC/'B0_pooled_one_predictor.csv').iloc[0])
    dump(OUT/'screening_decision.json',gate)
    check_sources()
    dump(OUT/'complete.json',dict(completed=True,classifier_fits=24,concentration_meta_fits=18,new_GAN_fits=0,
        max_numeric_date='2021-02-21',adopted=False,problem_solved=False))
    print(pm[['view','learner','seed','positive_AP','positive_brier','positive_prior_brier','positive_t0.1_recall','positive_t0.1_fp']].to_string(index=False))
    print(pp[['seed','arm','rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events']].to_string(index=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','fit','collect']);args=parser.parse_args()
    globals()[args.action]()
