"""Fixed new-information experiment; same original target, complete dates."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,hashlib,shutil,time
import numpy as np,pandas as pd
from catboost import CatBoostRegressor
import oof_spatial_meta_models_20261019 as meta
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'outputs/copollutant_information_20261020'
BANK=ROOT/'outputs/chemistry_spatial_pilot_20261019/training_features.npz'
LOCAL=ROOT/'outputs/local_residual_factorial_20261019';OLD=ROOT/'outputs/oof_spatial_correction_20261019'
CITIES=['长沙','湘潭','株洲'];TYPES=['CO','SO2','NO2','O3'];SEEDS=[42,2026,3407]
FOLDS=[('2018','2018-03-01','2019-02-28'),('2019','2019-03-01','2020-02-29'),('2020','2020-03-01','2021-02-21')]
INNER=[('2017','2017-03-01','2018-02-28')]+FOLDS
PRIMARY='E83_P_softphysics'
PARAMS=dict(iterations=1200,depth=6,learning_rate=.03,l2_leaf_reg=5.,loss_function='RMSE',boosting_type='Ordered',grow_policy='SymmetricTree',bootstrap_type='Bayesian',bagging_temperature=1.,random_strength=1.,leaf_estimation_iterations=1,border_count=254,rsm=1.,has_time=False,task_type='CPU',thread_count=4,allow_writing_files=False,use_best_model=False,verbose=False)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,v):Path(p).write_text(json.dumps(meta.jsonable(v),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def bank(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def csv(p):return pd.read_csv(p,float_precision='round_trip')
def protocol():
    assert not (OUT/'protocol_before_training.json').exists()
    dump(OUT/'protocol_before_training.json',dict(time=datetime.now(timezone.utc).isoformat(),primary=PRIMARY,seeds=SEEDS,folds=FOLDS,earlier_OOF=INNER[0],
      task='Same-day CS concentration estimation; identical original targets, all1089 evaluation dates retained',numeric_cap='2021-02-21',gap=7,
      hypothesis='Independent same-day co-pollutant information, omitted by original table, may explain local increments. Coverage-only control tests whether gain is merely missingness pattern.',
      source_rule='Whole2015-03-01..2021-02-21 prefix, source-labelled hours00..23,>=20 valid nonnegative hours. No posthoc06hour window, no future source records, no current ownPM/AQI/PM10.',
      arms=dict(L56_residual='9 cached exact prior local56 residual models; unchanged comparison',Q68_coverage='56 original features plus12 hourly-valid fractions only',
        E83_copollutants='same56+12 fractions+12 gas means(CO,SO2,NO2,O3 for3cities)+3RIactual(NO2daily+O3daily)',
        E83_A_calibrated='past-onlyOOF terminal additive calibration without physics',E83_P_softphysics='same calibration plus original eta.2 soft +NO2,-DI,+RI slope prior'),
      parameters=PARAMS,tree_fits=21,meta_fits=18,GAN_fits=0,new_synthetic_rows=0,
      interpolation='No temporal interpolation. Each fold gas medians from its own training prefix; below20h missing. Availability fraction from same-day independent source; original targets untouched.',
      OOF='3 extra2017 E83 models; past E83 OOF only for2018/19/20 calibration358/723/1089rows. Mean/scale and chemistry missing-value medians fit only own pastOOF.',
      chemistry='Raw covariance direction is not universal chemical law. Additive contrast features use archive dailyNO2/dailyO3 and original DI. RIactual improves statistic definition but archive date may differ from original target day window. Keep originalRI_proxy among baseline inputs.',
      calibration='Existing exact solver: D=E83 floored concentration,R=B0,alpha simplex; additive intercept+3standardized contrasts;ridge.01; P adds eta.2 soft sign. No new penalty tuning.',
      gates='Primary perseed original9 vs L56direct;5 no-worse safeguards vs B0/C;all9annualhighest peak cases correct. Additional E83 vsQ68 all/high RMSE no worse eachseed to attribute gain to concentration values. All failed variants retained.',
      limits='Previously explored historical folds; no blind claim. Unknown upstream CTGAN scope/cell provenance. OldGAN artifacts retained; new covariate feasibility study is not full patent reproduction.',
      stop='Single fixed input comparison; no threshold search, forecast shift, target replacement, outcome-based date removal or seed selection. If new information does not help, no automatic GAN rerun.',
      source='https://quotsoft.net/air/'))
def get_extra(dates):
    f=csv(OUT/'daily_copollutants.csv').set_index(['date','city','pollutant']);means=[];coverage=[]
    for city in CITIES:
        for typ in TYPES:
            z=f.xs((city,typ),level=('city','pollutant')).reindex(dates)
            means.append(z.daily_mean.to_numpy(float));coverage.append(z.valid_hours.to_numpy(float)/24)
    return np.stack(means,1),np.stack(coverage,1)
def prepare():
    assert not (OUT/'prepared.json').exists();assert read(OUT/'acquisition_complete.json')['requested']==2185
    a=bank(BANK);dates=a['dates'];assert dates[-1]=='2021-02-21'
    means,cov=get_extra(dates);assert means.shape==cov.shape==(2178,12)
    # Individual raw NO2 and O3 must both meet the fixed coverage rule.
    ri=means[:,[2,6,10]]+means[:,[3,7,11]]
    chem=np.c_[means[:,2]-means[:,[6,10]].mean(1),a['X'][:,0,63],ri[:,0]-ri[:,1:].mean(1)]
    np.savez_compressed(OUT/'extra_covariates.npz',dates=dates,means=means,coverage=cov,RIactual=ri,chem=chem)
    for fold,start,end in INNER:
        ti=np.flatnonzero(dates<=str(np.datetime64(start)-np.timedelta64(8,'D')));vi=np.flatnonzero((dates>=start)&(dates<=end))
        extra=np.c_[means,ri];med=np.nanmedian(extra[ti],axis=0);assert np.isfinite(med).all()
        fill=np.where(np.isnan(extra),med,extra);q=np.c_[a['X'][:,0,:56],cov];e=np.c_[q,fill]
        assert q.shape==(2178,68) and e.shape==(2178,83)
        p=OUT/f'inputs/{fold}';p.mkdir(parents=True)
        np.savez_compressed(p/'train.npz',Q=q[ti],E=e[ti],y=a['y'][ti,0],base=a['base'][ti,0],dates=dates[ti],medians=med,chem=chem[ti])
        np.savez_compressed(p/'evaluation_NO_LABELS.npz',Q=q[vi],E=e[vi],base=a['base'][vi,0],dates=dates[vi],chem=chem[vi])
    sources=[Path(__file__),BANK,ROOT/'oof_spatial_meta_models_20261019.py',OUT/'protocol_before_training.json',OUT/'daily_copollutants.csv',OUT/'download_manifest.json',LOCAL/'all_daily_predictions.csv',OLD/'all_daily_predictions.csv']
    dump(OUT/'source_hashes.json',{str(p.resolve()):sha(p) for p in sources})
    dump(OUT/'input_hashes.json',{str(p.resolve()):sha(p) for p in (OUT/'inputs').rglob('*.npz')})
    shutil.copyfile(__file__,OUT/Path(__file__).name)
    dump(OUT/'prepared.json',dict(fits=0,tree_fits_planned=21,meta_fits_planned=18,target_changes=0))
def check():
    for manifest in ['source_hashes.json','input_hashes.json']:
        for p,h in read(OUT/manifest).items():assert sha(p)==h,p
def fit(seed_filter=None):
    check()
    for fold,_,_ in INNER:
        tr=bank(OUT/f'inputs/{fold}/train.npz');ev=bank(OUT/f'inputs/{fold}/evaluation_NO_LABELS.npz')
        for seed in SEEDS:
            if seed_filter is not None and seed!=seed_filter:continue
            for arm in (['E'] if fold=='2017' else ['Q','E']):
                p=OUT/f'fits/{fold}/{seed}/{arm}'
                if (p/'receipt.json').exists():continue
                p.mkdir(parents=True,exist_ok=True);t=time.time();print('fit',fold,seed,arm,flush=True)
                model=CatBoostRegressor(**PARAMS,random_seed=seed);model.fit(tr[arm],tr['y']-tr['base'])
                pred=model.predict(ev[arm]);raw=ev['base']+pred
                pd.DataFrame(dict(date=ev['dates'],increment=pred,raw=raw,predicted_pm25=np.maximum(raw,0))).to_csv(p/'predictions_NO_LABELS.csv',index=False)
                model.save_model(str(p/'model.cbm'));model.save_model(str(p/'model.json'),format='json')
                dump(p/'receipt.json',dict(seed=seed,fold=fold,arm=arm,train_end=str(tr['dates'][-1]),n_train=len(tr['y']),trees=model.tree_count_,seconds=time.time()-t,parameters=model.get_all_params(),prediction_sha256=sha(p/'predictions_NO_LABELS.csv')))
                print('done',fold,seed,arm,round(time.time()-t,2),flush=True)
    if seed_filter is None:finish()
def finish():
    check();assert len(list((OUT/'fits').glob('*/*/*/receipt.json')))==21
    dump(OUT/'tree_complete.json',dict(fits=21,early_stopping=False))
def calibrate():
    check();assert read(OUT/'tree_complete.json')['fits']==21
    a=bank(BANK);ext=bank(OUT/'extra_covariates.npz');dates=a['dates']
    for seed in SEEDS:
        oof=pd.concat([csv(OUT/f'fits/{f}/{seed}/E/predictions_NO_LABELS.csv') for f,_,_ in INNER],ignore_index=True)
        for fold,start,end in FOLDS:
            sub=oof[oof.date<=str(np.datetime64(start)-np.timedelta64(8,'D'))];ii=np.searchsorted(dates,sub.date.to_numpy(str));vi=np.flatnonzero((dates>=start)&(dates<=end))
            assert len(ii)=={'2018':358,'2019':723,'2020':1089}[fold]
            b=np.maximum(a['base'][ii,0],0);be=np.maximum(a['base'][vi,0],0)
            c=ext['chem'][ii];ce=ext['chem'][vi];med=np.nanmedian(c,0);c=np.where(np.isnan(c),med,c);ce=np.where(np.isnan(ce),med,ce)
            stats=meta.statistics(c,a['y'][ii,0],b);q=(a['y'][ii,0]-b)/stats['s'];ep=csv(OUT/f'fits/{fold}/{seed}/E/predictions_NO_LABELS.csv').predicted_pm25.to_numpy()
            for kind in ['A','P']:
                p=OUT/f'meta/{fold}/{seed}/{kind}';assert not p.exists();p.mkdir(parents=True)
                h=meta.design(sub.predicted_pm25,b,b,c,stats,kind);he=meta.design(ep,be,be,ce,stats,kind)
                sol=meta.solve(h,q,kind);raw=be+float(stats['s'])*(he@sol['theta'])
                np.savez_compressed(p/'model.npz',kind=kind,**stats,theta=sol['theta'],chem_medians=med)
                np.savez_compressed(p/'fit_arrays.npz',H=h,q=q,dates=sub.date.to_numpy(str),chem=c,base=b)
                np.savez_compressed(p/'evaluation_NO_LABELS.npz',H=he,base=be,dates=dates[vi])
                dump(p/'solver.json',sol)
                pd.DataFrame(dict(date=dates[vi],raw=raw,predicted_pm25=np.maximum(raw,0))).to_csv(p/'predictions_NO_LABELS.csv',index=False)
    dump(OUT/'meta_complete.json',dict(fits=18))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['protocol','prepare','fit','finish','calibrate']);p.add_argument('--seed',type=int,choices=SEEDS);args=p.parse_args()
    if args.action=='fit':fit(args.seed)
    else:globals()[args.action]()
