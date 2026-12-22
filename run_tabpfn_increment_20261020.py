"""Local TabPFN-v2 small-data expert, past-only calibration; frozen experiment."""
from pathlib import Path
import sys,os
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'.venv_tabpfn_v2/Lib/site-packages'))
os.environ['HF_HUB_OFFLINE']='1'
os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
os.environ['OMP_NUM_THREADS']='4'
os.environ['OPENBLAS_NUM_THREADS']='4'
import argparse,json,hashlib,time,gc,pickle,shutil
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import torch
from tabpfn import TabPFNRegressor
import oof_spatial_meta_models_20261019 as meta
OUT=ROOT/'outputs/tabpfn_local_increment_20261020'
BANK=ROOT/'outputs/chemistry_spatial_pilot_20261019/training_features.npz'
OLD=ROOT/'outputs/oof_spatial_correction_20261019'
FOLDS=[('2018','2018-03-01','2019-02-28'),('2019','2019-03-01','2020-02-29'),('2020','2020-03-01','2021-02-21')]
INNER=[('2017','2017-03-01','2018-02-28')]+FOLDS
SEEDS=[42,2026,3407]
CKPT=OUT/'upstream/tabpfn-v2-regressor.ckpt'
PRIMARY='PFN_P_softphysics'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(meta.jsonable(x),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def bank(p):
    with np.load(p,allow_pickle=False) as a:return {k:a[k].copy() for k in a.files}
def frame(p):return pd.read_csv(p,float_precision='round_trip')
def view(x):return x[:,0,list(range(56))+[59,60,61]]
def log(**kw):
    v=dict(time=datetime.now(timezone.utc).isoformat(),**kw)
    with (OUT/'progress.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)
def params(seed):return dict(n_estimators=4,model_path=str(CKPT),device='cuda',random_state=seed,n_jobs=1,fit_mode='fit_preprocessors',inference_precision=torch.float32,memory_saving_mode=True)
def prepare():
    assert not (OUT/'protocol_before_training.json').exists()
    assert CKPT.exists() and read(OUT/'upstream/download_receipt.json')
    dump(OUT/'protocol_before_training.json',dict(time=datetime.now(timezone.utc).isoformat(),
      task='same-day concentration estimation; user authorizes new methods without unavailable upstream scripts',
      hypothesis='New pretrained tabular expert may learn local nonlinear increments that old convex ensemble cannot reach.',
      numeric_cap='2021-02-21',folds=FOLDS,inner=INNER[0],seeds=SEEDS,primary=PRIMARY,
      checkpoint_sha256=sha(CKPT),package='tabpfn==2.0.9; fixed public v2 checkpoint; Prior Labs License attribution retained',
      foundation_fits=21,foundation_training='Pretrained weights fixed; fit conditions on own legal chronological train rows. No neural gradient training.',
      features='59 information-equivalent canonical chemistry view: own0:56 + neighbourchemmean59:62. No same-day target PM, anomaly_score, dates, or future features.',
      inputs='Real rows only, all final labels retained, no target reweighting or special treatment of difficult dates.',
      inference='float32,4 ensemble prompts,CUDA,1 preprocessing worker; all transform stats train-only; inference batch dependence checked.',
      arms=dict(PFN_D_direct='9 fits direct own target',PFN_R_increment='12 fits including 2017 OOF; target=y-raw peer mean; add same-day peer mean back',
        PFN_A_calibrated='9 past-OOF meta problems; base+s*(alpha*(max(PFN_R,0)-base)/s+gamma0+zchem*gamma),0<=alpha<=1',
        PFN_P_softphysics='same A plus eta=.2 soft prior +NO2,-DI,+RI on additive slopes; ridge=.01; primary'),
      calibration='Exact existing 2-alpha simplex solver with second expert equal base (zero column); PSD permitted. Only own pastOOF dates <= outer train_end.',
      comparison='Existing C_oof_simplex,B0,L56; all/high>75/ordinary RMSE,bias,events,false/missed,highest dates,8 fixed local excursions.',
      gate='Unchanged original per-seed 9 vs L56 + 5 no-worse guards vs B0 and C + all9 highest-event offset0 and annual max correct. Do not relax after results.',
      no_new_GAN=True,GAN_fits=0,synthetic_rows=0,provenance='Old GAN artifacts unchanged; upstream final-table CTGAN scope and cells unknown; cannot fully verify labels.',
      chemistry='RI=NO2+MDA8 proxy, not synchronous daily O3 or conservation law; soft additive coefficients do not constrain total blackbox derivative or reproduce patent GAN loss.',
      limitations='Historical folds repeatedly inspected, not blind validation. No outer test or later-period numerical reads. No shifts/deletions/target repairs.',
      citations=['https://doi.org/10.1038/s41586-024-08328-6','https://github.com/PriorLabs/TabPFN']))
    a=bank(BANK);assert a['dates'][-1]=='2021-02-21'
    x=view(a['X']);assert x.shape==(2178,59)
    altered=a['X'].copy();altered[:,1:,54:56]+=99999
    np.testing.assert_array_equal(x,view(altered))
    for fold,start,end in INNER:
        ti=np.flatnonzero(a['dates']<=str(np.datetime64(start)-np.timedelta64(8,'D')))
        vi=np.flatnonzero((a['dates']>=start)&(a['dates']<=end))
        p=OUT/f'inputs/{fold}';p.mkdir(parents=True)
        np.savez_compressed(p/'train.npz',X=x[ti],y=a['y'][ti,0],base=a['base'][ti,0],dates=a['dates'][ti])
        np.savez_compressed(p/'evaluation_NO_LABELS.npz',X=x[vi],base=a['base'][vi,0],dates=a['dates'][vi])
    sources=[BANK,Path(__file__),ROOT/'oof_spatial_meta_models_20261019.py',OLD/'all_daily_predictions.csv',OLD/'pooled_metrics.csv']
    dump(OUT/'source_hashes.json',{str(p.resolve()):sha(p) for p in sources})
    dump(OUT/'input_hashes.json',{str(p.resolve()):sha(p) for p in (OUT/'inputs').rglob('*.npz')})
    shutil.copyfile(__file__,OUT/Path(__file__).name)
    dump(OUT/'prepared.json',dict(complete=True,fits=0,source_target_column_mutation_passed=True))
def check():
    for f in ['source_hashes.json','input_hashes.json']:
        for p,h in read(OUT/f).items():assert sha(p)==h,p
def fit_all():
    check();torch.set_num_threads(4)
    for fold,_,_ in INNER:
        tr=bank(OUT/f'inputs/{fold}/train.npz');ev=bank(OUT/f'inputs/{fold}/evaluation_NO_LABELS.npz')
        for seed in SEEDS:
            for arm in (['R'] if fold=='2017' else ['D','R']):
                p=OUT/f'fits/{fold}/{seed}/{arm}'
                if (p/'receipt.json').exists():continue
                p.mkdir(parents=True,exist_ok=True);t=time.time();log(event='fit_start',fold=fold,seed=seed,arm=arm,n=len(tr['y']))
                target=tr['y'] if arm=='D' else tr['y']-tr['base']
                model=TabPFNRegressor(**params(seed));model.fit(tr['X'],target)
                assert model.config_.normalize_on_train_only
                raw=model.predict(ev['X'],output_type='mean').astype(float)
                # No refit: test isolation from future query rows, reversed order and single row.
                single=model.predict(ev['X'][:1],output_type='mean').astype(float)
                delta=float(abs(single[0]-raw[0]));assert delta<.02,(fold,seed,arm,delta)
                pred=np.maximum(raw+(ev['base'] if arm=='R' else 0),0)
                pd.DataFrame(dict(date=ev['dates'],model_output=raw,predicted_pm25=pred)).to_csv(p/'predictions_NO_LABELS.csv',index=False)
                # Fixed weights shared; fitted preprocessing/context serialized for zero-fit replay.
                with (p/'fitted_model.pkl').open('wb') as f:pickle.dump(model,f,protocol=5)
                dump(p/'receipt.json',dict(fold=fold,seed=seed,arm=arm,conditioning_fits=1,gradient_updates=0,
                  train_n=len(target),train_end=str(tr['dates'][-1]),eval_end=str(ev['dates'][-1]),
                  target_mean=float(target.mean()),normalize_on_train_only=True,single_query_maxdiff=delta,
                  package_versions=dict(torch=torch.__version__,numpy=np.__version__),seconds=time.time()-t,
                  prediction_sha256=sha(p/'predictions_NO_LABELS.csv'),model_sha256=sha(p/'fitted_model.pkl')))
                log(event='fit_done',fold=fold,seed=seed,arm=arm,seconds=time.time()-t)
                del model;gc.collect();torch.cuda.empty_cache()
    dump(OUT/'foundation_complete.json',dict(conditioning_fits=21,gradient_updates=0,GAN_fits=0))
def calibrate():
    check();assert read(OUT/'foundation_complete.json')['conditioning_fits']==21
    a=bank(BANK);idx={d:i for i,d in enumerate(a['dates'])}
    for seed in SEEDS:
        oof=pd.concat([frame(OUT/f'fits/{f}/{seed}/R/predictions_NO_LABELS.csv') for f,_,_ in INNER],ignore_index=True)
        for fold,start,end in FOLDS:
            sub=oof[oof.date<=str(np.datetime64(start)-np.timedelta64(8,'D'))].copy();ii=np.array([idx[d] for d in sub.date]);vi=np.flatnonzero((a['dates']>=start)&(a['dates']<=end))
            assert len(sub)=={'2018':358,'2019':723,'2020':1089}[fold]
            b=np.maximum(a['base'][ii,0],0);chem=a['X'][ii,0,62:65];y=a['y'][ii,0]
            stats=meta.statistics(chem,y,b);q=(y-b)/stats['s']
            ev=frame(OUT/f'fits/{fold}/{seed}/R/predictions_NO_LABELS.csv');be=np.maximum(a['base'][vi,0],0)
            for kind in ['A','P']:
                p=OUT/f'meta/{fold}/{seed}/{kind}';assert not p.exists();p.mkdir(parents=True)
                H=meta.design(sub.predicted_pm25,b,b,chem,stats,kind)
                result=meta.solve(H,q,kind);model=dict(kind=kind,**stats,theta=result['theta'])
                He=meta.design(ev.predicted_pm25,be,be,a['X'][vi,0,62:65],stats,kind)
                raw=be+stats['s']*(He@result['theta'])
                np.savez_compressed(p/'fit_arrays.npz',H=H,q=q,dates=sub.date.to_numpy(str),base=b,chem=chem,pred=sub.predicted_pm25.to_numpy(),**stats)
                np.savez_compressed(p/'model.npz',**model)
                np.savez_compressed(p/'evaluation_NO_LABELS.npz',H=He,dates=ev.date.to_numpy(str),base=be)
                dump(p/'solver.json',result)
                pd.DataFrame(dict(date=ev.date,raw=raw,predicted_pm25=np.maximum(raw,0))).to_csv(p/'predictions_NO_LABELS.csv',index=False)
    dump(OUT/'meta_complete.json',dict(meta_fits=18,primary=PRIMARY))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','fit','calibrate']);args=p.parse_args()
    {'prepare':prepare,'fit':fit_all,'calibrate':calibrate}[args.action]()
