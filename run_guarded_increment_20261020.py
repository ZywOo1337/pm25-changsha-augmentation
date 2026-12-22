"""Past-only guarded update of the unchanged C model; all original labels retained."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,shutil
import numpy as np,pandas as pd
import guarded_increment_math_20261020 as math
ROOT=Path(__file__).resolve().parent;O=ROOT/'outputs/guarded_increment_20261020'
SRC=ROOT/'outputs/copollutant_information_20261020'
SEEDS=[42,2026,3407];ARMS=['S_symmetric','A_signed','P_signed_physics']
FOLDS=[('2018','2018-03-01','2019-02-28'),('2019','2019-03-01','2020-02-29'),('2020','2020-03-01','2021-02-21')]
def compatible(x):
    if isinstance(x,dict):return {k:compatible(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [compatible(v) for v in x]
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    return x
def dump(p,x):p.write_text(json.dumps(compatible(x),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def csv(p):return pd.read_csv(p,float_precision='round_trip')
def bank(p):
    with np.load(p,allow_pickle=False) as a:return {k:a[k].copy() for k in a.files}
def check():
    for name in ['source_hashes.json','input_hashes.json']:
        for p,h in read(O/name).items():assert sha(Path(p))==h,p
def features(C,E,available,kind):
    delta=np.where(available,E-C,0)
    return delta[:,None] if kind=='S_symmetric' else np.c_[np.maximum(delta,0),np.minimum(delta,0)]
def prepare():
    assert not O.exists();assert read(SRC/'audit_receipt.json')['verified'];O.mkdir()
    dump(O/'protocol_before_fitting.json',dict(time=datetime.now(timezone.utc).isoformat(),primary='P_signed_physics',seeds=SEEDS,folds=FOLDS,
        motivation='Protect good original estimates while using new pollution information only as a bounded correction. Original unguarded update increased ordinary error and false events.',
        literature='Cotter et al ICML2019 https://proceedings.mlr.press/v97/cotter19b.html motivates explicit predictive constraints; this small convex regressor is NOT a replication of their two-player classifier or a new algorithm claim.',
        prediction='C + theta_up*max(E-C,0) + theta_down*min(E-C,0), each theta in[0,1]. E and C unchanged. Zero update whenever any of12 gas means lacks20hours. No estimated-high concentration gate.',
        controls=ARMS,training='Squared error on earlier annual OOF only. No new base learner, no intercept or additive chemical extrapolation. S uses common theta; A uses separate up/down; P same plus fixed .2 covariance-sign penalty.',
        constraints='Past OOF all/ordinary(y<=75)/high(y>75) MSE no worse than C; past ordinary squared positive exceedance above75 no worse than C. Constraints are empirical; no guarantee on later dates or event FP counts.',
        physics='On available pastOOF rows, soft signs +cov(update,zNO2contrast), -cov(update,zDIcontrast), +cov(update,zRIdailycontrast). Same eta.2. Soft statistical prior on UPDATE ONLY, not causal law, full-output monotonicity, conservation or original GAN constraint replication.',
        chronology='2018 warmup remains EXACT C because earlier C OOF not available. 2019 learns358 OOF rows through2019-02-21. 2020 learns724 OOF rows through2020-02-22. 7day gap. No in-sample C predictions fabricated.',
        reporting='Report1089days including unchanged365warmup AND separate724 active-phase days. All three seeds; no choosing seed/year. Every event/annual maximum retained.',
        fits=18,warmup_no_fit_outputs=9,new_tree_fits=0,new_GAN_fits=0,new_synthetic_rows=0,target_changes=0,numeric_cap='2021-02-21',
        solver='One SLSQP solve per18 problems, start0, maxiter2000,ftol1e-12; audit primal and nonnegative dual KKT. No grid or penalty sweep.',
        progress_gate='On active724days, EVERY seed P: all/high RMSE strictly lower than C;ordinaryRMSE<=C;miss,false,weighted timing<=C. Require at least one positive learned coefficient. Also report same1089date gate.',
        complete_repair_gate='Progress gate plus all9 annual maxima and highest-event peak dates correct. No automatic adoption.',
        limits='Historical development years inspected repeatedly; upstream CTGAN target provenance unknown; RIoriginal=MDA8+NO2 remains proxy, newRI uses archived dailyO3+NO2. No later internal/outer evaluation.',
        stop='One fixed update family, no changing bounds,constraints or choosing favourable dates after evaluation. Keep failures.'))
    d=csv(SRC/'all_daily_predictions.csv');daily=csv(SRC/'daily_copollutants.csv')
    avail=daily.groupby('date').available.all();ex=bank(SRC/'extra_covariates.npz')
    for seed in SEEDS:
        c=d[(d.arm=='C_oof_simplex')&(d.seed==seed)].sort_values('date');e=d[(d.arm=='E83_copollutants')&(d.seed==seed)].sort_values('date')
        np.testing.assert_array_equal(c.date,e.date);dates=c.date.to_numpy(str);C=c.predicted_pm25.to_numpy();E=e.predicted_pm25.to_numpy();y=c.observed_pm25.to_numpy();av=c.date.map(avail).to_numpy(bool)
        chem=ex['chem'][np.searchsorted(ex['dates'],dates)]
        for fold,start,end in FOLDS:
            ti=np.flatnonzero(dates<=str(np.datetime64(start)-np.timedelta64(8,'D')));vi=np.flatnonzero((dates>=start)&(dates<=end))
            folder=O/f'inputs/{fold}/{seed}';folder.mkdir(parents=True)
            np.savez_compressed(folder/'evaluation_NO_LABELS.npz',date=dates[vi],C=C[vi],E=E[vi],available=av[vi],chem=chem[vi])
            assert len(ti)=={'2018':0,'2019':358,'2020':724}[fold]
            np.savez_compressed(folder/'train.npz',date=dates[ti],C=C[ti],E=E[ti],y=y[ti],available=av[ti],chem=chem[ti])
    sources=[Path(__file__),ROOT/'guarded_increment_math_20261020.py',SRC/'all_daily_predictions.csv',SRC/'extra_covariates.npz',SRC/'daily_copollutants.csv',SRC/'audit_receipt.json',O/'protocol_before_fitting.json']
    dump(O/'source_hashes.json',{str(p):sha(p) for p in sources});dump(O/'input_hashes.json',{str(p):sha(p) for p in (O/'inputs').rglob('*.npz')})
    for p in [Path(__file__),ROOT/'guarded_increment_math_20261020.py']:shutil.copyfile(p,O/p.name)
    dump(O/'prepared.json',dict(fits=0,immutable_inputs=True))
def fit():
    check();assert not (O/'fit_started.json').exists();dump(O/'fit_started.json',dict(time=datetime.now(timezone.utc).isoformat()))
    fits=0
    for fold,_,_ in FOLDS:
        for seed in SEEDS:
            tr=bank(O/f'inputs/{fold}/{seed}/train.npz');ev=bank(O/f'inputs/{fold}/{seed}/evaluation_NO_LABELS.npz')
            for arm in ARMS:
                out=O/f'fits/{fold}/{seed}/{arm}';out.mkdir(parents=True);Hraw=features(tr['C'],tr['E'],tr['available'],arm);Heraw=features(ev['C'],ev['E'],ev['available'],arm)
                if not len(tr['y']):
                    theta=np.zeros(Heraw.shape[1]);dump(out/'receipt.json',dict(warmup=True,fits=0,theta=theta,verified=True))
                else:
                    s=max(float(np.std(tr['y']-tr['C'])),1.);q=(tr['y']-tr['C'])/s;H=Hraw/s;high=tr['y']>75;good=tr['available']
                    chem=tr['chem'][good];assert np.isfinite(chem).all();mean=chem.mean(0);scale=chem.std(0);assert (scale>0).all()
                    z=(chem-mean)/scale;V=(z.T@H[good]/good.sum())*np.array([1,-1,1])[:,None]
                    eta=.2 if arm=='P_signed_physics' else 0
                    result=math.solve(H,q,V,tr['C'],s,high,eta);fits+=1;dump(out/'solver.json',result)
                    if not result['verified']:raise RuntimeError(f'Solver audit failed: {fold}/{seed}/{arm}: {result}')
                    theta=np.array(result['theta']);np.savez_compressed(out/'model.npz',theta=theta,s=s,chem_mean=mean,chem_scale=scale,V=V,eta=eta)
                    np.savez_compressed(out/'fit_arrays.npz',H=H,q=q,C=tr['C'],high=high,V=V,s=s,eta=eta,date=tr['date'])
                    dump(out/'receipt.json',dict(warmup=False,fits=1,n_train=len(q),train_end=tr['date'][-1],theta=theta,verified=True))
                pred=ev['C']+Heraw@theta
                assert (pred>=0).all();pd.DataFrame(dict(date=ev['date'],predicted_pm25=pred,correction=pred-ev['C'])).to_csv(out/'predictions_NO_LABELS.csv',index=False)
                print(fold,seed,arm,np.round(theta,6),flush=True)
    assert fits==18;check();dump(O/'fit_complete.json',dict(fits=fits,new_trees=0,new_GAN=0,warmup_outputs=9))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','fit']);globals()[p.parse_args().action]()
