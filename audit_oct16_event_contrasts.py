"""Conditional event contrasts, reusing the exact saved event draws; zero fits."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/optimization_review_20261016/event_audit'
OLD=ROOT/'outputs/literature_method_review_20261015/gan_event_audit'
SOURCES={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def track(p):
    p=Path(p).resolve();h=sha(p)
    assert str(p) not in SOURCES or SOURCES[str(p)]==h
    SOURCES[str(p)]=h;return p
def csv(p):return pd.read_csv(track(p),float_precision='round_trip')


def main():
    assert not OUT.exists();OUT.mkdir(parents=True)
    track(__file__)
    contrasts={'signed_guard':('guarded_density_20261016','density_guarded'),
               'natural_phase':('phase_weight_fall_20261016','density_natural_score'),
               'nonrise_process38':('phase_weight_fall_20261016','density_nonrise_mse_38')}
    (OUT/'protocol_before_audit.json').write_text(json.dumps(dict(new_fits=0,new_random_draws=0,
        contrasts=contrasts,reference='same-arm density_y_delta_q75',all27_contrasts_retained=True,
        statistic='mean over paired seed-slot RMSE differences; pool sampled event high-day SSE/count',
        uncertainty='fixed-model conditional event resampling on repeated exploratory validation; no p-values, not independent test'),indent=2),encoding='utf-8')
    rows=[];max_difference=0.
    with np.load(track(OLD/'bootstrap_event_index_draws.npz'),allow_pickle=False) as bank:
        for fold in ('main','historical_2020','historical_2021'):
            baseline=csv(ROOT/f'outputs/density_rise_20261015/fold_{fold}/seed_42/real_only/density_y_delta_q75/predictions.csv')
            y=baseline.observed_pm25.to_numpy(float);dates=baseline.date.to_numpy();high=np.flatnonzero(y>75)
            clusters=np.split(high,np.flatnonzero(np.diff(high)>7)+1);draws=bank[fold]
            assert draws.shape==(5000,len(clusters))
            counts=np.asarray([len(c) for c in clusters]);denominator=counts[draws].sum(axis=1)
            for arm in ('real_only','bootstrap','parent_epoch100'):
                for name,(directory,method) in contrasts.items():
                    errors=[]
                    for seed in (42,2026,3407):
                        ref=csv(ROOT/f'outputs/density_rise_20261015/fold_{fold}/seed_{seed}/{arm}/density_y_delta_q75/predictions.csv')
                        new=csv(ROOT/f'outputs/{directory}/fold_{fold}/seed_{seed}/{arm}/{method}/predictions.csv')
                        np.testing.assert_array_equal(ref.date,dates);np.testing.assert_array_equal(new.date,dates)
                        np.testing.assert_array_equal(ref.observed_pm25,y);np.testing.assert_array_equal(new.observed_pm25,y)
                        errors.append(np.stack([ref.predicted_pm25.to_numpy(float)-y,new.predicted_pm25.to_numpy(float)-y]))
                    errors=np.stack(errors);sse=np.stack([np.sum(errors[:,:,c]**2,axis=2) for c in clusters])
                    sampled=np.sqrt(sse[draws].sum(axis=1)/denominator[:,None,None])
                    difference=(sampled[:,:,1]-sampled[:,:,0]).mean(axis=1)
                    actual=np.sqrt(sse.sum(axis=0)/counts.sum());point=float((actual[:,1]-actual[:,0]).mean())
                    for i in range(50):
                        indices=np.concatenate([clusters[j] for j in draws[i]])
                        direct=np.sqrt(np.mean(errors[:,:,indices]**2,axis=2))
                        err=float(np.max(abs(direct-sampled[i])));max_difference=max(max_difference,err);assert err<1e-12
                    lo,hi=np.quantile(difference,[.025,.975],method='linear')
                    rows.append(dict(fold=fold,arm=arm,contrast=name,n_high=len(high),n_event_clusters=len(clusters),
                        difference_high_RMSE=point,conditional_95pct_lower=float(lo),conditional_95pct_upper=float(hi)))
    table=pd.DataFrame(rows);assert len(table)==27;table.to_csv(OUT/'all27_event_intervals.csv',index=False)
    assert all(sha(p)==h for p,h in SOURCES.items())
    (OUT/'integrity_audit.json').write_text(json.dumps(dict(verified=True,new_fits=0,new_random_draws=0,
        rows=27,first50_direct_check_max_difference=max_difference,source_unchanged=True,source_sha256=SOURCES),
        ensure_ascii=False,indent=2),encoding='utf-8')
    print(table[(table.fold=='main')&(table.arm=='parent_epoch100')].to_string(index=False))


if __name__=='__main__':main()
