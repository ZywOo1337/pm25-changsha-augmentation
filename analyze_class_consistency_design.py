"""Train-only AP label and achievable margin audit before new training."""
from pathlib import Path
import hashlib
import run_experiment as ex
import optimize_experiment as opt
import full_environment_gan as joint
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OLD=ROOT/'outputs'/'capped_recon2_physics_20261013'
OUT=ROOT/'outputs'/'class_consistency_design_20261013'


def similarities(frame,selected,centers,info):
    x=(frame[selected].to_numpy(float)-np.array(info['feature_minimum']))/np.array(info['feature_span'])
    c=(centers[selected].to_numpy(float)-np.array(info['feature_minimum']))/np.array(info['feature_span'])
    x=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)
    c=c/np.maximum(np.linalg.norm(c,axis=1,keepdims=True),1e-8)
    return np.exp(-.5*((frame.PM25.to_numpy()[:,None]-centers.PM25.to_numpy())/info['sigma_y'])**2)*(x@c.T)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    data=pd.read_csv(ROOT/'data'/'supplied_data.csv',float_precision='round_trip')
    data['date']=pd.to_datetime(data.Date.astype(str),format='%Y%m%d')
    data=ex.engineer(data[data.date<=pd.Timestamp('2022-02-28')].sort_values('date').reset_index(drop=True))
    rows=[]; summaries=[]
    for name in ['main','historical_2020','historical_2021']:
        prep=opt.read_json(OLD/f'fold_{name}'/'fold_preprocessing.json')
        train=data[data.date<=pd.Timestamp(prep['train_end'])].reset_index(drop=True)
        inv=pd.read_csv(OLD/f'fold_{name}'/'eligible_training_clusters.csv')
        real=train.iloc[inv.endpoint_id.to_numpy(int)]
        labels=inv.cluster.to_numpy(int)
        centers=pd.read_csv(OLD/f'fold_{name}'/'cluster_centers.csv',float_precision='round_trip')
        scores=similarities(real,prep['selection']['selected'],centers,prep['clustering'])
        match=scores.argmax(1)==labels
        assigned=scores[np.arange(len(scores)),labels]
        other=scores.copy();other[np.arange(len(scores)),labels]=-np.inf
        margin=assigned-other.max(1)
        cscores=similarities(centers,prep['selection']['selected'],centers,prep['clustering'])
        cother=cscores.copy();np.fill_diagonal(cother,-np.inf)
        achievable=np.diag(cscores)-cother.max(1)
        adaptive=np.maximum(0,np.minimum(.01,.25*achievable))
        quota=np.array(opt.read_json(OLD/f'fold_{name}'/'quota_capped_inverse.json')['quotas'])
        for c in range(len(centers)):
            mask=labels==c
            rows.append(dict(fold=name,cluster=c,n_eligible=int(mask.sum()),quota=int(quota[c]),
                real_assigned_match_fraction=float(match[mask].mean()),
                real_margin_q10=float(np.quantile(margin[mask],.1)),real_margin_median=float(np.median(margin[mask])),
                center_achievable_margin=float(achievable[c]),adaptive_margin=float(adaptive[c]),
                real_pm_mean=float(real.PM25.to_numpy()[mask].mean()),real_pm_std=float(real.PM25.to_numpy()[mask].std())))
        summaries.append(dict(fold=name,n_eligible=len(real),real_assigned_match_fraction=float(match.mean()),
            real_margin_quantiles={str(q):float(np.quantile(margin,q)) for q in [0,.05,.1,.25,.5,.9,1.]},
            center_margin_minimum=float(achievable.min()),adaptive_margins=adaptive.tolist(),
            class_count=len(centers),class_moment_eligible=int((np.bincount(labels)>=10).sum()),
            scope='Only training endpoints/centers; no validation or test labels'))
    pd.DataFrame(rows).to_csv(OUT/'class_margins_train_only.csv',index=False)
    ex.dump_json(OUT/'class_design_audit.json',dict(completed=True,folds=summaries,
        source_sha256=hashlib.sha256((ROOT/'data'/'supplied_data.csv').read_bytes()).hexdigest(),
        proposed_adaptive_margin='min(.01,.25*center achievable gap), lower bounded0'))
    for s in summaries:
        print(s['fold'], 'real_match=',s['real_assigned_match_fraction'],'margin=',s['real_margin_quantiles'],
            'minimum_center_gap=',s['center_margin_minimum'],'eligible_classes=',s['class_moment_eligible'])


if __name__=='__main__':main()
