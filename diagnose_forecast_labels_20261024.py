"""Training-only diagnosis of what same-history GAN augmentation changes."""
import json
import numpy as np
import pandas as pd
import forecast_repair_20261024 as d

def main():
    frame,_=d.prior.load();rows=[];details=[]
    for fold in d.prior.FOLDS:
        for seed in d.prior.SEEDS:
            for route in ['no_cov','phys']:
                bank=d.OLD/f'fold_{fold[0]}'/f'seed_{seed}'/route
                qa=json.loads((bank/'qualification.json').read_text(encoding='utf-8'))
                t=pd.read_csv(bank/'accepted_joint_targets.csv',float_precision='round_trip')
                t['real_pm25']=frame.PM25.iloc[t.calendar_id.to_numpy(int)].to_numpy()
                groups=t.groupby('calendar_id').agg(real=('real_pm25','first'),synthetic_mean=('PM25','mean'),count=('PM25','size'))
                groups['effective_target']=(groups.real+groups['count']*groups.synthetic_mean)/(1+groups['count'])
                groups['effective_change']=groups.effective_target-groups.real
                for scope,part in [('all',groups),('high',groups[groups.real>75]),('ordinary',groups[groups.real<=75])]:
                    rows.append(dict(fold=fold[0],seed=seed,route=route,qualified=qa['qualified'],scope=scope,
                        parents=len(part),admitted_parents=len(part) if qa['qualified'] else 0,
                        mean_original=part.real.mean(),mean_synthetic=part.synthetic_mean.mean(),
                        mean_effective_change=part.effective_change.mean(),fraction_effective_lower=(part.effective_change<0).mean(),
                        largest_downward_change=part.effective_change.min(),largest_upward_change=part.effective_change.max()))
                for idx,r in groups.iterrows():
                    details.append(dict(fold=fold[0],seed=seed,route=route,qualified=qa['qualified'],date=frame.Date.iloc[int(idx)],**r.to_dict()))
    pd.DataFrame(rows).to_csv(d.OUT/'GAN_label_effect_summary.csv',index=False)
    pd.DataFrame(details).to_csv(d.OUT/'GAN_label_effect_by_parent.csv',index=False)
    # The weighted duplicate objective differs from unique averaged targets by a constant.
    y=np.array([30.,120.]);parents=np.array([0,1,1]);syn=np.array([35.,80.,90.]);count=np.bincount(parents,minlength=2)
    w=1/(1+count);mean=(y+np.bincount(parents,weights=syn,minlength=2))/(1+count)
    constants=[]
    for p in [np.array([0.,0.]),np.array([50.,200.]),np.array([31.,110.])]:
        weighted=np.sum(w*(p-y)**2)+np.sum(w[parents]*(p[parents]-syn)**2)
        constants.append(float(weighted-np.sum((p-mean)**2)))
    np.testing.assert_allclose(constants,constants[0],rtol=0,atol=1e-10)
    (d.OUT/'label_smoothing_equivalence.json').write_text(json.dumps(dict(passed=True,constant_differences=constants,
        conclusion='For fixed history and squared loss, per-parent mass-preserving synthetic-label augmentation equals fitting mean labels plus a prediction-independent constant. Tree bin/row/min-leaf mechanics can still differ. It creates no new historical predictor support.'),indent=2),encoding='utf-8')
    print(pd.DataFrame(rows).query('qualified and scope=="high"').groupby('route')[['parents','mean_effective_change','fraction_effective_lower']].mean().to_string())

if __name__=='__main__':main()
