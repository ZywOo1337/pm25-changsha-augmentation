"""Oracle envelope is a representation bound, never a usable prediction."""
from pathlib import Path
import hashlib,json
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/rethink_identifiability_20261020/convex_ceiling_diagnostic'
assert not OUT.exists();OUT.mkdir()
src=ROOT/'outputs/oof_spatial_correction_20261019/all_daily_predictions.csv'
digest=hashlib.sha256(src.read_bytes()).hexdigest()
(OUT/'protocol_before_diagnostic.json').write_text(json.dumps(dict(source=str(src),sha256=digest,new_fits=0,
    purpose='C is convex combination of floor0 base, direct and residual experts. Quantify its hard pointwise envelope on ALL dates and seeds.',
    oracle='Projection of true reference onto expert hull gives optimistic mathematical lower bound. Uses labels, never deployment or an achieved score.',
    strata=['all','PM>75','PM<=75','residual>25','residual<-25'],maximum_date='2021-02-21'),ensure_ascii=False,indent=2),encoding='utf-8')
d=pd.read_csv(src,float_precision='round_trip');d=d[d.arm.eq('C_oof_simplex')].copy();assert len(d)==3267 and d.date.max()=='2021-02-21'
v=d[['b0','pD','pR']].to_numpy();assert np.isfinite(v).all() and (v>=0).all()
d['hull_low']=v.min(1);d['hull_high']=v.max(1);d['reference_above_hull']=d.observed_pm25>d.hull_high
d['reference_below_hull']=d.observed_pm25<d.hull_low
assert ((d.predicted_pm25>=d.hull_low-1e-9)&(d.predicted_pm25<=d.hull_high+1e-9)).all()
d['oracle_distance_only']=np.maximum(d.hull_low-d.observed_pm25,0)+np.maximum(d.observed_pm25-d.hull_high,0)
d.to_csv(OUT/'all_dates_envelope_NOT_a_prediction.csv',index=False)
rows=[]
for seed,g in d.groupby('seed'):
    r=g.observed_pm25-g.b0
    for group,mask in [('all',np.ones(len(g),bool)),('high',g.observed_pm25>75),('ordinary',g.observed_pm25<=75),('positive_tail',r>25),('negative_tail',r<-25)]:
        z=g[mask];rows.append(dict(seed=seed,group=group,n=len(z),above_hull=int(z.reference_above_hull.sum()),below_hull=int(z.reference_below_hull.sum()),
            impossible_to_reach_reference=int((z.oracle_distance_only>0).sum()),optimistic_oracle_RMSE_lower_bound=float(np.sqrt(np.mean(z.oracle_distance_only**2))),
            actual_C_RMSE=float(np.sqrt(np.mean((z.predicted_pm25-z.observed_pm25)**2)))))
pd.DataFrame(rows).to_csv(OUT/'bounds_by_group.csv',index=False)
assert hashlib.sha256(src.read_bytes()).hexdigest()==digest
(OUT/'complete.json').write_text(json.dumps(dict(verified=True,new_fits=0,rows=len(d),diagnostic_only_not_predictor=True),indent=2),encoding='utf-8')
print(pd.DataFrame(rows).query("group=='positive_tail'").to_string(index=False))
print(d[d.date=='2019-09-21'][['seed','observed_pm25','predicted_pm25','hull_low','hull_high']].to_string(index=False))
