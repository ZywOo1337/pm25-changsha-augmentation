"""Mark missing-reference anchor timing as unscorable; no model or prediction edit."""
import json
import numpy as np
import pandas as pd
import run_forecast_recency_sensitivity_20261024 as r

p=r.OUT/'fixed_five_peaks.csv'
before=r.sha(p);f=pd.read_csv(p,float_precision='round_trip')
missing=f.reference_at_anchor.isna()
f.loc[missing,'window_max_offset_from_anchor_days']=np.nan
f['reference_anchor_available']=~missing
f.loc[missing,'window_definition']='fixed +/-5calendar days; reference missing, peak timing NOT SCORED'
f.to_csv(p,index=False)
r.dump(r.OUT/'missing_reference_reporting_fix.json',dict(file=str(p),before_sha256=before,after_sha256=r.sha(p),affected_rows=int(missing.sum()),action='Set missing-reference date offset toNA; retain windowmaxdate as diagnostic only; no numeric target/prediction edits',model_fits=0))
