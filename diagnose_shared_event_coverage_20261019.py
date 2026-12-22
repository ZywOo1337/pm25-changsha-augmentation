"""Zero-fit explanation of fixed event-matching misses, without changing scores."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'outputs/shared_spatial_pilot_20261019'
OUT=ROOT/'diagnostics/shared_event_coverage_20261019'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def runs(m):
    return list(zip(np.flatnonzero(m&~np.r_[False,m[:-1]]),np.flatnonzero(m&~np.r_[m[1:],False])))


def main():
    assert not OUT.exists();OUT.mkdir(parents=True)
    files=[SRC/'all_daily_predictions.csv',SRC/'event_metrics.csv']
    source_hashes={str(p.resolve()):sha(p) for p in files}
    daily=pd.read_csv(files[0],float_precision='round_trip');events=pd.read_csv(files[1],float_precision='round_trip')
    assert daily.date.max()=='2021-02-21' and len(daily)==9801
    records=[]
    for (seed,fold,arm),df in daily.groupby(['seed','fold','arm'],sort=False):
        df=df.sort_values('date').reset_index(drop=True);y=df.observed_pm25.to_numpy();p=df.predicted_pm25.to_numpy()
        truth=runs(y>75);forecast=runs(p>75)
        group=events[events.seed.eq(seed)&events.fold.eq(fold)&events.arm.eq(arm)].sort_values('event_id')
        baseline=events[events.seed.eq(seed)&events.fold.eq(fold)&events.arm.eq('L56_local')].set_index('event_id')
        assert len(group)==len(truth)
        owners={int(r.predicted_event_id):int(r.event_id) for r in group.itertuples() if r.matched}
        for row,(lo,hi) in zip(group.itertuples(),truth):
            peak=lo+int(np.argmax(y[lo:hi+1]));assert df.date.iloc[peak]==row.observed_peak_date
            nearby=[i for i,(pl,ph) in enumerate(forecast) if ph>=max(0,lo-1) and pl<=min(len(y)-1,hi+1)]
            reason='matched' if row.matched else 'competition_or_merged_predicted_run' if nearby else 'no_threshold_run_in_matching_window'
            before=bool(baseline.loc[row.event_id,'matched'])
            records.append(dict(seed=int(seed),fold=int(fold),arm=arm,event_id=int(row.event_id),
                observed_start=df.date.iloc[lo],observed_end=df.date.iloc[hi],observed_peak_date=df.date.iloc[peak],
                observed_peak=float(y[peak]),matched=bool(row.matched),reason=reason,
                baseline_matched=before,new_miss_vs_local=bool(before and not row.matched),
                rescued_vs_local=bool(not before and row.matched),prediction_at_peak=float(p[peak]),
                maximum_prediction_within_true_run=float(p[lo:hi+1].max()),
                maximum_prediction_in_matching_window=float(p[max(0,lo-1):min(len(y),hi+2)].max()),
                candidate_predicted_runs=len(nearby),candidate_owners=json.dumps([owners.get(i) for i in nearby])))
    table=pd.DataFrame(records);assert len(table)==486
    table.to_csv(OUT/'every_event_explanation.csv',index=False)
    summary=table.groupby(['seed','arm','reason']).size().rename('n').reset_index()
    summary.to_csv(OUT/'miss_reasons.csv',index=False)
    changed=table[table.arm.eq('R59_shared_residual')&(table.new_miss_vs_local|table.rescued_vs_local)]
    changed.to_csv(OUT/'R59_vs_local_changed_event_status.csv',index=False)
    for p,h in source_hashes.items():assert sha(p)==h,p
    receipt=dict(completed=True,new_fits=0,optimizer_steps=0,unchanged_original_scores=True,
        maximum_numeric_date='2021-02-21',rows=len(table),source_hashes=source_hashes,script_sha256=sha(__file__))
    (OUT/'receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(summary.to_string(index=False))
    print(changed.groupby(['seed','reason','new_miss_vs_local','rescued_vs_local']).size().to_string())


if __name__=='__main__':main()
