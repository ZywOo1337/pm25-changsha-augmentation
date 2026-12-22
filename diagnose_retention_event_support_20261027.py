"""Read-only retrospective event matching and training-support diagnostics.

No fits. Exact frozen parent calendars and past inputs; no post-cap data.
The nearest-neighbor table is descriptive, not a model or selected candidate.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'outputs/forecast_retention_20261026'
OLD=ROOT/'outputs/forecast_trajectory_20261025'
OUT=ROOT/'diagnostics/error_diagnosis_20261027'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    cal=pd.read_csv(SRC/'calendar_manifest.csv',float_precision='round_trip');dates=cal.date.to_numpy()
    assert dates[-1]=='2021-02-21' and np.all(dates<='2021-02-21')
    x=pd.read_csv(SRC/'features_RAW.csv',float_precision='round_trip');a=cal.preissue_anchor.to_numpy(float)
    with np.load(OLD/'future_label_audit.npz',allow_pickle=False) as z:
        assert np.array_equal(z['dates'],dates);y=z['daily_pm25'];future=z['hourly_pm25']
    # These six issue-time features are fixed for explanation; neighbor medians/IQRs
    # are fitted only on the fold's historical training rows.
    features=pd.DataFrame({'anchor':a,'local_6h_change_over_anchor':x.CS_delta6_previous6/a,
        'xt_recent6_over_anchor':x.XT_mean6/a,'zz_recent6_over_anchor':x.ZZ_mean6/a,
        'local_recent24_over_anchor':x.CS_mean24/a,'local_recent72_over_anchor':x.CS_mean72/a})
    complete=np.isfinite(features).all(axis=1);rows=[];queries=[]
    for name,anchor in [('2018','2018-12-01'),('2020','2021-01-05')]:
        ids=np.load(SRC/f'fold_{name}'/'training_calendar_ids.npy');ids=ids[complete[ids]]
        i=np.flatnonzero(dates==anchor).item();v=features.iloc[i].to_numpy()
        assert np.isfinite(v).all()
        train=features.iloc[ids].to_numpy();med=np.median(train,axis=0);q25,q75=np.percentile(train,[25,75],axis=0);scale=np.maximum(q75-q25,.05)
        distance=np.sqrt(np.sum(((train-v)/scale)**2,axis=1));order=np.argsort(distance,kind='stable')[:10]
        for rank,ix in enumerate(order,1):
            j=ids[ix];rows.append(dict(query_date=anchor,fold=name,neighbor_rank=rank,training_date=dates[j],scaled_euclidean_distance=float(distance[ix]),training_anchor=a[j],training_daily_target=y[j],training_retention=y[j]/a[j],**features.iloc[j].to_dict()))
        yy=future[i];assert np.isfinite(yy).all();block=yy.reshape(4,6).mean(1)
        trainA=a[ids];trainY=y[ids];near=a[i]*.25
        # Counts are descriptive, in-fold and do not condition predictions.
        same=(abs(trainA-a[i])<=near)
        queries.append(dict(date=anchor,fold=name,source_cutoff={'2018':'2018-02-21','2020':'2020-02-22'}[name],training_complete_feature_days=len(ids),training_anchor_within25pct=int(same.sum()),training_anchor_within25pct_future_daily_ge_query=int((same&(trainY>=y[i])).sum()),
            reference_daily=float(y[i]),future_block1=float(block[0]),future_block2=float(block[1]),future_block3=float(block[2]),future_block4=float(block[3]),
            nearest10_future_median=float(np.median(trainY[order])),nearest10_future_min=float(np.min(trainY[order])),nearest10_future_max=float(np.max(trainY[order])),
            nearest10_retention_median=float(np.median(trainY[order]/trainA[order])),**features.iloc[i].to_dict()))
    pd.DataFrame(rows).to_csv(OUT/'按训练折近邻_历史信息相似.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(queries).to_csv(OUT/'固定两峰_历史输入及训练支持.csv',index=False,encoding='utf-8-sig')
    pred=pd.read_csv(SRC/'predictions_full_calendar.csv',dtype={'fold':str},float_precision='round_trip')
    events=pd.read_csv(SRC/'events.csv',dtype={'fold':str},float_precision='round_trip')
    events=events[(events.fold=='pooled')&(events.scope=='all_available')]
    e0=events[events.arm=='ENV_BLOCK6'];e1=events[events.arm=='RATIO_SHAPE'];keys=['observed_start','observed_end','observed_peak_date','observed_peak','segment_start','segment_end']
    both=e0.merge(e1,on=keys,suffixes=('_base','_ratio'),validate='one_to_one');changes=both[both.matched_base!=both.matched_ratio].copy()
    for arm in ['ENV_BLOCK6','RATIO_SHAPE']:
        g=pred[(pred.arm==arm)&pred.evaluable].copy();g.date=pd.to_datetime(g.date)
        counts=[];windows=[]
        for ev in changes.itertuples():
            lo=max(pd.Timestamp(ev.observed_start)-pd.Timedelta(days=1),pd.Timestamp(ev.segment_start))
            hi=min(pd.Timestamp(ev.observed_end)+pd.Timedelta(days=1),pd.Timestamp(ev.segment_end))
            z=g[g.date.between(lo,hi)];counts.append(int((z.predicted_pm25>75).sum()))
            windows.append('; '.join(f'{r.date:%Y-%m-%d}:{r.predicted_pm25:.1f}' for r in z.itertuples()))
        changes[arm+'_nearby_exceed_days']=counts;changes[arm+'_prediction_window']=windows
    changes.to_csv(OUT/'匹配变化事件及邻近预测.csv',index=False,encoding='utf-8-sig')
    # Reconstruct predicted runs within the *same contiguous scored segment*.
    # A neighboring positive day is only a useful explanation if its run is
    # an eligible edge under the actual one-to-one event matching rule.
    linked=[]
    for arm in ['ENV_BLOCK6','RATIO_SHAPE']:
        arm_events=events[events.arm==arm]
        g=pred[(pred.arm==arm)&pred.evaluable].copy();g.date=pd.to_datetime(g.date)
        for ev in arm_events[~arm_events.matched].itertuples():
            gs=g[g.date.between(pd.Timestamp(ev.segment_start),pd.Timestamp(ev.segment_end))].sort_values('date')
            hi=gs[gs.predicted_pm25>75].copy();runs=[]
            for rr in hi.itertuples():
                if not runs or (rr.date-runs[-1][-1]).days!=1:runs.append([rr.date])
                else:runs[-1].append(rr.date)
            eligible=[]
            for pid,run in enumerate(runs):
                if run[-1]>=pd.Timestamp(ev.observed_start)-pd.Timedelta(days=1) and run[0]<=pd.Timestamp(ev.observed_end)+pd.Timedelta(days=1):
                    other=arm_events[(arm_events.segment_start==ev.segment_start)&(arm_events.segment_end==ev.segment_end)&arm_events.matched&(arm_events.predicted_event_id==pid)]
                    eligible.append(f"{run[0]:%Y-%m-%d}~{run[-1]:%Y-%m-%d} -> {','.join(other.observed_peak_date.astype(str)) if len(other) else 'unassigned'}")
            linked.append(dict(arm=arm,observed_start=ev.observed_start,observed_end=ev.observed_end,observed_peak_date=ev.observed_peak_date,segment_start=ev.segment_start,segment_end=ev.segment_end,eligible_predicted_runs=len(eligible),eligible_and_assigned_runs='; '.join(eligible)))
    pd.DataFrame(linked).to_csv(OUT/'未匹配事件_可匹配预测过程.csv',index=False,encoding='utf-8-sig')
    detail=[]
    for anchor in ['2018-12-01','2021-01-05']:
        for arm in ['ENV_BLOCK6','RATIO_SHAPE']:
            q=pd.Timestamp(anchor);g=pred[(pred.arm==arm)&pd.to_datetime(pred.date).between(q-pd.Timedelta(days=2),q+pd.Timedelta(days=2))]
            for r in g.itertuples():detail.append(dict(anchor=anchor,arm=arm,date=r.date,reference=r.reference_pm25,prediction=r.predicted_pm25,preissue_anchor=r.preissue_anchor,evaluable=r.evaluable))
    pd.DataFrame(detail).to_csv(OUT/'固定两峰_邻日预测与历史锚点.csv',index=False,encoding='utf-8-sig')
    diag=dict(completed=True,model_fits=0,earliest_date=str(dates[0]),last_date=str(dates[-1]),cap='2021-02-21',outer_test_accessed=False,nearest_neighbors='6 issue-time features, fold-training median/IQR, 10 complete feature neighbors, fixed k; noncausal evaluation is diagnostic only',event_changes=len(changes),unchanged_parent_inputs=True)
    (OUT/'receipt.json').write_text(json.dumps(diag,ensure_ascii=False,indent=2),encoding='utf-8')
    print(pd.DataFrame(queries).to_string(index=False));print(changes[['observed_peak_date','matched_base','matched_ratio','ENV_BLOCK6_nearby_exceed_days','RATIO_SHAPE_nearby_exceed_days']].to_string(index=False))

if __name__=='__main__':main()
