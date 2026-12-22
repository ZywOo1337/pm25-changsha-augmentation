"""Training-only endpoint/context delta diagnosis; no fitted object is loaded.

Preserves all archived final-100 GAN rows. Bootstrap reconstruction uses the
same quota inventory and seed+811 as the frozen high-concentration experiment.
All concentration values read from the source end at the outer training end.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OLD = ROOT / "outputs/class_consistency_20261013"
OUT = ROOT / "outputs/peak_followup_20261014/diagnostics"
SOURCE = ROOT / "data/supplied_data.csv"
FOLDS = {"main":"2022-02-28", "historical_2020":"2020-02-29", "historical_2021":"2021-02-28"}
SEEDS = [42,2026,3407]
PRIMITIVES = ["PM25","MDA8","NO2","BLH","RH","SLP","SSR","T2m","TCC","U10","V10","U100","V100","U500","V500","U850","V850","TP"]
FULL_NAMES = PRIMITIVES + ["WS","DI","RI_proxy"]
FIELDS = ["PM25","NO2","DI"]
GROUPS = {"all":-np.inf,"PM25_gt75":75.,"PM25_gt150":150.}


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def derived(frame):
    frame=frame.copy()
    frame["WS"]=np.hypot(frame.U10.to_numpy(float),frame.V10.to_numpy(float))
    frame["DI"]=frame.BLH.to_numpy(float)*frame.WS.to_numpy(float)
    frame["RI_proxy"]=frame.NO2.to_numpy(float)+frame.MDA8.to_numpy(float)
    return frame


def weighted_statistics(values,weights):
    values=np.asarray(values,float);weights=np.asarray(weights,float)
    assert np.isfinite(values).all() and np.isfinite(weights).all() and (weights>0).all()
    weights=weights/weights.sum()
    mean=float(weights@values)
    order=np.argsort(values,kind="stable")
    sorted_v=values[order];cdf=np.cumsum(weights[order])
    # Generalised inverse empirical weighted CDF, identical rule for all arms.
    quantiles=[float(sorted_v[min(np.searchsorted(cdf,p,side="left"),len(values)-1)]) for p in [.05,.5,.95]]
    return dict(mean=mean,sd_population=float(np.sqrt(weights@np.square(values-mean))),
                p05=quantiles[0],median=quantiles[1],p95=quantiles[2],
                positive_fraction=float(weights@(values>0)),effective_sample_size=float(1./(weights@weights)))


def make_rows(current,real,ids,labels,weights,dataset,fold,seed,group_pm=None):
    ids=np.asarray(ids,dtype=int)
    assert ids.min()>=7 and ids.max()<len(real)
    previous=real.iloc[ids-1].reset_index(drop=True)
    context_real=real.iloc[ids].reset_index(drop=True)
    current=current.reset_index(drop=True)
    assert len(current)==len(ids)==len(labels)==len(weights)
    result=pd.DataFrame(dict(fold=fold,seed=seed,dataset=dataset,context_id=ids,
         requested_cluster=labels,endpoint_date=context_real.date.astype(str),
         prior_date=previous.date.astype(str),sample_weight=weights,
         current_PM25=current.PM25.to_numpy(float),previous_PM25=previous.PM25.to_numpy(float),
         real_PM25_at_context=context_real.PM25.to_numpy(float),
         grouping_PM25=current.PM25.to_numpy(float) if group_pm is None else group_pm))
    for field in FIELDS:
        result[f"current_{field}"]=current[field].to_numpy(float)
        result[f"previous_{field}"]=previous[field].to_numpy(float)
        result[f"delta_{field}"]=result[f"current_{field}"]-result[f"previous_{field}"]
        result[f"current_{field}_minus_context_real"]=current[field].to_numpy(float)-context_real[field].to_numpy(float)
    assert (pd.to_datetime(result.prior_date)+pd.Timedelta(days=1)).eq(pd.to_datetime(result.endpoint_date)).all()
    assert pd.to_datetime(result.endpoint_date).le(FOLDS[fold]).all()
    assert np.isfinite(result.select_dtypes(include=[np.number])).all().all()
    return result


def summarize(frame):
    rows=[]
    metadata={k:frame.iloc[0][k] for k in ["fold","seed","dataset"]}
    for group,threshold in GROUPS.items():
        s=frame.loc[frame.grouping_PM25>threshold]
        for field in FIELDS:
            row=dict(**metadata,group=group,field=field,n_rows=len(s),
                 sample_weight_sum=float(s.sample_weight.sum()),
                 grouping="generated_PM25" if frame.iloc[0].dataset=="real_context_at_generated_ids" else "own_endpoint_PM25")
            if len(s): row.update(weighted_statistics(s[f"delta_{field}"],s.sample_weight))
            else: row.update({k:None for k in ["mean","sd_population","p05","median","p95","positive_fraction","effective_sample_size"]})
            rows.append(row)
    return rows


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    sources={str(SOURCE):sha(SOURCE)}
    dates=pd.to_datetime(pd.read_csv(SOURCE,usecols=["Date"]).Date.astype(str),format="%Y%m%d")
    assert dates.is_monotonic_increasing and not dates.duplicated().any()
    all_rows=[];summary=[];paired=[];checks=[]
    for fold,end in FOLDS.items():
        nrows=int(dates.le(end).sum())
        real=pd.read_csv(SOURCE,nrows=nrows,float_precision="round_trip")
        real["date"]=pd.to_datetime(real.Date.astype(str),format="%Y%m%d")
        real=derived(real)
        assert real.date.max()<=pd.Timestamp(end)
        inventory_path=OLD/f"fold_{fold}/eligible_training_clusters.csv"
        quota_path=OLD/f"fold_{fold}/quota_capped_inverse.json"
        for path in [inventory_path,quota_path]: sources[str(path)]=sha(path)
        inventory=pd.read_csv(inventory_path)
        quota=json.loads(quota_path.read_text(encoding="utf-8"))
        ids=inventory.endpoint_id.to_numpy(int);labels=inventory.cluster.to_numpy(int)
        quotas=np.asarray(quota["quotas"],int);counts=np.bincount(labels,minlength=len(quotas))
        np.testing.assert_array_equal(ids,np.arange(7,len(real)))
        np.testing.assert_array_equal(counts,quota["eligible_counts"])
        pd.testing.assert_series_equal(pd.to_datetime(inventory.date).reset_index(drop=True),real.iloc[ids].date.reset_index(drop=True),check_names=False)
        own=real.iloc[ids].reset_index(drop=True)
        for dataset,w in [("natural_real",np.ones(len(ids))),("quota_weighted_real",quotas[labels]/counts[labels])]:
            frame=make_rows(own,real,ids,labels,w,dataset,fold,-1)
            all_rows.append(frame);summary.extend(summarize(frame))
        for seed in SEEDS:
            path=OLD/f"fold_{fold}/seed_{seed}/class_and_moments/final/synthetic.csv"
            sources[str(path)]=sha(path)
            generated=pd.read_csv(path,float_precision="round_trip")
            generated[FULL_NAMES]=generated[FULL_NAMES].astype(np.float32)
            stored_di=generated.DI.to_numpy(float).copy()
            generated=derived(generated)
            gids=generated.context_id.to_numpy(int);glabels=generated.requested_cluster.to_numpy(int)
            np.testing.assert_array_equal(np.bincount(glabels,minlength=len(quotas)),quotas)
            assert (generated.assigned_cluster.to_numpy(int)==glabels).all()
            np.testing.assert_array_equal(inventory.set_index("endpoint_id").loc[gids,"cluster"].to_numpy(),glabels)
            frame=make_rows(generated,real,gids,glabels,np.ones(len(gids)),"original_direction_generated",fold,seed)
            all_rows.append(frame);summary.extend(summarize(frame))
            context=make_rows(real.iloc[gids],real,gids,glabels,np.ones(len(gids)),"real_context_at_generated_ids",fold,seed,generated.PM25.to_numpy(float))
            all_rows.append(context);summary.extend(summarize(context))
            # Reconstruct the original matched bootstrap, with no new choice.
            rng=np.random.default_rng(seed+811)
            chosen=np.concatenate([rng.choice(np.flatnonzero(labels==c),size=q,replace=True) for c,q in enumerate(quotas) if q])
            bids=ids[chosen];blabels=labels[chosen]
            bootstrap=make_rows(real.iloc[bids],real,bids,blabels,np.ones(len(bids)),"matched_bootstrap",fold,seed)
            np.testing.assert_array_equal(np.bincount(blabels,minlength=len(quotas)),quotas)
            all_rows.append(bootstrap);summary.extend(summarize(bootstrap))
            for group,threshold in GROUPS.items():
                s=frame.loc[frame.grouping_PM25>threshold]
                for field in FIELDS:
                    row=dict(fold=fold,seed=seed,group=group,field=field,n_rows=len(s))
                    if len(s):row.update(weighted_statistics(s[f"current_{field}_minus_context_real"],s.sample_weight))
                    else:row.update({k:None for k in ["mean","sd_population","p05","median","p95","positive_fraction","effective_sample_size"]})
                    paired.append(row)
            checks.append(dict(fold=fold,seed=seed,n_generated=len(generated),n_bootstrap=len(bootstrap),
                               prescribed_quota_equal=True,all_contexts_in_training=True,
                               generated_float32_restored=True,
                               maximum_stored_DI_vs_recomputed_DI_difference=float(np.max(abs(stored_di-generated.DI.to_numpy(float))))))
    allrows=pd.concat(all_rows,ignore_index=True)
    summaries=pd.DataFrame(summary)
    summary_paths={"context_delta_rows.csv":allrows,"context_delta_summary.csv":summaries,
                   "context_paired_endpoint_difference.csv":pd.DataFrame(paired)}
    for name,frame in summary_paths.items():frame.to_csv(OUT/name,index=False,encoding="utf-8-sig")
    # Seed spread describes finite draw/generation variation, not a CI.
    s=summaries.loc[summaries.seed.ge(0)]
    cols=["n_rows","mean","sd_population","p05","median","p95","positive_fraction"]
    aggregated=s.groupby(["fold","dataset","group","field"],sort=False)[cols].agg(["mean","std","count"])
    aggregated.columns=[f"{a}_{b}" for a,b in aggregated.columns]
    aggregated.reset_index().to_csv(OUT/"context_delta_three_seed_summary.csv",index=False,encoding="utf-8-sig")
    assert all(sha(p)==h for p,h in sources.items())
    audit=dict(source_sha256=sources,source_unchanged=True,fold_training_ends=FOLDS,
               datasets=["natural_real","quota_weighted_real","matched_bootstrap","original_direction_generated","real_context_at_generated_ids"],
               source_target_reading="Read Date only to identify each training prefix, then nrows-prefix read; no validation or old-test concentration targets are loaded.",
               definitions={"delta":"current endpoint minus real concentration/environment at context_id-1",
                            "PM25_and_NO2_units":"μg/m³, consistent with prior nominal source-unit convention",
                            "DI_units":"m²/s, BLH[m] * horizontal wind speed[m/s]",
                            "generated_DI":"Recomputed float64 BLH*hypot(U10,V10) after restoring primitive float32 values",
                            "weighted_quantiles":"Generalised inverse weighted empirical CDF, same rule for all arms",
                            "quota_real_weights":"q_c / eligible_real_N_c, renormalized within each endpoint-PM group",
                            "paired_context_grouping":"Uses generated endpoint PM thresholds for both generated and corresponding real endpoint, holding context identities/group membership fixed",
                            "generated_context_dates":"Nominal inherited training endpoint context, not a new continuous generated time series"},
               checks=checks,generated_filter_applied=False,new_qualification_rule=False,
               models_loaded=0,new_fits=0,test_scoring=False,old_test_targets_loaded=False,
               note="Differences remaining versus quota-weighted real and same-context real controls cannot be explained by quota frequencies alone; finite sampling and changed conditional generator endpoint distribution remain possible.")
    (OUT/"context_delta_audit.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"diagnosis_complete":True,"output":str(OUT),"summary_rows":len(summaries),"endpoint_rows":len(allrows)},ensure_ascii=False))


if __name__=="__main__":main()
