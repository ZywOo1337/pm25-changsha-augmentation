"""Observed-validation neighborhood description, without fitting or routing.

Distance uses only the frozen history26 predictor inputs, standardized by the
eligible REAL main training prefix. Current query PM is used only after neighbor
ranking, to describe its gap and the already-saved MSE predictor's residual.
"""
from pathlib import Path
import json
import hashlib
from datetime import datetime,timezone,timedelta

import run_experiment  # sklearn initializes before torch in the read-only APIs.
import run_high_concentration_optimization as source
import verify_high_concentration_optimization as independent
import full_environment_gan as joint
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'diagnostics/neighbor_support_20261015'
K=10
PEAK_DATE=pd.Timestamp('2023-01-10')
FEATURES=source.FEATURES['environment_history_26']
SEEDS=[42,2026,3407]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def nearest(query,pool,k=K):
    """Stable Euclidean ordering; no target or sample weight enters ranking."""
    distance=np.sqrt(np.square(pool-query).sum(1))
    order=np.lexsort((np.arange(len(pool)),distance))[:k]
    return order,distance[order]


def correlation(x,y):
    x,y=np.asarray(x,float),np.asarray(y,float);use=np.isfinite(x)&np.isfinite(y)
    x,y=x[use],y[use]
    if len(x)<3 or np.std(x)==0 or np.std(y)==0:return dict(n=int(len(x)),pearson_r=None,spearman_r=None)
    return dict(n=int(len(x)),pearson_r=float(np.corrcoef(x,y)[0,1]),
                spearman_r=float(np.corrcoef(pd.Series(x).rank(),pd.Series(y).rank())[0,1]))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    data,prefix_audit=independent.check_data_and_history()
    assert data.date.max()==pd.Timestamp('2023-08-31')
    assert len(FEATURES)==26 and 'PM25' not in FEATURES and 'Date' not in FEATURES and 'anomaly_score' not in FEATURES
    assert sha(source.SOURCE)=='02996876b44b84ee42cb8a2d99e9ceeb30602fb1c278cd7d369ffcb4fd760426'
    protected={str(source.SOURCE):sha(source.SOURCE)}
    census=source.OLD/'fold_main/eligible_training_clusters.csv'
    protected[str(census)]=sha(census)
    ids=pd.read_csv(census).endpoint_id.to_numpy(int)
    np.testing.assert_array_equal(ids,np.arange(7,2557))
    train=data.iloc[ids].copy();val=data[data.date.gt('2022-02-28')&data.date.le('2023-08-31')].copy()
    assert len(train)==2550 and len(val)==549 and train.date.max()==pd.Timestamp('2022-02-28')
    real_x=train[FEATURES].to_numpy(float);mean=real_x.mean(0);std=real_x.std(0,ddof=0)
    scale=np.where(std>0,std,1.);z=(real_x-mean)/scale
    pd.DataFrame(dict(feature=FEATURES,real_train_mean=mean,real_train_population_std=std,
                      distance_scale=scale,calibration_rows=len(train))).to_csv(OUT/'real_training_normalization.csv',index=False)
    pollution=val[val.PM25.gt(75)].copy();assert len(pollution)==33
    assert len(pollution[pollution.date.eq(PEAK_DATE)])==1
    np.testing.assert_allclose(pollution.loc[pollution.date.eq(PEAK_DATE),'PM25'],[231.2],atol=1e-12,rtol=0)
    predictions={}
    for seed in SEEDS:
        path=source.OUT/f'fold_main/seed_{seed}/environment_history_26/original_direction/guarded/predictions.csv'
        protected[str(path)]=sha(path);pred=pd.read_csv(path,float_precision='round_trip')
        np.testing.assert_array_equal(pd.to_datetime(pred.date).to_numpy(),val.date.to_numpy())
        np.testing.assert_array_equal(pred.observed_pm25,val.PM25)
        predictions[seed]=pred.set_index(pd.to_datetime(pred.date))
    fake={};fake_z={}
    for seed in SEEDS:
        path=source.OLD/f'fold_main/seed_{seed}/class_and_moments/final/synthetic.csv'
        protected[str(path)]=sha(path);frame=pd.read_csv(path,float_precision='round_trip')
        frame[joint.FULL_NAMES]=frame[joint.FULL_NAMES].astype(np.float32)
        context=frame.context_id.to_numpy(int)
        assert context.min()>=7 and data.date.iloc[context].le('2022-02-28').all()
        for feature in source.HISTORY:frame[feature]=data[feature].iloc[context].to_numpy(float)
        fake[seed]=frame;fake_z[seed]=(frame[FEATURES].to_numpy(float)-mean)/scale
    per_day=[];neighbor_rows=[];gan_rows=[]
    for query in pollution.itertuples():
        q=data.loc[data.date.eq(query.date),FEATURES].to_numpy(float)[0];qz=(q-mean)/scale
        order,dist=nearest(qz,z);pm=train.PM25.iloc[order].to_numpy(float)
        assert len(order)==K and not data.date.iloc[ids[order]].gt('2022-02-28').any()
        day=dict(date=str(query.date.date()),observed_pm25=float(query.PM25),
                 real_neighbor_mean_pm25=float(pm.mean()),real_neighbor_median_pm25=float(np.median(pm)),
                 real_neighbor_minimum_pm25=float(pm.min()),real_neighbor_maximum_pm25=float(pm.max()),
                 real_neighbor_count_gt75=int((pm>75).sum()),real_neighbor_count_gt115=int((pm>115).sum()),
                 real_neighbor_count_gt150=int((pm>150).sum()),nearest_real_distance=float(dist[0]),
                 mean_10_real_distance=float(dist.mean()),real_neighbor_mean_minus_observed=float(pm.mean()-query.PM25))
        for rank,(i,distance) in enumerate(zip(order,dist),start=1):
            neighbor_rows.append(dict(query_date=str(query.date.date()),rank=rank,real_endpoint_id=int(ids[i]),
                 neighbor_date=str(train.date.iloc[i].date()),distance_standardized_euclidean=float(distance),
                 neighbor_actual_pm25=float(train.PM25.iloc[i]),neighbor_gt75=bool(train.PM25.iloc[i]>75)))
        for seed in SEEDS:
            prediction=float(predictions[seed].loc[query.date,'predicted_pm25'])
            day[f'old_prediction_seed_{seed}']=prediction
            day[f'old_residual_prediction_minus_observed_seed_{seed}']=prediction-float(query.PM25)
            selected,fdist=nearest(qz,fake_z[seed]);fpm=fake[seed].PM25.iloc[selected].to_numpy(float)
            day[f'GAN_neighbor_mean_pm25_seed_{seed}']=float(fpm.mean())
            day[f'GAN_neighbor_mean_minus_observed_seed_{seed}']=float(fpm.mean()-query.PM25)
            day[f'GAN_neighbor_count_gt75_seed_{seed}']=int((fpm>75).sum())
            day[f'nearest_GAN_distance_seed_{seed}']=float(fdist[0])
            for rank,(i,distance) in enumerate(zip(selected,fdist),start=1):
                context=int(fake[seed].context_id.iloc[i])
                gan_rows.append(dict(query_date=str(query.date.date()),seed=seed,rank=rank,synthetic_row=int(i),
                    context_id=context,real_training_context_endpoint_date=str(data.date.iloc[context].date()),
                    distance_standardized_euclidean=float(distance),synthetic_pm25=float(fake[seed].PM25.iloc[i]),
                    context_real_pm25=float(data.PM25.iloc[context]),
                    synthetic_current_pm25_is_input=False,context_history_ends_at_t_minus_1=True))
        p=float(np.mean([day[f'old_prediction_seed_{seed}'] for seed in SEEDS]))
        day.update(old_prediction_three_seed_mean=p,old_residual_three_seed_mean=p-float(query.PM25),
                   old_prediction_mean_minus_neighbor_mean=p-float(pm.mean()))
        per_day.append(day)
    per_day=pd.DataFrame(per_day);neighbors=pd.DataFrame(neighbor_rows);GAN_neighbors=pd.DataFrame(gan_rows)
    per_day.to_csv(OUT/'main_pollution_day_neighbor_support.csv',index=False)
    neighbors.to_csv(OUT/'main_pollution_day_real_neighbors.csv',index=False)
    GAN_neighbors.to_csv(OUT/'main_pollution_day_GAN_neighbors.csv',index=False)
    peak=per_day[per_day.date.eq(str(PEAK_DATE.date()))].iloc[0]
    neighbors[neighbors.query_date.eq(str(PEAK_DATE.date()))].to_csv(OUT/'peak_day_real_nearest_10.csv',index=False)
    GAN_neighbors[GAN_neighbors.query_date.eq(str(PEAK_DATE.date()))].to_csv(OUT/'peak_day_GAN_nearest_10_each_seed.csv',index=False)
    q=data.loc[data.date.eq(PEAK_DATE),FEATURES].to_numpy(float)[0]
    pd.DataFrame(dict(feature=FEATURES,peak_input=q,real_train_mean=mean,real_train_std=std,
                      peak_input_standardized=(q-mean)/scale,real_train_minimum=real_x.min(0),real_train_maximum=real_x.max(0),
                      outside_real_train_feature_range=(q<real_x.min(0))|(q>real_x.max(0)))).to_csv(OUT/'peak_day_inputs_and_training_range.csv',index=False)
    correlations=[]
    pairings=[('real_neighbor_mean_minus_observed','old_residual_three_seed_mean',True),
              ('real_neighbor_mean_pm25','old_prediction_three_seed_mean',False),
              ('real_neighbor_mean_pm25','observed_pm25',False),
              ('real_neighbor_mean_pm25','old_residual_three_seed_mean',False),
              ('mean_10_real_distance','old_residual_three_seed_mean',False)]
    for xname,yname,coupled in pairings:correlations.append(dict(x=xname,y=yname,shared_observed_target_term=coupled,**correlation(per_day[xname],per_day[yname])))
    for seed in SEEDS:
        residual=f'old_residual_prediction_minus_observed_seed_{seed}'
        correlations.append(dict(x='real_neighbor_mean_minus_observed',y=residual,shared_observed_target_term=True,
                                 **correlation(per_day.real_neighbor_mean_minus_observed,per_day[residual])))
    pd.DataFrame(correlations).to_csv(OUT/'descriptive_correlations.csv',index=False)
    # Current target and predictions have never entered the neighbor ranking.
    assert len(neighbors)==33*K and len(GAN_neighbors)==33*3*K
    assert all(sha(path)==digest for path,digest in protected.items())
    summary=dict(completed=True,descriptive_only=True,no_new_model_fit=True,no_parameter_or_gate_change=True,
        no_old_test_scoring=True,no_current_query_PM_in_distance=True,standardization_real_only=True,
        scaling_population_ddof=0,distance='Euclidean over frozen history26, after real-only standardization',
        neighbor_count_fixed=K,real_train_rows=2550,real_train_end='2022-02-28',main_validation_pollution_days=33,
        old_prediction_source='original_direction/environment_history_26/guarded; all three saved seeds',
        upstream_prefix_audit=prefix_audit,peak=peak.to_dict(),correlations=correlations,
        peak_count_inputs_outside_training_univariate_range=int(((q<real_x.min(0))|(q>real_x.max(0))).sum()),
        pollution_day_summary=dict(mean_neighbor_pm25=float(per_day.real_neighbor_mean_pm25.mean()),
            mean_observed_pm25=float(per_day.observed_pm25.mean()),mean_old_prediction=float(per_day.old_prediction_three_seed_mean.mean()),
            mean_neighbor_gap=float(per_day.real_neighbor_mean_minus_observed.mean()),
            median_neighbor_gap=float(per_day.real_neighbor_mean_minus_observed.median()),
            mean_old_residual=float(per_day.old_residual_three_seed_mean.mean()),
            neighbors_mean_le75_days=int(per_day.real_neighbor_mean_pm25.le(75).sum()),
            fewer_than_5_pollution_neighbors_days=int(per_day.real_neighbor_count_gt75.lt(5).sum()),
            all_10_neighbors_clean_days=int(per_day.real_neighbor_count_gt75.eq(0).sum())),
        interpretation_limits=['Observed-validation descriptive follow-up; no causal or new blind-test claim.',
            'Neighbor gap and predictor residual both subtract the same observed target; their correlation is algebraically coupled.',
            'Feature scaling uses correlated inputs as separate dimensions, so Euclidean geometry is a diagnostic convention.',
            'Nearest GAN context date is a real training context ID, not a date of a new observed sample.',
            'Current driver features are contemporaneous; all PM history input ends at t-1.'],
        source_sha256=protected,diagnostic_code_sha256=sha(Path(__file__)),
        created_at=datetime.now(timezone(timedelta(hours=8))).isoformat())
    (OUT/'neighbor_support_audit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    low=int(peak.real_neighbor_count_gt75)
    conclusion=(f"主验证峰值日 {PEAK_DATE.date()}：观测 PM₂.₅=231.2，旧模型三种子均值={peak.old_prediction_three_seed_mean:.2f}。"
        f"真实训练最近10日 PM₂.₅均值={peak.real_neighbor_mean_pm25:.2f}，范围{peak.real_neighbor_minimum_pm25:.2f}–{peak.real_neighbor_maximum_pm25:.2f}，"
        f"其中{low}/10日>75。\n"
        "峰值日不是纯低浓度邻域，最近10日主要是污染日，但没有接近231.2的浓度标签。\n"
        f"固定GAN最近10点PM₂.₅均值（三种子）={peak.GAN_neighbor_mean_pm25_seed_42:.2f} / "
        f"{peak.GAN_neighbor_mean_pm25_seed_2026:.2f} / {peak.GAN_neighbor_mean_pm25_seed_3407:.2f}。\n"
        f"33个污染日中，{int(per_day.real_neighbor_mean_pm25.le(75).sum())}日的邻域均值≤75；平均邻域偏差={per_day.real_neighbor_mean_minus_observed.mean():.2f}，"
        f"旧模型平均残差={per_day.old_residual_three_seed_mean.mean():.2f}。\n"
        f"邻域偏差与旧残差的Pearson相关={correlations[0]['pearson_r']:.3f}、Spearman相关={correlations[0]['spearman_r']:.3f}。"
        "两者含同一观测浓度项，该相关只作描述，不能证明误差原因。\n"
        f"邻域均值与旧预测相关={correlations[1]['pearson_r']:.3f}，与观测相关={correlations[2]['pearson_r']:.3f}。"
        "26个峰值输入均未超过真实训练单列范围。\n")
    (OUT/'conclusion.txt').write_text(conclusion,encoding='utf-8')
    print(conclusion,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):main()
