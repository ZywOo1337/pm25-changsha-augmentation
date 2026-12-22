"""Training-only tail, episode, quota and original-GAN support census.

No fitting, no generator inference, and no validation/test target read. Fixed
thresholds were supplied before this census. Greedy time coverage is a count,
not a formal effective sample size. Borrowed GAN context dates are not episodes.
"""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import json
import hashlib

import run_experiment as ex
import full_environment_gan as joint
from optimization_utils import allocate_with_caps
from high_concentration_models import raw_tail_weights
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'data/supplied_data.csv'
OLD=ROOT/'outputs/class_consistency_20261013'
FIRST=ROOT/'outputs/temporal_consistency_gan_20261014'
OUT=ROOT/'diagnostics/tail_augmentation_design_20261015'
FOLDS={'main':'2022-02-28','historical_2020':'2020-02-29','historical_2021':'2021-02-28'}
SEEDS=[42,2026,3407]
THRESHOLDS=[75.,115.,150.,200.]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def anchors(dates,gap):
    selected=[]
    for date in sorted(pd.to_datetime(dates)):
        if not selected or (date-selected[-1]).days>=gap:selected.append(date)
    return selected


def episode_census(dates,y,threshold):
    mask=y>threshold;lengths=[];episode_ids=np.full(len(y),-1,int);current=-1
    for i,high in enumerate(mask):
        if high:
            if i==0 or not mask[i-1] or (dates.iloc[i]-dates.iloc[i-1]).days!=1:
                lengths.append(0);current+=1
            lengths[-1]+=1;episode_ids[i]=current
    return dict(real_tail_episodes=len(lengths),
                real_tail_episode_length_median=float(np.median(lengths)) if lengths else None,
                real_tail_episode_length_maximum=int(max(lengths)) if lengths else 0,
                history7_nonoverlap_greedy_anchor_count=len(anchors(dates[mask],7)),
                full8_nonoverlap_greedy_anchor_count=len(anchors(dates[mask],8))),episode_ids


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    dates=pd.to_datetime(pd.read_csv(SOURCE,usecols=['Date']).Date.astype(str),format='%Y%m%d')
    assert dates.is_monotonic_increasing and dates.diff().iloc[1:].eq(pd.Timedelta(days=1)).all()
    protected={str(SOURCE):sha(SOURCE)};rows=[];quota_rows=[];cell_rows=[];quality_records=[];fold_info={}
    frozen_path=ROOT/'outputs/high_concentration_optimization_20261014/inner_selection_frozen.json'
    protected[str(frozen_path)]=sha(frozen_path);frozen=read(frozen_path)
    for fold,end in FOLDS.items():
        n=int(dates.le(end).sum())
        # The only target parser reads this fold's prefix; the all-years parser
        # above accesses Date exclusively.
        train=pd.read_csv(SOURCE,usecols=['PM25'],nrows=n,float_precision='round_trip')
        train['date']=dates.iloc[:n].to_numpy();folder=OLD/f'fold_{fold}'
        quota_path=folder/'quota_capped_inverse.json';inventory_path=folder/'eligible_training_clusters.csv'
        prep_path=folder/'fold_preprocessing.json';center_path=folder/'cluster_centers.csv'
        for p in [quota_path,inventory_path,prep_path,center_path]:protected[str(p)]=sha(p)
        quota=read(quota_path);inventory=pd.read_csv(inventory_path,float_precision='round_trip');prep=read(prep_path)
        ids=inventory.endpoint_id.to_numpy(int);labels=inventory.cluster.to_numpy(int)
        np.testing.assert_array_equal(ids,np.arange(7,n));eligible=train.iloc[ids].reset_index(drop=True)
        np.testing.assert_array_equal(eligible.date.to_numpy(),pd.to_datetime(inventory.date).to_numpy())
        assert eligible.date.max()==pd.Timestamp(end)
        y=eligible.PM25.to_numpy(float);qs=np.asarray(quota['quotas']);ni=np.asarray(quota['ap_counts'])
        nc=np.bincount(labels,minlength=len(qs));np.testing.assert_array_equal(nc,quota['eligible_counts'])
        np.testing.assert_array_equal(qs,allocate_with_caps(ni,int(quota['total']),exponent=1.,cap_multiplier=3.))
        assert int(qs.sum())==round(len(ids)*.05)
        cap=np.minimum(np.floor(3*ni).astype(int),int(qs.sum()));remaining=np.maximum(0,np.floor(3*ni).astype(int)-qs)
        scheme=frozen['decisions'][fold]['environment_history_26']['guarded']['spec']['scheme']
        assert scheme=='flat_8'
        real_weight=raw_tail_weights(y,scheme);real_weight/=real_weight.mean()
        season=(eligible.date.dt.month.to_numpy()%12)//3
        band=np.digitize(y,THRESHOLDS,right=True)
        for c in range(len(qs)):
            use=labels==c
            quota_rows.append(dict(fold=fold,cluster=c,AP_full_prefix_count=int(ni[c]),eligible_real_count=int(nc[c]),
                original_quota=int(qs[c]),combined_cap_3Ni=int(np.floor(3*ni[c])),remaining_combined_capacity=int(remaining[c]),
                original_class_at_cap=bool(qs[c]==np.floor(3*ni[c])),real_class_pm_mean=float(y[use].mean()),
                real_class_pm_minimum=float(y[use].min()),real_class_pm_maximum=float(y[use].max()),
                real_class_count_gt75=int((y[use]>75).sum()),real_class_count_gt150=int((y[use]>150).sum()),
                real_class_count_gt200=int((y[use]>200).sum()),class_moment_real_count_at_least10=bool(nc[c]>=10)))
        cells={}
        for i,key in enumerate(zip(season,labels,band)):cells.setdefault(tuple(int(v) for v in key),[]).append(i)
        cell_support={}
        for threshold in THRESHOLDS:
            episodes,episode_ids=episode_census(eligible.date,y,threshold)
            counts=dict(rows_with_at_least_two_cell_donors=0,rows_with_two_nonoverlap8_cell_anchors=0,
                        rows_with_two_distinct_episode_cell_donors=0,supported_nonoverlap8_cells=0,
                        strict_remaining_cap_supported_cells=0,strict_remaining_cap_supported_real_tail_rows=0)
            for (s,c,b),positions in cells.items():
                selected=np.asarray(positions,int);tail=selected[y[selected]>threshold]
                if not len(tail):continue
                d=eligible.date.iloc[tail];anchor8=anchors(d,8);nepisodes=len(np.unique(episode_ids[tail]))
                if len(tail)>=2:counts['rows_with_at_least_two_cell_donors']+=len(tail)
                if len(anchor8)>=2:
                    counts['rows_with_two_nonoverlap8_cell_anchors']+=len(tail);counts['supported_nonoverlap8_cells']+=1
                    if remaining[c]>0:
                        counts['strict_remaining_cap_supported_cells']+=1
                        counts['strict_remaining_cap_supported_real_tail_rows']+=len(tail)
                if nepisodes>=2:counts['rows_with_two_distinct_episode_cell_donors']+=len(tail)
                cell_rows.append(dict(fold=fold,threshold=threshold,season=['DJF','MAM','JJA','SON'][s],cluster=c,
                    concentration_band=b,tail_real_rows=len(tail),independent_episode_labels=nepisodes,
                    nonoverlap_full8_anchors=len(anchor8),original_quota=int(qs[c]),remaining_combined_class_capacity=int(remaining[c]),
                    supports_two_nonoverlap8_donors=len(anchor8)>=2))
            cell_support[threshold]={**episodes,**counts}
        fold_info[fold]=dict(train_end=end,n_train_prefix=n,n_eligible=len(y),original_generated_total=int(qs.sum()),
            train_peak=float(train.PM25.max()),eligible_real_peak=float(y.max()),
            quota_policy='inverse full-prefix AP Ni with cap3Ni, largest fractional remainder redistribution',
            capped_classes=[int(c) for c in np.flatnonzero(qs==np.floor(3*ni))],
            target_columns_read_only_to=end,episodes_and_anchors={str(t):cell_support[t] for t in THRESHOLDS})
        for seed in SEEDS:
            synthetic_path=folder/f'seed_{seed}/class_and_moments/final/synthetic.csv'
            completion_path=synthetic_path.with_name('quota_completion.csv')
            parent_quality=FIRST/f'fold_{fold}'/f'seed_{seed}/parent_epoch100/quality.json'
            for p in [synthetic_path,completion_path,parent_quality]:protected[str(p)]=sha(p)
            generated=pd.read_csv(synthetic_path,float_precision='round_trip');generated[joint.FULL_NAMES]=generated[joint.FULL_NAMES].astype(np.float32)
            completion=pd.read_csv(completion_path);np.testing.assert_array_equal(completion.requested,qs)
            np.testing.assert_array_equal(completion.accepted,qs)
            np.testing.assert_array_equal(np.bincount(generated.requested_cluster,minlength=len(qs)),qs)
            inferred=ex.classify_generated(generated,prep['selection']['selected'],pd.read_csv(center_path),prep['clustering'])
            np.testing.assert_array_equal(inferred,generated.assigned_cluster)
            actual=joint.accepted_physics(generated,train,int(qs.sum()));saved=read(parent_quality)
            assert actual['passed'] and saved['passed']
            for key in ['corr_pm_di','corr_pm_ri_proxy','generated_peak','peak_exceedance_rate']:
                assert np.isclose(actual[key],saved[key],rtol=0,atol=1e-10)
            quality_records.append(dict(fold=fold,seed=seed,**actual))
            fake_y=generated.PM25.to_numpy(float);context=generated.context_id.to_numpy(int)
            assert context.min()>=7 and context.max()<n
            source_y=train.PM25.iloc[context].to_numpy(float)
            for threshold in THRESHOLDS:
                r=y>threshold;g=fake_y>threshold;real_count=int(r.sum());fake_count=int(g.sum())
                expected=float(sum(qs[c]*(r[labels==c].sum()/nc[c]) for c in range(len(qs))))
                source_match=int((source_y[g]>threshold).sum());mass=float(real_weight[r].sum())
                rows.append(dict(fold=fold,seed=seed,threshold=threshold,real_train_prefix_n=n,eligible_real_n=len(y),
                    real_tail_count=real_count,real_tail_fraction=float(r.mean()),**cell_support[threshold],
                    generated_total=len(fake_y),generated_tail_count=fake_count,generated_tail_fraction=float(g.mean()),
                    expected_tail_count_under_same_class_quota=expected,
                    generated_over_quota_reference_count_ratio=float(fake_count/expected) if expected>0 else None,
                    generated_over_real_tail_fraction_ratio=float(g.mean()/r.mean()) if r.any() else None,
                    generated_tail_distinct_real_contexts=int(len(np.unique(context[g]))),
                    generated_tail_true_context_endpoint_above_threshold=source_match,
                    generated_tail_true_context_above_threshold_fraction=float(source_match/fake_count) if fake_count else None,
                    generated_tail_mean_PM_minus_real_context=float(np.mean(fake_y[g]-source_y[g])) if fake_count else None,
                    fake_each_row_weight=.25,fake_tail_weight_total=.25*fake_count,
                    real_flat8_normalized_tail_weight_total=mass,
                    fake_tail_mass_over_real_flat8_tail_mass_pct=float(.25*fake_count/mass*100) if mass else None,
                    generator_peak=float(fake_y.max()),training_peak_upper_bound=float(train.PM25.max()),original_physics_passed=True))
    table=pd.DataFrame(rows);table.to_csv(OUT/'tail_support_counts.csv',index=False)
    pd.DataFrame(quota_rows).to_csv(OUT/'class_quota_and_tail_support.csv',index=False)
    pd.DataFrame(cell_rows).to_csv(OUT/'season_AP_band_donor_coverage.csv',index=False)
    assert len(table)==36 and all(sha(path)==digest for path,digest in protected.items())
    audit=dict(verified=True,no_model_fit=True,no_generator_inference=True,no_validation_or_test_target_read=True,
        thresholds_fixed_in_parent_request=THRESHOLDS,thresholds_or_quotas_not_selected_from_validation=True,
        fold_training_prefix=fold_info,original_parent_physics_records=quality_records,
        physical_gate=dict(finite=True,domain='PM/MDA8/NO2/BLH/SLP/SSR/T2m/TP nonnegative; RH[0,100],TCC[0,1]',
            diffusion_global_Pearson_PM_DI_maximum=0.,chemistry_proxy_global_Pearson_PM_RI_minimum=0.,
            identities=dict(WS='hypot(U10,V10)',DI='BLH*WS',RI_proxy='NO2+MDA8'),
            identity_tolerances=dict(WS=1e-4,DI=.02,RI_proxy=.001),
            PM_upper_bound='largest representable float32 no greater than full real training-prefix peak',
            class_assignment='inferred AP=requested AP; per-class quota exact',
            generated_pm_std_minimum=1e-6,local_pool_or_merged_pool_needs_same_gate=True,
            interpretation='statistical DI/RI proxy priors, not complete chemical reaction or conservation constraints'),
        quota=dict(total='round(.05*Neligible)',class_weights='1/Ni from full training AP counts',
            capacity='floor(3Ni)',local_addition_without_changing_cap='remaining=max(0,3Ni-original_q)',
            class_sampling_real_row_weight='q_c/Neligible,c normalized over real eligible rows'),
        coverage_definitions=dict(episodes='consecutive supra-threshold eligible endpoint days; clipped to eligible period',
            history7_anchors='greedy chronological endpoints at least7days apart; histories[t-7,t) do not overlap',
            complete8_anchors='at least8days apart; full[t-7,t] blocks do not overlap',
            anchor_counts_are_not_effective_sample_size=True,generated_context_dates_are_not_new_observed_episodes=True),
        interpretation_scope='Training census identifies concentration count/weight/context support, not causal prediction-error attribution.',
        safe_local_design=dict(donor_match='same training-derived season, AP class and fixed concentration band',
            blocks='complete8days, one convex coefficient across all raw fields/days; prefer distinct episodes and nonoverlap8 anchors',
            recompute='WS/DI/RI at every step and all history26 lag statistics from the mixed first7days; last PM remains target only',
            checks='class assignment, original domains/peak/statistical DI/RI gates, group fidelity and combined capacity',
            capped_class_policy='use remaining3Ni capacity for addition; zero remaining implies replacement-only ablation if original quota is retained',
            extreme200_current_support='no supported nonoverlap8 donor cell with additional combined-cap space in any fold',
            formal_selection='inner-prefix AP/quota/donors/scales only; outer-fitted AP or G cannot be used to create inner-validation training augmentation',
            controls='original fixedG retained as baseline; matched duplicate/control needed; no validation-derived threshold or quota'),
        old_file_sha256=protected,source_code_sha256={name:sha(ROOT/name) for name in ['diagnose_tail_augmentation_design.py',
            'optimization_utils.py','full_environment_gan.py','run_class_consistency.py','class_consistency_losses.py']},
        created_at=datetime.now(timezone(timedelta(hours=8))).isoformat())
    (OUT/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    lines=['真实/生成日数（阈值依次为>75、>115、>150、>200，单位μg/m³）：','',
           '|训练折|真实日数|原GAN三种子范围|>75合成/真实尾部权重|>150合成/真实尾部权重|',
           '|---|---|---|---|---|']
    for fold in FOLDS:
        r=table[table.fold.eq(fold)];real='/'.join(str(int(r[r.threshold.eq(t)].real_tail_count.iloc[0])) for t in THRESHOLDS)
        fake=[]
        for t in THRESHOLDS:
            values=r[r.threshold.eq(t)].generated_tail_count;fake.append(str(int(values.min())) if values.min()==values.max() else f'{int(values.min())}–{int(values.max())}')
        ranges=[]
        for t in [75.,150.]:
            values=r[r.threshold.eq(t)].fake_tail_mass_over_real_flat8_tail_mass_pct
            ranges.append(f'{values.min():.3f}%' if np.isclose(values.min(),values.max()) else f'{values.min():.3f}–{values.max():.3f}%')
        lines.append(f'|{fold}|{real}|{"/".join(fake)}|{ranges[0]}|{ranges[1]}|')
    lines.extend(['','现有GAN的高浓度数和同AP配额参考基本相符，不能直接归为“没有生成高值”。但每行合成权重0.25下，>75尾部只增加约1.1%的真实flat8归一化尾部权重；生成数量、训练影响和联合时序支持是三个不同问题。只凭此统计不能判定回归误差的因果来源。',
        '', '>200三折都仅5个真实日、4个连续episode、4个完整8日不重叠anchor；原GAN的多条高值来自少数真实context，不能当新增独立过程。',
        '', '>150在同季/AP/浓度段内有两条非重叠8日donor且尚有3Ni剩余额度的真实行，主/2020/2021为36/27/29行，分别对应5/4/5个cell。>200符合全部条件且可额外增加的cell均为0：可配对的极稀类别已耗满原3Ni额度。',
        '', '可先做75–200范围的训练期完整8日凸混合：两donor同季、同AP、同浓度段，尽量来自不同episode；对整个8日块用同一混合系数，逐日重算WS、DI、RI，history26必须从混合前7日重建。保留原物化、峰值和类分配验收。>200若严格保留原配额，只适合类内替换式对照，不宜继续往已满类额外加行。',
        '', '形式实验的donor、AP、配额与标准化须只用每个内层训练前缀，不能把完整外层训练拟合的AP或G移入内层选参。保留原GAN基线并配置匹配重复采样对照；任何增量扩充和合成权重变更须明确列为新策略。',
        '', '全程未读取验证/测试浓度标签，未训练或更改旧文件。7/8日anchor只是保守覆盖计数，不是正式有效样本量。'])
    (OUT/'简短结论.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(table[['fold','seed','threshold','real_tail_count','real_tail_episodes','full8_nonoverlap_greedy_anchor_count',
        'generated_tail_count','generated_tail_distinct_real_contexts','fake_tail_mass_over_real_flat8_tail_mass_pct']].to_string(index=False),flush=True)


if __name__=='__main__':main()
