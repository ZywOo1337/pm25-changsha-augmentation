"""Read-only audit / extraction of the fixed-100, same-day figure data."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent / 'outputs'
N = BASE / 'natural_reference_20261014'
T = BASE / 'correlation_threshold_gan_20261014'
OUT = BASE / 'clean_figures_20261014' / 'data_audit'
OUT.mkdir(parents=True, exist_ok=True)
sources = {}

def read(path):
    sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return pd.read_csv(path)

nm = read(N/'validation_metrics.csv')
old = read(N/'reference_gan_metrics.csv')
ref = read(N/'reference_metrics.csv')
tm = read(T/'validation_metrics.csv')
tref = read(T/'reference_metrics.csv')
tns = read(T/'three_seed_prediction_summary.csv')
nns = read(N/'three_seed_prediction_summary.csv')

nm = nm[nm.checkpoint_strategy.eq('final')].copy()
old = old[old.checkpoint_strategy.eq('final')].copy()
tm = tm[tm.checkpoint_strategy.eq('final')].copy()
ref['profile'] = np.where(ref.role.eq('no_augmentation'), 'real_only', 'bootstrap_0.30')
ref['checkpoint_strategy'] = 'final'
tm['profile'] = 'threshold_0.20'
tref['profile'] = np.where(tref.role.eq('no_augmentation'), 'real_only', 'bootstrap_0.20')
tref['checkpoint_strategy'] = 'final'
tboot = tref[tref.profile.eq('bootstrap_0.20')].copy()
# The no-augmentation reference is the same cohort and same saved model results.
identity_cols = ['fold','seed','kind']
joined = ref[ref.profile.eq('real_only')].merge(tref[tref.profile.eq('real_only')],on=identity_cols,suffixes=('_n','_t'),validate='one_to_one')
for c in ['n','n_pollution','rmse_all','rmse_pollution','bias_pollution']:
    assert np.max(np.abs(joined[c+'_n']-joined[c+'_t'])) < 1e-10, c

cols = ['fold','seed','profile','kind','n','n_pollution','rmse_all','rmse_pollution','bias_pollution']
perseed = pd.concat([ref[cols],old[cols],nm[cols],tm[cols],tboot[cols]],ignore_index=True)
assert not perseed.duplicated(['fold','seed','profile','kind']).any()
for fold, g in perseed.groupby('fold'):
    assert g['n'].nunique()==1 and g['n_pollution'].nunique()==1
for key,g in perseed.groupby(['fold','profile','kind']):
    assert set(g.seed)=={42,2026,3407}, key

summary = perseed.groupby(['fold','profile','kind'],as_index=False).agg(
    n=('n','first'),n_pollution=('n_pollution','first'),seed_count=('seed','count'),
    rmse_all_mean=('rmse_all','mean'),rmse_all_std=('rmse_all','std'),
    rmse_pollution_mean=('rmse_pollution','mean'),rmse_pollution_std=('rmse_pollution','std'),
    bias_pollution_mean=('bias_pollution','mean'),bias_pollution_std=('bias_pollution','std'))
real = summary[summary.profile.eq('real_only')][['fold','kind','rmse_all_mean','rmse_pollution_mean']]
summary = summary.merge(real,on=['fold','kind'],suffixes=('','_real'),validate='many_to_one')
for metric in ['rmse_all','rmse_pollution']:
    summary[metric+'_change_pct']=(summary[metric+'_mean']/summary[metric+'_mean_real']-1)*100
    summary[metric+'_relative_sd_pct']=summary[metric+'_std']/summary[metric+'_mean_real']*100

# Check recomputed means and sample SDs against both saved reporting summaries.
max_error = 0.0
for reports, armcolumn, names in [(nns,'profile',{'bootstrap':'bootstrap_0.30'}),
                                (tns,'comparison_arm',{'matched_bootstrap_0.20':'bootstrap_0.20','threshold_0.30':'original_direction_baseline'})]:
    reports = reports[reports.checkpoint_strategy.eq('final')].copy()
    reports['profile']=reports[armcolumn].replace(names)
    merged=summary.merge(reports,on=['fold','profile','kind'],suffixes=('_calc','_report'),validate='one_to_one')
    assert len(merged)==len(reports)
    for c in ['rmse_all_mean','rmse_all_std','rmse_pollution_mean','rmse_pollution_std']:
        delta=np.max(np.abs(merged[c+'_calc']-merged[c+'_report']))
        assert delta < 1e-10, (c,delta)
        max_error=max(max_error,float(delta))

fidelity = read(N/'accepted_bucket_fidelity.csv')
fidelity=fidelity[fidelity.checkpoint_strategy.eq('final')].copy()
fidelity_summary=fidelity.groupby(['fold','profile','bucket','field'],as_index=False).agg(
    seed_count=('seed','count'),within_std_ratio_mean=('within_std_ratio','mean'),
    within_std_ratio_std=('within_std_ratio','std'),
    finite_quota_std_ratio_mean=('within_std_ratio_vs_finite_quota_expected_bootstrap','mean'),
    finite_quota_std_ratio_std=('within_std_ratio_vs_finite_quota_expected_bootstrap','std'),
    mean_shift_mean=('quota_weighted_mean_shift','mean'),mean_shift_std=('quota_weighted_mean_shift','std'),
    absolute_class_mean_shift_mean=('quota_weighted_absolute_class_mean_shift','mean'),
    absolute_class_mean_shift_std=('quota_weighted_absolute_class_mean_shift','std'),
    bucket_quota_fraction=('bucket_quota_fraction','first'),
    all_classes_represented=('bucket_all_classes_represented','all'))
assert (fidelity_summary.seed_count==3).all()

nq=read(N/'accepted_quality.csv');oq=read(N/'reference_gan_quality.csv');tq=read(T/'accepted_quality.csv')
nq=nq[nq.checkpoint_strategy.eq('final')].copy()
oq=oq[oq.checkpoint_strategy.eq('final')].copy()
tq=tq[tq.checkpoint_strategy.eq('final')].copy()
oq['original_physics_passed']=oq.passed
oq['reference_constraint_passed']=np.nan
tq['profile']='threshold_0.20'
tq['original_physics_passed']=tq.passed
tq['reference_constraint_passed']=np.nan
quality=pd.concat([nq,oq,tq],ignore_index=True)
quality_cols=['fold','seed','profile','n_generated','quota_complete','finite','original_physics_passed','reference_constraint_passed','corr_pm_di','corr_pm_ri_proxy']
quality=quality[quality_cols]
assert not quality.duplicated(['fold','seed','profile']).any()
qualification=quality.groupby('profile',as_index=False).agg(
    generation_count=('seed','count'),quota_complete_count=('quota_complete','sum'),
    original_constraint_count=('original_physics_passed','sum'),
    reference_constraint_count=('reference_constraint_passed','sum'),
    reference_constraint_applicable_count=('reference_constraint_passed','count'))
assert (qualification.generation_count==9).all()

incumbent=read(N/'incumbent_inverse_R2_context.csv')
incumbent=incumbent[(incumbent.checkpoint_strategy.eq('training_selected'))&incumbent.role.eq('covariance_gan')&incumbent.reconstruction_weight.eq(2)].copy()
incumbent_summary=incumbent.groupby(['fold','kind'],as_index=False).agg(seed_count=('seed','count'),rmse_all_mean=('rmse_all','mean'),rmse_all_std=('rmse_all','std'),rmse_pollution_mean=('rmse_pollution','mean'),rmse_pollution_std=('rmse_pollution','std'))
assert (incumbent_summary.seed_count==3).all()

for name,data in [('prediction_perseed',perseed),('prediction_summary',summary),('fidelity_perseed',fidelity),('fidelity_summary',fidelity_summary),('qualification_perseed',quality),('qualification_summary',qualification),('incumbent_context',incumbent_summary)]:
    data.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')

natcomplete=json.loads((N/'natural_reference_complete.json').read_text(encoding='utf-8'))
thcomplete=json.loads((T/'correlation_threshold_gan_complete.json').read_text(encoding='utf-8'))
support=nq[['fold','seed','profile','natural_reference_support_fraction','natural_reference_effective_sample_size']]
assert support.natural_reference_support_fraction.eq(1.0).all()
support.to_csv(OUT/'natural_reference_support.csv',index=False,encoding='utf-8-sig')
result={'prediction_summary':summary.to_dict(orient='records'),'fidelity_summary':fidelity_summary.to_dict(orient='records'),'qualification_summary':qualification.to_dict(orient='records'),'incumbent_context':incumbent_summary.to_dict(orient='records'),
 'audit':{'passed':True,'maximum_summary_difference':max_error,'new_gans':natcomplete['new_gans']+thcomplete['new_gans'],'new_prediction_fits':natcomplete['new_prediction_fits']+thcomplete['new_prediction_fits'],'latest_original_test_scores':0,'natural_reference_support_fraction_min':float(support.natural_reference_support_fraction.min()),'cohorts':perseed.groupby('fold')[['n','n_pollution']].first().to_dict(orient='index'),
 'notes':['固定 epoch100；各点为三种子均值，误差线为样本标准差。','污染日按真实 PM25>75；同折所有方案为相同验证样本。','自然参考 RI 及稀疏均值沿用 0.30 AP 划分；0.20 改变 AP 类别和配额。','原生成分布资格与自然参考资格分开显示；新参考通过不等于原约束通过。','逆频率 R2 旧候选仅作单独背景比较，配额及选模策略不同。','本轮自然参考最终生成集包含所有训练端点类别，支持比例为 1；后续零配额类别不能用重要性权重恢复。','已反复使用的时间验证；并非独立盲测。']},'source_sha256':sources}

# Cohort audit only: compare saved dates and observations, never compute new scores.
cohort_rows=[]
for root in [N,T,BASE/'class_consistency_20261013']:
    for path in root.glob('fold_*/seed_*/**/predictions_*.csv'):
        if '/training_selected/' in path.as_posix():
            continue
        if root.name=='class_consistency_20261013' and '/class_and_moments/final/' not in path.as_posix():
            continue
        observed=pd.read_csv(path,usecols=['date','observed_pm25'])
        fold=next(p[5:] for p in path.parts if p.startswith('fold_'))
        canonical='\n'.join(f'{d}|{float(y).hex()}' for d,y in observed.itertuples(index=False,name=None))
        cohort_rows.append({'path':str(path),'fold':fold,'n':len(observed),'n_pollution':int((observed.observed_pm25>75).sum()),'date_first':observed.date.iloc[0],'date_last':observed.date.iloc[-1],'observed_cohort_sha256':hashlib.sha256(canonical.encode()).hexdigest()})
cohort_audit=pd.DataFrame(cohort_rows)
assert (cohort_audit.groupby('fold').observed_cohort_sha256.nunique()==1).all()
cohort_audit.to_csv(OUT/'saved_observation_cohort_audit.csv',index=False,encoding='utf-8-sig')
result['audit']['saved_prediction_cohort_files_checked']=len(cohort_audit)
result['audit']['date_observation_cohorts_identical_within_fold']=True
(OUT/'compact_figure_data.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result['audit'],ensure_ascii=False,indent=2))
print(summary[summary.kind.eq('svr')][['fold','profile','rmse_all_mean','rmse_pollution_mean']].to_string(index=False))
