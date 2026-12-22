"""Score all frozen joint-GAN candidates without selecting dates/seeds/checkpoints."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import forecast_joint_segments_20261026 as d

def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def evaluate():
    assert d.js(d.OUT/'completion.json')['completed']
    pred=pd.read_csv(d.OUT/'predictions_full_calendar.csv',dtype={'fold':str},float_precision='round_trip')
    metrics=[];events=[];fixed=[];maxima=[]
    scopes={'all_available':'evaluable','complete24':'complete24','common834':'common834'}
    for (seed,arm),whole in pred.groupby(['seed','arm']):
        for fold,g in [('pooled',whole)]+list(whole.groupby('fold')):
            g=g.sort_values('date');key=dict(seed=int(seed),arm=arm,fold=str(fold))
            for scope,col in scopes.items():
                mask=g[col].to_numpy(bool);score=g.predicted_pm25.to_numpy().copy();score[~mask]=np.nan
                m,ev=d.prior.daily.evaluate_calendar(g.date.to_numpy(),g.reference_pm25.to_numpy(),score,mask)
                metrics.append(dict(**key,scope=scope,**m));events.extend(dict(**key,scope=scope,**e) for e in ev)
            if fold!='pooled':
                available=g[g.evaluable & g.reference_pm25.notna()]
                if len(available):
                    r=available.loc[available.reference_pm25.idxmax()];w=g[g.predicted_pm25.notna()];p=w.loc[w.predicted_pm25.idxmax()]
                    maxima.append(dict(**key,reference_max_date=r.date,reference_max=float(r.reference_pm25),prediction_at_reference_max=float(r.predicted_pm25),predicted_max_date=p.date,predicted_max=float(p.predicted_pm25),global_max_offset_days=(pd.Timestamp(p.date)-pd.Timestamp(r.date)).days))
        whole=whole.sort_values('date')
        for date in d.prior.rec.ANCHORS:
            r=whole[whole.date==date].iloc[0];q=pd.Timestamp(date);lo=str((q-pd.Timedelta(days=5)).date());hi=str((q+pd.Timedelta(days=5)).date())
            w=whole[whole.date.between(lo,hi)&whole.predicted_pm25.notna()];p=w.loc[w.predicted_pm25.idxmax()];known=np.isfinite(r.reference_pm25)
            fixed.append(dict(seed=int(seed),arm=arm,anchor_date=date,reference_at_anchor=float(r.reference_pm25),prediction_at_anchor=float(r.predicted_pm25),window_max_prediction_date=p.date,window_max_prediction=float(p.predicted_pm25),window_max_offset_from_anchor_days=(pd.Timestamp(p.date)-q).days if known else np.nan,reference_anchor_available=bool(known),definition='fixed +/-5d diagnostic; not event-matched timing'))
    met=pd.DataFrame(metrics);met.to_csv(d.OUT/'metrics.csv',index=False);pd.DataFrame(events).to_csv(d.OUT/'events.csv',index=False);pd.DataFrame(fixed).to_csv(d.OUT/'fixed_five_peaks.csv',index=False);pd.DataFrame(maxima).to_csv(d.OUT/'global_maxima.csv',index=False)
    pooled=met[(met.fold=='pooled')&(met.scope=='all_available')]
    pooled.groupby('arm').mean(numeric_only=True).to_csv(d.OUT/'mean_seed_metrics.csv');pooled.to_csv(d.OUT/'three_seed_metrics.csv',index=False)
    banks=d.js(d.OUT/'all_qualifications.json');checks=[]
    for seed in d.SEEDS:
        subset=pooled[pooled.seed==seed].set_index('arm');a=subset.loc['GAN_phys']
        for baseline in ['real_compact','GAN_no_cov','D_phys']:
            b=subset.loc[baseline]
            flags=dict(all_gain2pct=bool(a.rmse_all<=.98*b.rmse_all),high_gain5pct=bool(a.rmse_high<=.95*b.rmse_high),ordinary_no_over1pct=bool(a.rmse_clean<=1.01*b.rmse_clean),misses_not_worse=bool(a.n_missed_events<=b.n_missed_events),false_not_worse=bool(a.n_false_predicted_events<=b.n_false_predicted_events),timing_not_worse=bool(a.matched_peak_time_mae<=b.matched_peak_time_mae))
            ma=met[(met.scope=='all_available')&(met.fold!='pooled')&(met.seed==seed)]
            fa=ma[ma.arm=='GAN_phys'].set_index('fold');fb=ma[ma.arm==baseline].set_index('fold')
            flags['no_fold_high_over5pct_worse']=bool((fa.rmse_high<=1.05*fb.rmse_high).all())
            checks.append(dict(seed=seed,baseline=baseline,**flags,passed=all(flags.values())))
    allqual=all(q['qualified'] for q in banks if q['route']=='phys');alltrigger=all(q['strict_trigger'] for q in banks if q['route']=='phys')
    dump(d.OUT/'adoption_decision.json',dict(strict_policy_adopted=False,all_physics_banks_qualified=allqual,all_folds_AP_triggered=alltrigger,mechanism_adopted=bool(allqual and all(v['passed'] for v in checks)),strict_synthetic_rows=sum(q['strict_admitted_rows'] for q in banks if q['route']=='phys'),reason='APthreshold not reached: strictpolicy isrealonly; anyqualifiedGAN isforcedmechanismablation',checks=checks))
    # Recompute frozen old predictions on exactly the compact eligibility mask.
    old=pd.read_csv(d.prior.OUT/'predictions_full_calendar.csv',dtype={'fold':str},float_precision='round_trip')
    cohort=pred[(pred.seed==42)&(pred.arm=='real_compact')][['date','evaluable','complete24','common834','reference_pm25']]
    oldrows=[]
    for arm in ['OLD_PM3h','ENV_BLOCK6']:
        g=old[old.arm==arm].drop(columns=['evaluable','complete24','common834'],errors='ignore').merge(cohort,on='date',suffixes=('_old','')).sort_values('date')
        np.testing.assert_allclose(g.reference_pm25_old,g.reference_pm25,rtol=0,atol=1e-12,equal_nan=True)
        for scope,col in scopes.items():
            mask=g[col].to_numpy(bool);score=g.predicted_pm25.to_numpy().copy();score[~mask]=np.nan
            m,_=d.prior.daily.evaluate_calendar(g.date.to_numpy(),g.reference_pm25.to_numpy(),score,mask);oldrows.append(dict(arm=arm,scope=scope,**m))
    pd.DataFrame(oldrows).to_csv(d.OUT/'old_models_on_compact_common_dates.csv',index=False)
    dump(d.OUT/'evaluation_complete.json',dict(completed=True,all_seed_arm_groups=len(pooled),metric_groups=len(met),fixed_peak_rows=len(fixed),global_maxima_rows=len(maxima),new_fits=0,outer_test_accessed=False,primary_n=int(pred[(pred.seed==42)&(pred.arm=='real_compact')].evaluable.sum()),interpretation='compactinput andcompacttraining differ fromprior69/90feature routes; gainnotattributabletoGANwithoutsamecompactcontrol',real_compact_seeds='onefixedseed42HGB per fold; sharedpredictions labelled3 times only forpairedGANcomparisons'))
    report(pooled,banks,pd.DataFrame(oldrows))
    bottlenecks()
    print(pooled[['seed','arm','n','rmse_all','rmse_high','rmse_clean']].to_string(index=False) if 'n' in pooled else pooled[['seed','arm','rmse_all','rmse_high','rmse_clean']].to_string(index=False),flush=True)

def report(pooled,banks,oldrows):
    out=d.OUT/'report';out.mkdir(exist_ok=True)
    reasons={'quota_incomplete':0,'future_mean_shift':0,'history_mean_shift':0,'withinclass_spread':0,'DI_direction':0,'RI_direction':0}
    lines=['# 联合历史—未来片段物化GAN：2026-10-26','',
      '本轮独立训练18个生成器，历史X与未来状态联合生成。未来环境仅作训练标签，推理不读取目标日真实值。AP三折B均≥0.6，严格专利门槛均未触发，严格策略新增0行；下列GAN仅为预先规定的强制机制消融。','',
      '## 全部生成库资格','',
      '|折|seed|路线|接受/请求|配额完整|未来均值最大z|历史均值最大z|类内PM标准差比|DI协方差|RI协方差|合格|机制纳入|严格纳入|',
      '|---|---:|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|']
    fmt=lambda x:'—' if x is None or not np.isfinite(x) else f'{x:.3f}'
    for q in banks:
        lines.append('|'+str(q['fold'])+'|'+str(q['seed'])+'|'+q['route']+'|'+f"{q['accepted']}/{q['requested']}"+'|'+str(q['quota_complete'])+'|'+'|'.join(fmt(q.get(k)) for k in ['mean_max_standardized_error','input_mean_max_standardized_error','withinclass_PM_std_ratio','natural_cov_DI','natural_cov_RI'])+'|'+str(q['qualified'])+'|'+str(q['mechanism_admitted_rows'])+'|'+str(q['strict_admitted_rows'])+'|')
        reasons['quota_incomplete']+=not q['quota_complete'];reasons['future_mean_shift']+=q.get('mean_max_standardized_error',float('inf'))>.5;reasons['history_mean_shift']+=q.get('input_mean_max_standardized_error',float('inf'))>.5
        reasons['withinclass_spread']+=not .5<=q.get('withinclass_PM_std_ratio',float('inf'))<=2;reasons['DI_direction']+=q.get('natural_cov_DI',float('inf'))>.01;reasons['RI_direction']+=q.get('natural_cov_RI',-float('inf'))<-.01
    phy=[q for q in banks if q['route']=='phys'];no=[q for q in banks if q['route']=='no_cov']
    lines+=['',f"物化库合格{sum(q['qualified'] for q in phy)}/9，关闭协方差库合格{sum(q['qualified'] for q in no)}/9。失败项可重叠，不能相加视为失败库数。",'',
      '|失败项|库数/18|','|---|---:|']+[f'|{k}|{int(v)}|' for k,v in reasons.items()]
    lines+=['','## 相同1035个可预测参考日的每seed结果','',
      '|seed|方案|整体RMSE|高值RMSE|普通日RMSE|漏报|误报|匹配峰时MAE/天|','|---|---|---:|---:|---:|---:|---:|---:|']
    keys=['rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events','matched_peak_time_mae']
    for r in pooled.sort_values(['seed','arm']).itertuples():lines.append('|'+str(r.seed)+'|'+r.arm+'|'+'|'.join(fmt(getattr(r,k)) for k in keys)+'|')
    lines+=['','真实compact每折仅训练一个seed42确定性HGB，三个seed标签共享其预测，用于与各GAN配对。整库失败的GAN及重复臂复用同一真实模型，不能把相同分数说成三次独立新训练均成功。实际模型路径、SHA和训练数据ID见fit_ledger.json。','',
      '## 旧模型在相同1035日上的参考','',
      '|方案|整体RMSE|高值RMSE|普通日RMSE|漏报|误报|匹配峰时MAE/天|','|---|---:|---:|---:|---:|---:|---:|']
    for r in oldrows[oldrows.scope=='all_available'].itertuples():lines.append('|'+r.arm+'|'+'|'.join(fmt(getattr(r,k)) for k in keys)+'|')
    lines+=['','旧模型与新compact在输入维数、历史长度和训练子群上不同，以上仅为同日期参考。GAN增益必须与本轮真实compact、关闭协方差和配额重复配对比较。','',
      '## 方法与核验范围','',
      '历史12维是三城截至发布前3小时的最近24小时四段均值；历史6环境原始量来自D−2，另加已知日期sin/cos。联合GAN生成历史18维及未来4PM段+6环境；未来DI/RI从同日原始量重算，并计算原方向软协方差。未来日均固定为4段均值。详细协议在protocol_before_training.json与pretraining_input_gate_amendment.json。',
      '训练前审查发现2019-08-31最新24小时compact不可用，原1036日缩为1035个共同日期，保留无预测记录。complete24/common834均与compact历史可用性相交，904/834敏感性及各折指标见metrics.csv。目标缺失不影响推理，不补造2019-09-21参考。',
      '资格采用真实AP类频率重加权，生成历史必须与真实X不同，并满足历史及完整联合最近邻支持；任一整库门槛失败即0行回退，不放宽补跑。所有18个检查点、候选、条件IDs、噪声和首合格选择都保留。独立审计由另一脚本重建目标/历史、验收和保存模型预测。','',
      '## 结论边界','',
      'B未触发意味着严格主线没有扩充；强制机制试验必须保持此身份。资格不合格时本轮没有可归因的GAN预测增益。即使个别库合格，也须以固定采用判据比较全部seed和折，不能选择一个有利库替代完整结论。',
      'RI=日NO₂+MDA8是混合统计代理，非守恒量。3小时发布时间、档案时区和上游天气CTGAN范围未核实。开发年份已多次使用，所有结果均不等于独立泛化证明；没有读取2021-02-21后数值。',
      '', '采用结论详见adoption_decision.json；真实/预测逐日值见predictions_full_calendar.csv；固定5个日期和每折最高峰见fixed_five_peaks.csv、global_maxima.csv。']
    (out/'本轮结论.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');dump(out/'failure_counts.json',{k:int(v) for k,v in reasons.items()})

def bottlenecks():
    """Post-fit explanatory counts only; cannot change admission or refit any bank."""
    rows=[];classes=[]
    for fold in d.prior.daily.FOLDS:
        fd=d.OUT/f'fold_{fold[0]}';b,meta,ap=d.bundle(fd);ss=(b['raw']-b['minimum'])/b['span'];nclass=len(b['quotas'])
        nx=d.NearestNeighbors(n_neighbors=1).fit(ss[:,:18]);nj=d.NearestNeighbors(n_neighbors=1).fit(ss)
        for seed in d.SEEDS:
            for route in ['no_cov','phys']:
                with np.load(fd/f'seed_{seed}'/route/'generation.npz') as z:
                    a=z['candidate_joint'];req=np.repeat(z['quota_requested_classes'],64);accepted=z['requested_class'];original=z['candidate_pass']
                scaled=(a-b['minimum'])/b['span']
                with d.torch.no_grad():assigned=ap.similarity(d.future_state(d.torch.tensor(a,dtype=d.torch.float32))).argmax(1).numpy()
                dx=nx.kneighbors(scaled[:,:18])[0][:,0];dj=nj.kneighbors(scaled)[0][:,0]
                gates={'finite':np.isfinite(a).all(1),'all28_training_range':((scaled>=-1e-6)&(scaled<=1+1e-6)).all(1),'AP_class':assigned==req,'new_history_X':dx>1e-6,'history_NN_support':dx<=meta['input_NN_max'],'joint_NN_support':dj<=meta['joint_NN_max']}
                cum=np.ones(len(a),bool)
                for gate,ok in gates.items():
                    cum &= ok;rows.append(dict(fold=fold[0],seed=seed,route=route,gate=gate,candidate_n=len(a),standalone_pass=int(ok.sum()),cumulative_pass=int(cum.sum())))
                assert np.array_equal(cum,original)
                counts=np.bincount(accepted,minlength=nclass);realcounts=np.bincount(b['labels'],minlength=nclass)
                for k in range(nclass):
                    want=b['quotas'][k];idx=req==k
                    classes.append(dict(fold=fold[0],seed=seed,route=route,AP_class=k,real_n=int(realcounts[k]),quota=int(want),accepted=int(counts[k]),shortfall=int(want-counts[k]),candidate_n=int(idx.sum()),all_gate_pass=int(cum[idx].sum()),range_pass=int(gates['all28_training_range'][idx].sum()),AP_match=int(gates['AP_class'][idx].sum())))
    pd.DataFrame(rows).to_csv(d.OUT/'report/candidate_gate_bottlenecks.csv',index=False);pd.DataFrame(classes).to_csv(d.OUT/'report/class_quota_shortfalls.csv',index=False)

if __name__=='__main__':evaluate()
