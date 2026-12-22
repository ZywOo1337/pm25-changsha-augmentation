"""Explain frozen candidate rejections, without fitting or changing acceptance."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'outputs/seasonal_hybrid_pilot_20261017'
OUT=ROOT/'diagnostics/seasonal_candidate_failures_20261017'
HASHES={}


def tracked(path):
    HASHES[str(path.resolve())]=hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    tracked(Path(__file__).resolve())
    meta=json.loads(tracked(RUN/'gan_metadata.json').read_text(encoding='utf-8'))
    names=meta['full_names']
    with np.load(tracked(RUN/'gan_training_bundle.npz')) as z:
        bundle={k:z[k].copy() for k in z.files}
    failures=[];variables=[];summary=[]
    for seed in [42,2026,3407]:
        with np.load(tracked(RUN/f'shared/seed_{seed}/candidate_plan.npz')) as z:plan={k:z[k].copy() for k in z.files}
        for arm in ['C','D','E','F']:
            with np.load(tracked(RUN/f'generation/seed_{seed}/arm_{arm}/candidate_audit.npz')) as z:a={k:z[k].copy() for k in z.files}
            raw=a['raw'];source=a['source_positions'];n=len(plan['source_positions']);trials=len(raw)//n
            delta=raw-bundle['previous_full'][source]
            delta[:,0]=np.log1p(np.maximum(raw[:,0],0))-np.log1p(bundle['previous_full'][source,0])
            low=delta<bundle['bounds_lo']-bundle['tolerance']
            high=delta>bundle['bounds_hi']+bundle['tolerance']
            bad=low|high
            np.testing.assert_array_equal((~bad.any(1)),a['history'])
            static=a['finite']&a['domain']&a['identities']&a['peak']
            eligible=static&a['AP']
            np.testing.assert_array_equal(eligible&a['history'],a['accepted'])
            missing=np.flatnonzero(a['chosen_trial']<0)
            for j,name in enumerate(names):
                variables.append(dict(seed=seed,arm=arm,variable=name,
                    rejected_low=int(low[:,j].sum()),rejected_high=int(high[:,j].sum()),
                    rejected_given_static_AP=int((bad[:,j]&eligible).sum()),
                    training_delta_low=float(bundle['bounds_lo'][j]),training_delta_high=float(bundle['bounds_hi'][j]),
                    measure='log1p(PM) difference' if j==0 else 'raw day difference'))
            causes={'no_static_candidate':0,'no_AP_candidate_after_static':0,'history_after_static_AP':0}
            for slot in missing:
                sl=slice(slot*trials,(slot+1)*trials)
                good_indices=np.flatnonzero(eligible[sl])
                cause='no_static_candidate' if not static[sl].any() else 'no_AP_candidate_after_static' if not len(good_indices) else 'history_after_static_AP'
                causes[cause]+=1
                counts=bad[sl][good_indices].sum(0) if len(good_indices) else np.zeros(21,int)
                order=np.argsort(-counts,kind='stable')
                descriptions=[f'{names[j]}:{int(counts[j])}/{len(good_indices)}' for j in order if counts[j]]
                pos=int(plan['source_positions'][slot]);context=int(plan['context_ids'][slot])
                failures.append(dict(seed=seed,arm=arm,slot=int(slot),requested_AP=int(plan['requested_AP'][slot]),
                    source_position=pos,context_id=context,source_date=str((pd.Timestamp('2015-03-01')+pd.Timedelta(days=context)).date()),
                    source_current_PM=float(bundle['train_full'][pos,0]),source_previous_PM=float(bundle['previous_full'][pos,0]),
                    season='Oct_Mar' if plan['seasons'][slot,0] else 'Apr_Sep',
                    n_trials=trials,n_static=int(static[sl].sum()),n_static_AP=int(eligible[sl].sum()),
                    n_history=int(a['history'][sl].sum()),disjoint_failure_stage=cause,
                    history_violations_given_static_AP='; '.join(descriptions),
                    candidate_PM_mean=float(raw[sl,0].mean()),candidate_PM_std=float(raw[sl,0].std()),
                    candidate_PM_min=float(raw[sl,0].min()),candidate_PM_max=float(raw[sl,0].max())))
            reference=bundle['train_full'][source]
            normalized_error=(raw-reference)/bundle['span']
            summary.append(dict(seed=seed,arm=arm,n_slots=n,n_accepted=n-len(missing),n_missing=len(missing),
                unique_failed_contexts=int(len(np.unique(plan['context_ids'][missing]))),
                total_candidates=len(raw),static_AP_candidates=int(eligible.sum()),
                PM_MAE_to_source_endpoint=float(np.abs(raw[:,0]-reference[:,0]).mean()),
                env_normalized_RMSE_to_source_endpoint=float(np.sqrt(np.mean(normalized_error[:,1:]**2))),
                mean_slot_PM_noise_std=float(raw[:,0].reshape(n,trials).std(1).mean()),**causes))
    pd.DataFrame(failures).to_csv(OUT/'failed_slot_diagnostics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(variables).to_csv(OUT/'history_rejections_by_variable.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(summary).to_csv(OUT/'failure_stage_summary.csv',index=False,encoding='utf-8-sig')
    for path,digest in HASHES.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    f=pd.DataFrame(failures)
    lines=['# 固定候选拒绝诊断','',
        '本轮零拟合，只读取已冻结训练数组与候选。未改变验收、未追加噪声或更换来源，未使用验证误差选择门槛。', '',
        '全部12个GAN都完成训练，但没有一个完成109个固定槽位的完整验收。主要候选F为105、102、105个，不完整池按协议没有进入预测训练。因此不能报告F的高值或峰时改善，也不能据此认定分层物化方法预测无效。','',
        '|seed|臂|接受/109|缺少|无静态候选|静态后无AP匹配|静态/AP后历史范围失败|失败来源数|',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        lines.append(f"|{r['seed']}|{r['arm']}|{r['n_accepted']}|{r['n_missing']}|{r['no_static_candidate']}|{r['no_AP_candidate_after_static']}|{r['history_after_static_AP']}|{r['unique_failed_contexts']}|")
    lines+=['','这里的阶段统计互斥，合计等于缺少槽位；逐变量拒绝计数可以重叠，不能直接相加为失败条数。', '',
        'F缺少槽位的具体历史变量：','']
    for _,r in f[f.arm=='F'].iterrows():
        lines.append(f"- seed{r.seed} 槽位{r.slot}，来源{r.source_date}，静态/AP合格{r.n_static_AP}/64：{r.history_violations_given_static_AP or r.disjoint_failure_stage}。")
    lines+=['','训练日变化的最小/最大值是经验覆盖范围，不是物理定律。一个候选超出这些范围，不自动等于化学不合理；候选通过全部范围，也不能认证真实过程相容性。源context配对与来源真实终点的距离同样只是描述，不能作为生成样本必须逐点复原真实终点的目标。','',
        '不能在看到失败后悄悄删除难槽位、加噪声、放宽范围再称同一实验成功。若继续，应另立新协议，先检验历史约束的软化或稳健参考，并保留本轮固定槽位失败；还须区别少量边界失败与某些GAN的整体AP/环境偏移。']
    (OUT/'拒绝原因诊断.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    outputs={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.iterdir() if p.is_file() and p.name not in ['diagnostic_audit.json','source_hashes.json']}
    (OUT/'source_hashes.json').write_text(json.dumps(HASHES,ensure_ascii=False,indent=2),encoding='utf-8')
    audit=dict(verified=True,time=datetime.now(timezone(timedelta(hours=8))).isoformat(),new_fits=0,optimizer_updates=0,
        model_loads=0,raw_source_data_reads=0,validation_data_reads=0,maximum_numeric_date='2021-02-21',
        candidate_arrays_checked=12,source_files_unchanged=len(HASHES),no_acceptance_changes=True,
        total_failed_slots=len(failures),output_sha256=outputs)
    (OUT/'diagnostic_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    print(pd.DataFrame(summary).to_string(index=False))
    print(f[f.arm=='F'][['seed','slot','source_date','n_static_AP','history_violations_given_static_AP']].to_string(index=False))


if __name__=='__main__':main()
