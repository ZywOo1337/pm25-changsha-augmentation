"""Zero-fit frozen candidate diagnostics; no validation/source-CSV readers.

Run only after all_generation_frozen.json exists. Historical min/max acceptance
is an empirical envelope, not a chemical law. Extra accepted rows and tail row
counts alone do not establish downstream prediction improvement.
"""
from __future__ import annotations
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT=Path(__file__).resolve().parent
RUN=ROOT/'outputs/history_compatible_hybrid_20261017'
OUT=ROOT/'diagnostics/history_candidate_diagnostics_20261017'
SEEDS=[42,2026,3407]
ARMS=['P0','P1','Q0','Q1']
HASHES={}


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def tracked(path):
    path=Path(path).resolve()
    sha=digest(path)
    assert str(path) not in HASHES or HASHES[str(path)]==sha
    HASHES[str(path)]=sha
    return path


def load_json(path):
    return json.loads(tracked(path).read_text(encoding='utf-8'))


def load_npz(path):
    with np.load(tracked(path),allow_pickle=False) as z:
        return {k:z[k].copy() for k in z.files}


def describe(values):
    x=np.asarray(values,dtype=np.float64)
    assert x.ndim==1 and np.isfinite(x).all()
    if not len(x):
        return dict(n=0,mean=None,std_population=None,min=None,q05=None,q25=None,
                    median=None,q75=None,q95=None,max=None,n_positive=0,n_negative=0,n_zero=0)
    q=np.quantile(x,[.05,.25,.5,.75,.95])
    return dict(n=len(x),mean=float(x.mean()),std_population=float(x.std(ddof=0)),
                min=float(x.min()),q05=float(q[0]),q25=float(q[1]),median=float(q[2]),
                q75=float(q[3]),q95=float(q[4]),max=float(x.max()),
                n_positive=int((x>0).sum()),n_negative=int((x<0).sum()),n_zero=int((x==0).sum()))


def source_summary(seed,arm,pool,mask,plan,bundle):
    source=plan['source_positions'][mask]
    y=bundle['train_full'][source,0]
    prev=bundle['previous_full'][source,0]
    return dict(seed=seed,arm=arm,pool=pool,n_slots=int(mask.sum()),
                n_unique_contexts=int(len(np.unique(source))),
                n_source_endpoint_clean=int((y<=75).sum()),n_source_endpoint_high=int((y>75).sum()),
                n_source_endpoint_gt150=int((y>150).sum()),
                n_previous_clean=int((prev<=75).sum()),n_previous_high=int((prev>75).sum()),
                n_source_high_rise=int(((y>75)&(y>prev)).sum()),
                n_source_high_fall=int(((y>75)&(y<prev)).sum()),
                n_source_high_equal=int(((y>75)&(y==prev)).sum()),
                n_source_transition_down=int(((y<=75)&(prev>75)).sum()),
                n_Oct_Mar=int(plan['seasons'][mask,0].sum()),
                n_Apr_Sep=int(plan['seasons'][mask,1].sum()),
                source_endpoint_PM_mean=float(y.mean()) if len(y) else None,
                source_endpoint_PM_max=float(y.max()) if len(y) else None)


def main():
    freeze=RUN/'all_generation_frozen.json'
    if not freeze.is_file():
        raise RuntimeError('Frozen generation marker absent; refuse to inspect partial candidates.')
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError('Diagnostic output already exists; do not overwrite a completed readout.')
    OUT.mkdir(parents=True,exist_ok=True)
    tracked(Path(__file__).resolve())
    manifest=load_json(freeze)
    # Hash every declared generation file without interpreting unrelated content.
    for p,sha in manifest['files'].items():
        assert digest(tracked(p))==sha,(p,'changed after generation freeze')
    meta=load_json(RUN/'gan_metadata.json')
    assert meta['train_end']=='2021-02-21'
    assert meta['maximum_context_date']=='2021-02-20'
    names=meta['full_names']
    assert len(names)==21 and names[0]=='PM25'
    bundle=load_npz(RUN/'gan_training_bundle.npz')
    assert len(bundle['train_full'])==meta['n_real']==2178
    summary=[];failures=[];variables=[];sources=[];accepted_rows=[];distributions=[]
    candidate_groups=0;total_candidates=0
    for seed in SEEDS:
        plan=load_npz(RUN/f'shared/seed_{seed}/candidate_plan.npz')
        n=len(plan['source_positions'])
        assert n==meta['n_requested']==109
        assert plan['noise'].shape==(n,64,8)
        assert ((plan['source_positions']>=0)&(plan['source_positions']<2178)).all()
        all_mask=np.ones(n,dtype=bool)
        for arm in ARMS:
            folder=RUN/f'generation/seed_{seed}/arm_{arm}'
            quality=load_json(folder/'quality.json')
            sources.append(source_summary(seed,arm,'all_requested_slots',all_mask,plan,bundle))
            if not (folder/'candidate_audit.npz').exists():
                assert quality['reason']=='GAN_training_failed' and quality['n_accepted']==0
                summary.append(dict(seed=seed,arm=arm,candidate_arrays_available=False,
                    n_requested=n,n_accepted=0,n_missing=n,n_training_failed=n,
                    no_basic_candidate=0,no_AP_after_basic=0,history_after_basic_AP=0,
                    total_candidates=0,n_accepted_high=0,n_accepted_gt150=0,accepted_PM_max=None,
                    complete=False,qualified=False))
                sources.append(source_summary(seed,arm,'accepted_slots',np.zeros(n,bool),plan,bundle))
                sources.append(source_summary(seed,arm,'missing_slots',all_mask,plan,bundle))
                for slot in range(n):
                    failures.append(dict(seed=seed,arm=arm,slot=slot,disjoint_failure_stage='GAN_training_failed',
                        source_position=int(plan['source_positions'][slot]),context_id=int(plan['context_ids'][slot]),
                        n_trials=0,n_basic=0,n_basic_AP=0,n_history=None,
                        history_violations_given_basic_AP=''))
                continue
            a=load_npz(folder/'candidate_audit.npz')
            ac=load_npz(folder/'accepted.npz')
            raw=a['raw'];repeated=a['source_positions'];trials=len(raw)//n
            assert raw.shape==(n*64,21) and trials==64
            np.testing.assert_array_equal(repeated,np.repeat(plan['source_positions'],trials))
            candidate_groups+=1;total_candidates+=len(raw)
            delta=raw-bundle['previous_full'][repeated]
            # Exact old hard checker uses maximum(raw_PM,0) before log1p.
            delta[:,0]=np.log1p(np.maximum(raw[:,0],0))-np.log1p(bundle['previous_full'][repeated,0])
            low=delta<bundle['bounds_lo']-bundle['tolerance']
            high=delta>bundle['bounds_hi']+bundle['tolerance']
            compatible=(delta>=bundle['bounds_lo']-bundle['tolerance'])&(delta<=bundle['bounds_hi']+bundle['tolerance'])
            bad=~compatible
            np.testing.assert_array_equal(compatible.all(1),a['history'])
            basic=a['finite']&a['domain']&a['identities']&a['peak']
            basic_AP=basic&a['AP']
            accepted=basic_AP&a['history']
            np.testing.assert_array_equal(accepted,a['accepted'])
            matrix=accepted.reshape(n,trials)
            chosen=np.where(matrix.any(1),matrix.argmax(1),-1)
            np.testing.assert_array_equal(chosen,a['chosen_trial'])
            valid=chosen>=0
            indices=np.flatnonzero(valid)*trials+chosen[valid]
            result=raw[indices]
            np.testing.assert_array_equal(result,ac['full_raw'])
            np.testing.assert_array_equal(ac['source_positions'],plan['source_positions'][valid])
            np.testing.assert_array_equal(ac['context_ids'],plan['context_ids'][valid])
            np.testing.assert_array_equal(ac['chosen_trial'],chosen[valid])
            assert int(valid.sum())==quality['n_accepted']
            assert bool(valid.all())==quality['qualified']==quality['quota_complete']
            sources.append(source_summary(seed,arm,'accepted_slots',valid,plan,bundle))
            sources.append(source_summary(seed,arm,'missing_slots',~valid,plan,bundle))
            stage_counts=dict(no_basic_candidate=0,no_AP_after_basic=0,history_after_basic_AP=0)
            for j,name in enumerate(names):
                variables.append(dict(seed=seed,arm=arm,variable=name,
                    rejected_low=int(low[:,j].sum()),rejected_high=int(high[:,j].sum()),
                    rejected_given_basic_AP=int((bad[:,j]&basic_AP).sum()),
                    total_candidates=len(raw),n_basic_AP=int(basic_AP.sum()),
                    training_delta_low=float(bundle['bounds_lo'][j]),training_delta_high=float(bundle['bounds_hi'][j]),
                    tolerance=float(bundle['tolerance'][j]),
                    measure='log1p(PM25) day difference' if j==0 else 'raw day difference'))
            for slot in np.flatnonzero(~valid):
                sl=slice(slot*trials,(slot+1)*trials)
                good=np.flatnonzero(basic_AP[sl])
                stage=('no_basic_candidate' if not basic[sl].any() else
                       'no_AP_after_basic' if not len(good) else 'history_after_basic_AP')
                stage_counts[stage]+=1
                counts=bad[sl][good].sum(0) if len(good) else np.zeros(21,int)
                order=np.argsort(-counts,kind='stable')
                desc=[f'{names[j]}:{int(counts[j])}/{len(good)}' for j in order if counts[j]]
                pos=int(plan['source_positions'][slot]);endpoint=int(plan['context_ids'][slot])
                day=pd.Timestamp(meta['train_start'])+pd.Timedelta(days=endpoint)
                assert day<=pd.Timestamp(meta['train_end'])
                failures.append(dict(seed=seed,arm=arm,slot=int(slot),requested_AP=int(plan['requested_AP'][slot]),
                    source_position=pos,context_id=endpoint,source_endpoint_date=str(day.date()),
                    native_context_last_date=str((day-pd.Timedelta(days=1)).date()),
                    source_current_PM=float(bundle['train_full'][pos,0]),
                    source_previous_PM=float(bundle['previous_full'][pos,0]),
                    season='Oct_Mar' if plan['seasons'][slot,0] else 'Apr_Sep',
                    n_trials=trials,n_basic=int(basic[sl].sum()),n_basic_AP=int(basic_AP[sl].sum()),
                    n_history=int(a['history'][sl].sum()),disjoint_failure_stage=stage,
                    history_violations_given_basic_AP='; '.join(desc),
                    candidate_PM_mean=float(raw[sl,0].mean()),candidate_PM_std=float(raw[sl,0].std(ddof=0)),
                    candidate_PM_min=float(raw[sl,0].min()),candidate_PM_max=float(raw[sl,0].max())))
            assert sum(stage_counts.values())==int((~valid).sum())
            source=plan['source_positions'][valid]
            py=bundle['previous_full'][source,0];sy=bundle['train_full'][source,0]
            gy=result[:,0]
            gd=gy-py;sd=sy-py
            glog=np.log1p(gy)-np.log1p(py)
            groups={'all':np.ones(len(gy),bool),'source_clean':sy<=75,'source_high':sy>75,
                    'source_gt150':sy>150,'source_high_rise':(sy>75)&(sd>0),
                    'source_high_fall':(sy>75)&(sd<0),'source_transition_down':(sy<=75)&(py>75)}
            for group,mask in groups.items():
                for field,values in [('generated_PM',gy),('source_endpoint_PM',sy),
                                     ('generated_native_delta_PM',gd),('source_native_delta_PM',sd),
                                     ('generated_native_delta_log1p_PM',glog)]:
                    distributions.append(dict(seed=seed,arm=arm,group=group,field=field,**describe(values[mask])))
            for j,slot in enumerate(np.flatnonzero(valid)):
                endpoint=int(plan['context_ids'][slot])
                day=pd.Timestamp(meta['train_start'])+pd.Timedelta(days=endpoint)
                accepted_rows.append(dict(seed=seed,arm=arm,slot=int(slot),source_position=int(source[j]),
                    source_endpoint_date=str(day.date()),native_context_last_date=str((day-pd.Timedelta(days=1)).date()),
                    requested_AP=int(plan['requested_AP'][slot]),chosen_trial=int(chosen[slot]),
                    source_endpoint_PM=float(sy[j]),native_previous_PM=float(py[j]),generated_PM=float(gy[j]),
                    generated_native_delta_PM=float(gd[j]),source_native_delta_PM=float(sd[j]),
                    generated_native_delta_log1p_PM=float(glog[j]),source_endpoint_high=bool(sy[j]>75),
                    generated_high=bool(gy[j]>75),generated_gt150=bool(gy[j]>150)))
            summary.append(dict(seed=seed,arm=arm,candidate_arrays_available=True,n_requested=n,
                n_accepted=int(valid.sum()),n_missing=int((~valid).sum()),n_training_failed=0,**stage_counts,
                total_candidates=len(raw),n_basic=int(basic.sum()),n_basic_AP=int(basic_AP.sum()),
                n_history=int(a['history'].sum()),n_accepted_high=int((gy>75).sum()),
                n_accepted_gt150=int((gy>150).sum()),accepted_PM_max=float(gy.max()) if len(gy) else None,
                complete=bool(valid.all()),qualified=bool(quality['qualified']),
                unique_accepted_contexts=int(len(np.unique(source))),
                PM_MAE_to_source_endpoint=float(np.abs(gy-sy).mean()) if len(gy) else None,
                generated_delta_PM_mean=float(gd.mean()) if len(gd) else None,
                generated_delta_PM_std=float(gd.std(ddof=0)) if len(gd) else None,
                n_generated_rise=int((gd>0).sum()),n_generated_fall=int((gd<0).sum()),
                n_source_clean_generated_high=int(((sy<=75)&(gy>75)).sum()),
                n_source_high_generated_clean=int(((sy>75)&(gy<=75)).sum())))
    frames={'failure_stage_summary.csv':summary,'failed_slot_diagnostics.csv':failures,
            'history_rejections_by_variable.csv':variables,'slot_source_distribution.csv':sources,
            'accepted_samples_native_context.csv':accepted_rows,
            'accepted_tail_delta_distribution.csv':distributions}
    for name,rows in frames.items():
        pd.DataFrame(rows).to_csv(OUT/name,index=False,encoding='utf-8-sig')
    lines=['# 历史相容性候选诊断','',
        '零拟合读取冻结候选；未读取验证数组或原始CSV，未修改硬验收、候选预算或槽位来源。', '',
        '|种子|组|接受/109|>75|>150|最大PM₂.₅|basic失败槽|basic后AP失败槽|basic/AP后历史失败槽|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        pm=f"{r['accepted_PM_max']:.2f}" if r['accepted_PM_max'] is not None else '—'
        lines.append(f"|{r['seed']}|{r['arm']}|{r['n_accepted']}/109|{r['n_accepted_high']}|{r['n_accepted_gt150']}|{pm}|{r['no_basic_candidate']}|{r['no_AP_after_basic']}|{r['history_after_basic_AP']}|")
    lines+=['','basic包含有限性、变量取值域、WS/DI/RI定义一致性及训练PM最大值检查。三个候选失败阶段互斥；如GAN训练失败，则另外记录，不计成候选阶段失败。逐变量越界可重叠，不能相加成失败槽位数。', '',
        'P0复用原F；P1只加历史软惩罚；Q0只更换非PM残差基准；Q1同时使用两项改动。全部保留季节条件和DI/RI物化损失。', '',
        '历史范围是实测训练前缀的经验覆盖，不是化学定律。更多槽位通过验收仅说明该固定候选池更完整；更多高值样本也不能单独证明预测更准确。', '',
        'accepted_tail_delta_distribution.csv给出原生历史条件下的生成ΔPM与来源真实ΔPM的均值、总体标准差及分位数，并按来源普通日、高值、涨落和消散转折分组。accepted_samples_native_context.csv保存逐槽位数据，slot_source_distribution.csv对比请求、接受与缺失来源，避免以来源构成变化冒充尾部改进。', '',
        '下降数值不代表重建真实终点是生成模型目标；此处与来源终点的差仅为描述。需要完整预测对照才能判断高值、普通日、峰幅和峰时是否改善。','']
    f=pd.DataFrame(failures)
    if len(f):
        lines+=['Q1缺失槽位：','']
        for _,r in f[f.arm=='Q1'].iterrows():
            lines.append(f"- seed{r.seed} 槽位{r.slot}：{r.disjoint_failure_stage}；{r.history_violations_given_basic_AP or '无历史变量归因'}。")
    else:lines+=['全部固定槽位均找到合格候选。']
    (OUT/'结果.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    for path,sha in HASHES.items():assert digest(path)==sha,(path,'changed during read-only diagnosis')
    (OUT/'source_hashes.json').write_text(json.dumps(HASHES,ensure_ascii=False,indent=2),encoding='utf-8')
    outputs={str(p.resolve()):digest(p) for p in OUT.iterdir() if p.is_file() and p.name not in ['diagnostic_audit.json','source_hashes.json']}
    audit=dict(verified=True,time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
               new_fits=0,optimizer_updates=0,model_loads=0,source_csv_numeric_reads=0,
               validation_numeric_reads=0,maximum_numeric_date=meta['train_end'],
               maximum_context_date=meta['maximum_context_date'],generation_marker_required=True,
               groups_expected=12,groups_with_candidate_arrays=candidate_groups,
               candidate_rows_checked=total_candidates,accepted_rows_described=len(accepted_rows),
               failed_slots_described=len(failures),source_files_unchanged=len(HASHES),
               hard_acceptance_unchanged=True,fixed_candidate_budget_unchanged=True,
               output_sha256=outputs)
    (OUT/'diagnostic_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    print(pd.DataFrame(summary).to_string(index=False),flush=True)
    print(json.dumps(audit,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
