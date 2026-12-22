"""Report separate phase-weight/fall-input ablations, without fitting."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'outputs/phase_weight_fall_20261016'
REPORT = OUT/'report'
SOURCES = {}
NEW = {'phase_natural_score': 'q75_process_phase',
       'density_natural_score': 'density_y_delta_q75',
       'phase_nonrise_mse_38': 'q75_process_phase',
       'density_nonrise_mse_38': 'density_y_delta_q75'}
LABEL = dict(original_hgb='原正式基准',q75_process_phase='原过程q75',density_y_delta_q75='联合密度',
             phase_natural_score='过程q75＋自然判相权重',density_natural_score='联合密度＋自然判相权重',
             phase_nonrise_mse_38='过程q75＋下降过程输入',density_nonrise_mse_38='联合密度＋下降过程输入',
             training_selected='内层选择')
FOLDS = ('main','historical_2020','historical_2021')
FLABEL = dict(main='主期',historical_2020='2020期',historical_2021='2021期')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path = Path(path).resolve(); digest = sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)] == digest
    SOURCES[str(path)] = digest
    return path


def csv(path):
    return pd.read_csv(track(path),float_precision='round_trip')


def js(path):
    return json.loads(track(path).read_text(encoding='utf-8'))


def dump(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def rmse(e):
    return float(np.sqrt(np.mean(e**2))) if len(e) else np.nan


def main():
    assert js(OUT/'experiment_complete.json')['completed']
    assert not REPORT.exists(), 'Refusing to overwrite report'
    REPORT.mkdir(); track(__file__)
    table = csv(OUT/'validation_metrics.csv'); phases = csv(OUT/'phase_metrics.csv')
    choices = js(OUT/'inner_selection_frozen.json')['decisions']; fits = csv(OUT/'fit_counts.csv')
    assert len(table)==216 and len(phases)==1296 and len(fits)==50
    records, events = [], []
    for fold in FOLDS:
        train = csv(OUT/f'fold_{fold}/real_training_inputs.csv')
        d = train.PM25.to_numpy(float)-train.PM25_lag1.to_numpy(float)
        fast = float(np.quantile(d[d>0],.9,method='linear'))
        for row in table[table.fold.eq(fold)].itertuples():
            f = csv(row.predictions_path)
            y,p,lag = f.observed_pm25.to_numpy(float),f.predicted_pm25.to_numpy(float),f.observed_lag1.to_numpy(float)
            e = p-y; delta = y-lag
            np.testing.assert_allclose(rmse(e[y>75]),row.rmse_high,rtol=0,atol=1e-12)
            r = dict(fold=fold,seed=row.seed,arm=row.arm,objective=row.objective,
                     false_alarm_count=int(((y<=75)&(p>75)).sum()), missed_high_count=int(((y>75)&(p<=75)).sum()),
                     fast_threshold_training=fast)
            if 'rise_probability' in f:
                score=f.rise_probability.to_numpy(float); truth=(delta>0).astype(int)
                safe=np.clip(score,np.finfo(float).eps,1-np.finfo(float).eps)
                r.update(phase_brier_natural=float(np.mean((score-truth)**2)),
                         phase_logloss_natural=float(-np.mean(truth*np.log(safe)+(1-truth)*np.log1p(-safe))),
                         phase_accuracy_natural=float(np.mean((score>=.5)==truth)),
                         mean_score_high_rise=float(score[(y>75)&(delta>0)].mean()),
                         mean_score_high_fall=float(score[(y>75)&(delta<0)].mean()))
            for name,mask in [('high_rise',(y>75)&(delta>0)),('high_fall',(y>75)&(delta<0)),
                              ('high_fast',(y>75)&(delta>=fast)),('gt200',y>200)]:
                r['n_'+name] = int(mask.sum()); r['rmse_'+name]=rmse(e[mask])
                r['bias_'+name]=float(e[mask].mean()) if mask.any() else np.nan
            records.append(r)
            dates = pd.to_datetime(f.date); high = np.flatnonzero(y>75)
            assert dates.diff().iloc[1:].eq(pd.Timedelta(days=1)).all()
            for index,idx in enumerate(np.split(high,np.flatnonzero(np.diff(high)>7)+1)):
                span=np.arange(idx[0],idx[-1]+1); yi=int(span[np.argmax(y[span])]); pi=int(span[np.argmax(p[span])])
                events.append(dict(fold=fold,seed=row.seed,arm=row.arm,objective=row.objective,event_index=index,
                    start=str(dates.iloc[idx[0]].date()),end=str(dates.iloc[idx[-1]].date()),high_days=len(idx),span_days=len(span),
                    high_rmse=rmse(e[idx]), observed_peak=float(y[yi]),prediction_at_observed_peak=float(p[yi]),
                    error_at_observed_peak=float(e[yi]),predicted_max_within_span=float(p[pi]),peak_offset_days=int(pi-yi)))
    table=table.merge(pd.DataFrame(records),on=['fold','seed','arm','objective'],validate='one_to_one')
    numeric=['rmse_all','rmse_high','rmse_clean','bias_high','rmse_gt115','rmse_gt150','r2','peak_observed','peak_prediction',
             'false_alarm_count','missed_high_count','rmse_high_rise','rmse_high_fall','rmse_high_fast','rmse_gt200']
    numeric+=['phase_brier_natural','phase_logloss_natural','phase_accuracy_natural','mean_score_high_rise','mean_score_high_fall']
    mean=table.groupby(['fold','arm','objective'],sort=False)[numeric].agg(['mean','std'])
    mean.columns=[f'{x}_{s}' for x,s in mean.columns]; mean=mean.reset_index()
    table.to_csv(REPORT/'all_per_seed_metrics.csv',index=False); mean.to_csv(REPORT/'all_method_arm_mean_sd.csv',index=False)
    pd.DataFrame(events).to_csv(REPORT/'event_peak_and_timing.csv',index=False)
    contrasts=[]
    for (fold,arm,seed),g in table.groupby(['fold','arm','seed']):
        g=g.set_index('objective')
        for new,anchor in NEW.items():
            contrasts.append(dict(fold=fold,arm=arm,seed=seed,new=new,anchor=anchor,
                **{'difference_'+metric:float(g.loc[new,metric]-g.loc[anchor,metric]) for metric in numeric}))
    pd.DataFrame(contrasts).to_csv(REPORT/'paired_nonrise_changes.csv',index=False)
    gan=mean[mean.arm.eq('parent_epoch100')].set_index(['fold','objective'])
    lines=['# 判相权重与下降过程输入的独立对照','',
        '2026-10-16。50次新拟合：25个判相分类器、25个非升幅度回归器，内层合计8次、外层42次；0次GAN、上升专家、基础模型和污染门控拟合。真实臂三展示种子共用实际seed42，不能作为三次独立训练。','',
        '两个干预独立检验：判相保留38列输入与原模型参数，只把真实行的normalized flat8改为每行1，生成行仍每行0.25，真实总权重保持Nreal；或者非升专家保留MSE与原权重，仅把输入26列扩至38列。各自与原过程q75、联合密度两个冻结上升锚点交叉，不做二者同时改变的组合。非升训练子集Δ≤0含不变日，目标为非负下降幅度，不重新归一化子集。推理下降幅度仍截在0至前日观测浓度之间。','',
        '## GAN臂全部固定方法','',
        '指标为三种子均值，单位μg/m³。高值为观测>75；下降为真实Δ<0，仅用于评分。','',
        '| 验证期 | 方法 | 高值RMSE | 普通日RMSE | 高值上升RMSE | 高值下降RMSE | 最高观测日预测 |',
        '|---|---|---:|---:|---:|---:|---:|']
    for fold in FOLDS:
        for mode in LABEL:
            r=gan.loc[(fold,mode)]
            lines.append(f'| {FLABEL[fold]} | {LABEL[mode]} | {r.rmse_high_mean:.3f} | {r.rmse_clean_mean:.3f} | {r.rmse_high_rise_mean:.3f} | {r.rmse_high_fall_mean:.3f} | {r.peak_prediction_mean:.3f} |')
    lines+=['','## 内层冻结选择','','| 验证期 | 选择 |','|---|---|']
    for fold in FOLDS:
        lines.append(f'| {FLABEL[fold]} | {LABEL[choices[fold]["selected_candidate"]]} |')
    lines+=['','沿用既有守门与评分，以原正式模型为回退；外层不参与选择。真实阶段不用于推理。','',
        '## 配对归因与完整记录','',
        '[全部216组逐种子指标](all_per_seed_metrics.csv)、[各数据臂均值与标准差](all_method_arm_mean_sd.csv)、[新方法相对各自冻结上升锚点的差值](paired_nonrise_changes.csv)、[事件峰幅与峰位](event_peak_and_timing.csv)。不能只对原正式基准比较后，将旧上升结构收益归于本轮修改。','',
        '事件按高日间距≤7天合簇；预测峰只在首个至末个高日跨度内寻找，不能代表末高日以后全部滞后。全部验证期最大预测日期仍存于逐种子指标。','',
        '原物化GAN和AP配额/验收保持冻结。本轮检验判相权重与非升输入，不能称新增物理约束或GAN创新。自然真实权重不等于已经校准概率，尤其生成集合仍有配额偏移；需另看自然验证分布的Brier/logloss/阶段表现。最终浓度仍不是校准q75。当前验证期已反复参与探索，不是新盲测，正式模型未自动替换。','']
    (REPORT/'完整结果.md').write_text('\n'.join(lines),encoding='utf-8')
    assert all(sha(path)==digest for path,digest in SOURCES.items())
    dump(REPORT/'report_integrity.json',dict(verified=True,new_fits=0,metric_rows=216,paired_rows=108,source_unchanged=True,
        source_sha256=SOURCES,output_sha256={p.name:sha(p) for p in REPORT.iterdir() if p.is_file()}))
    print(mean[mean.arm.eq('parent_epoch100')][['fold','objective','rmse_high_mean','rmse_clean_mean','rmse_high_fall_mean','peak_prediction_mean']].to_string(index=False))


if __name__=='__main__':
    main()
