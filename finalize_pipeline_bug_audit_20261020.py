from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/pipeline_bug_audit_20261020'
def read(name):return json.loads((OUT/name).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    # The CLI obtains target values from the separate capped source reference,
    # not from the prediction export. Both evaluation paths must agree.
    for first,second in [('corrected_fold_metrics.csv','cli_recheck/fold_metrics.csv'),('corrected_event_metrics.csv','cli_recheck/event_metrics.csv')]:
        a=pd.read_csv(OUT/first,float_precision='round_trip');b=pd.read_csv(OUT/second,float_precision='round_trip')
        pd.testing.assert_frame_equal(a,b,check_exact=True)
    source=read('source_hashes.json')
    assert all(sha(p)==h for p,h in source.items())
    peaks=pd.read_csv(OUT/'retained_model_highest_peaks.csv',float_precision='round_trip')
    peakmeans=peaks.groupby(['fold','date'],as_index=False)[['reference_pm25','predicted_pm25','error']].mean()
    peakmeans.to_csv(OUT/'retained_model_highest_peaks_three_seed_mean.csv',index=False)
    f=pd.read_csv(ROOT/'outputs/guarded_increment_20261020/all_daily_predictions.csv',float_precision='round_trip')
    f=f[f.arm.eq('C_oof_simplex')];pooled=[]
    for seed,p in f.groupby('seed'):
        y=p.observed_pm25.to_numpy();err=p.predicted_pm25.to_numpy()-y
        pooled.append(dict(seed=int(seed),n=len(p),rmse_all=float(np.sqrt(np.mean(err**2))),
            rmse_high=float(np.sqrt(np.mean(err[y>75]**2))),rmse_clean=float(np.sqrt(np.mean(err[y<=75]**2)))))
    pd.DataFrame(pooled).to_csv(OUT/'retained_model_error_recheck.csv',index=False)
    means=pd.DataFrame(pooled)[['rmse_all','rmse_high','rmse_clean']].mean()
    t='\n'.join(f"| {r.date} | {r.reference_pm25:.2f} | {r.predicted_pm25:.2f} | {r.error:.2f} |" for r in peakmeans.itertuples())
    report=f'''# 整体排查与修复结论

已修复两个可复现的评价代码 bug。它们没有导致当前图中的孤立尖峰低估；修复后现有结果没有变好，也没有变差。不能把这次代码修复说成已经解决了 2019-09-21 的预测问题。

## 查到并修复的代码问题

1. 无高值过程：旧 `run_peak_timing_priority_20261018.py:scores` 对空事件列表执行 `max()`，造成报错。现在返回零事件数，无法定义的峰时指标为 null。
2. 日期缺口：旧事件函数只看行号。1 月 1 日和 1 月 3 日在两行相邻时，被当成间隔一天，可能错误合并或匹配过程。现在按实际日历日期切分和匹配，峰时差也按日期计算。

另补充日期一对一连接、缺行/重复/乱序/非有限值检查，以及参考值来源和日均窗口的必填记录。这些是防护改进，不冒充已在当前数据发生的错误。

旧实验文件保留，新计算入口为 `evaluate_pm25_predictions.py`。它已经实际用于本轮 54 组结果重算，读取独立参考表，不使用预测导出文件内附的参考值列。17 项回归测试通过，覆盖上述两个 bug、日期连接和来源边界；CLI 与独立审查的输出逐项一致。

## 全流程核验

| 环节 | 本轮检查 | 结论 |
|---|---|---|
| 原表前缀 | 三城各 2,185 天，源哈希、日期唯一性和连续性 | 通过；数值截止 2021-02-21 |
| 特征构造 | 独立重建 2,178 × 3 × 65 输入，检查历史窗口和邻城顺序 | 一致；最大浮点差 5.42×10⁻¹² |
| 同日目标泄漏 | 分别扰动各城市当日 PM₂.₅，检查其自身输入 | 当日目标不进入自身特征；上游 CTGAN 是否泄漏仍无法核实 |
| 训练/评价切分 | 三个历史折，训练与评价相隔 7 个完整空档日 | 一致；融合训练只用过去折外预测 |
| 预测还原 | 18 个树模型 JSON 独立前向计算、9 个融合模型代数重放 | 最大预测差 2.85×10⁻¹⁴，未见还原错误 |
| 指标和污染过程 | 六方法 × 三种子 × 三折，54 组、972 条事件记录 | 13,284 个共有字段比较，变化 0 |
| 历史保护 | 核查已读取的 97 个历史来源文件哈希 | 未修改 |

54 组并不是 54 次新训练，972 条过程记录也不是 972 个独立真实污染过程，而是相同过程在不同方法、种子下的评价。三个真实评价年份日期连续且均有高值过程，因此此前两个边界 bug 未触发。

本轮训练次数为 0。没有用重复训练制造新结果；当前保留模型的预测计算已被重现。

## 现在的预测到底怎样

当前保留 C 模型，三种子各自汇总全部 1,089 个历史评价日，再取指标均值：整体 RMSE **{means.rmse_all:.2f}**，高值日 RMSE **{means.rmse_high:.2f}**，普通日 RMSE **{means.rmse_clean:.2f} μg/m³**。

各历史折最高参考值所在日，三种子平均如下。使用提供的最终表作为参考，未把来源不明的插补值认定为已核实实测值。

| 日期 | 最终表参考值 | 估计值 | 估计－参考 |
|---|---:|---:|---:|
{t}

2019-09-21 三个种子的估计分别为 60.94、63.95、66.83，均明显低于 196.04。其他两个年度最高峰估计接近参考值。所以当前问题是部分局地突增的严重幅度低估，不能笼统解释成所有峰都滞后一天。

## 仍未修复、不能猜测的数据问题

已登记全部 **6,555 条城市—日期记录**的原表值、小时档案覆盖数、文件哈希和来源链接。按至少 20 个有效小时的研究规则，长沙 2,088 天可计算档案日均值，97 天不足；株洲和湘潭各 2,089 天可计算，96 天不足。该规则不是监管认证。

2018-12-26、2019-08-22、2019-09-21 的长沙档案分别有 0、6、5 个有效小时，不能用不完整小时均值替换这些天的标签，也不能据此宣布标签错误。**现有证据无法确定这些峰值是真实局地污染、插补产物，还是不同聚合窗口造成的差异。**

最终表的逐格插补标记和确切日均窗口仍缺失。先前 +6 小时窗口的探索仅是线索；本轮没有移动日期、使用未来小时作为推理特征、删除高误差样本或更换标签。登记表中的档案均值是旁列核查信息，未进入模型。

还确认了原表两个湘潭负 PM₂.₅ 值（2017-12-31、2018-12-26），一个株洲负 MDA8 值（2018-12-23）和一个 RH 超上限值（2017-01-06）。既有共享训练已经排除负目标，RH 已截断；负 PM₂.₅ 仍可能进入邻城输入及历史特征，负 MDA8 仍可能进入 RI 代理。这是尚需有依据重新处理的输入质量缺口，不是本次已修复项；这些日期也不能直接解释 2019-09-21 的同日输入。

## 方法边界与后续依据

这是**当天浓度估计**，使用当天邻城浓度和当天环境信息；不声明提前一天预报能力。以上年份已经多次用于开发，不能作为盲测泛化证据。未读取 2021-02-21 后的实验数值，未碰外层测试。

本轮无新 GAN 训练或扩充；旧 GAN 和物化候选的记录保留。当前保留 C 是两个专家和邻城基线的凸组合，包含 RI 代理等输入，但没有候选 P 的显式软符号惩罚；不能把 C 的结果冒充完整专利路线的验证。`NO₂ + MDA8` 是代理输入，不能等同于同一时刻/同一平均窗口下的 NO₂ 与 O₃ 化学量，也不构成质量守恒定律。

这次排除了已检查的日期/城市索引、训练目标、预测还原和评价实现作为当前尖峰低估的原因。尚不能证明全部实现绝无错误，也不能证明该峰不可预测。继续解决它需要可辨认的输入信息和可信目标来源；单靠调整现有凸组合权重，无法把全部偏低的专家估计抬到 196。重新建立有明确日窗口和缺测标记的独立原始数据分支，是可以执行的下一步，但应单独评估，不能替换旧标签后宣称原实验修好了。

本轮交付：`audit_receipt.json`、`existing_results_comparison.json`、`cli_recheck/`、`reference_provenance_registry.csv`、`retained_model_highest_peaks.csv`。旧结果保持不变，不删除不合格结果。
'''
    (OUT/'整体排查与修复结论.md').write_text(report,encoding='utf-8')
    files=['pm25_evaluation.py','test_pm25_evaluation.py','evaluate_pm25_predictions.py','audit_pipeline_bugs_20261020.py',
        'build_reference_registry_20261020.py','finalize_pipeline_bug_audit_20261020.py','PIPELINE_EVALUATION_20261020.md']
    receipt=dict(completed=True,regression_tests_passed=17,CLI_matches_audit_exactly=True,historical_source_files_unchanged=len(source),
        target_values_replaced=0,new_training_runs=0,isolated_peak_problem_solved=False,
        current_C_three_seed_RMSE=means.to_dict(),new_source_sha256={p:sha(ROOT/p) for p in files},
        artifacts_sha256={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='交付核验.json'})
    (OUT/'交付核验.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in receipt.items() if 'sha256' not in k},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
