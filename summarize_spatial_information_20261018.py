"""Summarize the completed, audited training-only spatial screen; no fitting."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/spatial_information_pilot_20261018'
REVIEW=ROOT/'diagnostics/spatial_information_review_20261018'
ARMS=['L46_local','P54_neighbour_past','S56_neighbour_same_day']
LABELS={'L46_local':'长沙本地46维','P54_neighbour_past':'增加邻城历史（主方案）',
        'S56_neighbour_same_day':'再加邻城同日观测（同日估计对照）'}
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pct(a,b):return (a/b-1)*100


def main():
    assert read(OUT/'run_complete.json')['completed']
    assert read(REVIEW/'audit_receipt.json')['verified']
    m=read(OUT/'pooled_metrics.json');gate=read(OUT/'screening_decision.json')
    f=pd.read_csv(OUT/'fold_metrics.csv',float_precision='round_trip')
    ev=pd.read_csv(OUT/'event_metrics.csv',float_precision='round_trip')
    d=pd.read_csv(OUT/'all_daily_predictions.csv',float_precision='round_trip')
    report=OUT/'report';report.mkdir(exist_ok=True)
    base=m[ARMS[0]];past=m[ARMS[1]];same=m[ARMS[2]]
    rows=[]
    for arm in ARMS:
        q=m[arm]
        rows.append(f"|{LABELS[arm]}|{q['rmse_all']:.2f}|{q['rmse_high']:.2f}|{q['rmse_clean']:.2f}|{q['weighted_timing_cost']:.3f}|{q['n_missed_events']}|{q['n_false_predicted_events']}|")
    peaks=[]
    for r in f.itertuples():
        off=f'{int(r.highest_event_offset_days):+d}' if pd.notna(r.highest_event_offset_days) else '漏报'
        top=ev[ev.fold.astype(str).eq(str(r.fold))&ev.arm.eq(r.arm)].sort_values('observed_peak',ascending=False,kind='stable').iloc[0]
        peaks.append(f"|{r.fold}|{LABELS[r.arm]}|{r.peak_date}|{r.peak_observed:.2f}|{r.peak_prediction:.2f}|{top.predicted_peak_date if pd.notna(top.predicted_peak_date) else '漏报'}|{off}|{r.maximum_prediction_date}|")
    lines=[
        '# 三城信息可行性试验（训练期）',
        '',
        f"固定6次新拟合已完成并独立核验，原3个完全相同的本地对照直接复用。新增邻城历史的整体RMSE相对本地变化{pct(past['rmse_all'],base['rmse_all']):+.1f}%，高值日变化{pct(past['rmse_high'],base['rmse_high']):+.1f}%，事件加权峰时成本变化{pct(past['weighted_timing_cost'],base['weighted_timing_cost']):+.1f}%。预设信息门槛{'通过' if gate['signal_gate'] else '未通过'}；本轮训练期严格对齐门槛{'通过' if gate['screen_solved'] else '未通过'}。**没有据此宣布峰值滞后问题已经解决。**",
        '',
        '|方案|整体RMSE|>75日RMSE|≤75日RMSE|峰时成本/天|漏报过程|误报过程|',
        '|---|---:|---:|---:|---:|---:|---:|',*rows,
        '',
        '浓度误差单位为 μg/m³。RMSE按全部1089个折外日的残差平方汇总，不是三个RMSE的简单平均。峰时成本使用观测峰超出75的幅度加权，漏报计3天；匹配峰日偏差另见逐事件表。这里的>75称高值日，未等同法定重污染等级。',
        '',
        '## 固定设计和时间边界',
        '',
        '- 原数据：长沙、湘潭、株洲各2185天，2015-03-01至2021-02-21；按Date逐日对齐，无补日期、无再次插补。未读邻城后续数值，也未打开旧2021-03至2022内部验证集或外层测试。',
        '- 三个扩展训练折：2018-03-01—2019-02-28、2019-03-01—2020-02-29、2020-03-01—2021-02-21。每折训练截止评估开始前8天，保留7天空档；2020折因闰年截止2020-02-22。',
        '- CatBoost固定1200棵、深度6、学习率0.03、seed42，没有评估集选树、提前停止、调权或事后再训练。仅一个固定seed，不能称三seed稳定性验证。',
        '- 首个模型完成保存后，运行记录遇到NumPy不支持Unicode日期数组max的错误。原始源码、协议和首个模型6份产物均冻结保留；独立恢复脚本仅以最后一个已排序日期修复记录，随后完成另外5次拟合，总计6次，未重训首模型。错误与恢复收据一并保留。',
        '- 主方案保留原46维，分别增加湘潭、株洲PM(t−1)、PM(t−2)、PM(t−3)、PM(t−1)−PM(t−2)，共8维。差分是既有lag的固定表征，不是额外独立观测。',
        '- S56另加入两城PM(t)，单列为同日空间估计对照。所有方案的本地环境量含当天全日值，因此本轮整体任务仍是当天估计；不能把同日邻城观测成绩当成提前一天预报成绩。',
        '- S56对P54才隔离“再加入同日两城PM”的信息增量；S56对L46同时包含历史与同日信息，不能全部归因于同日PM。',
        '- 这次检验真实空间信息增量，未运行新的GAN。不能把全训练期拟合的GAN用于更早的历史折。原有GAN/物化软约束代码、模型和结果保持原状；待信息方案成立后，才可在各自训练前缀内重新训练扩充链条。',
        '- 本轮树模型仅用固定RMSE损失；DI、RI作为输入特征，未在本轮训练或检验物化生成器损失。',
        '',
        '训练前冻结的信息门槛：主方案池化后的整体、高值、普通日RMSE均不增加，池化峰时成本严格降低，漏报和误报过程总数不增加，且至少两折峰时成本降低。严格对齐门槛还要求每折三类RMSE、漏报、误报、匹配峰时绝对偏差之和均不增加，每折最高真实过程偏差为0，并且该折预测全局最高日等于真实最高日。门槛未因结果而放宽；即使通过也只是本次训练期单seed检验。',
        '',
        '## 每折最高真实过程（全部保留）',
        '',
        '|折|方案|真实最高峰日|真实浓度|真峰日预测|匹配预测峰日|偏差/天|该折预测全局最高日|',
        '|---|---|---|---:|---:|---|---:|---|',*peaks,
        '',
        '正偏差为滞后，负偏差为提前。“真峰日预测”和“匹配预测峰顶浓度”不同，后者在逐事件CSV内；图中日期保持原样，未平移曲线。所有过程的幅度、匹配日期、漏报和误报计数均保留。',
        '',
        '## 可以据此判断什么',
        '',
        f"邻城同日对照的整体/高值RMSE为{same['rmse_all']:.2f}/{same['rmse_high']:.2f}，历史邻城主方案为{past['rmse_all']:.2f}/{past['rmse_high']:.2f}。这两组分别检验同步空间信息与昨日以前信息，不能相互替代。相关或成绩差异本身都不能证明输送因果关系。后续是否做风向输送图，应以历史主方案的逐折证据为依据，同时核实站点坐标、小时尺度和观测可用时刻，而非直接套大图模型。",
        '',
        '已有论文[PM₂.₅-GNN](https://arxiv.org/abs/2002.12898)和[Air-DualODE](https://arxiv.org/html/2410.19892v2)为引入空间依赖及显式物理动态提供参考。本轮只是固定树模型下的信息对照，没有复现这两篇完整方法，也未把“加入邻城”本身作为创新。原文和作者代码核对见[文献记录](E:/2026论文2/pm25_experiment/diagnostics/method_rethink_20261018/spatial_literature_note.md)。',
        '',
        '## 数据与专利边界',
        '',
        '湘潭原表在2017-12-31和2018-12-26有两条负PM₂.₅，属于物理无效值；株洲另有负MDA8及RH略越界。主试验按固定协议保留输入，未用异常分数删点；原本长沙RH的0—100裁剪沿用既有基线。anomaly_score不能可靠定位这些无效值或逐单元格CTGAN插补。城市标签来自用户给出的文件名，表内没有站点坐标；CTGAN拟合范围和插补标记仍未知，因此折外评估仍可能受上游预处理影响。详见[数据审查](E:/2026论文2/pm25_experiment/diagnostics/spatial_data_audit_20261018/审查结论.md)及[越界值清单](E:/2026论文2/pm25_experiment/diagnostics/spatial_data_audit_20261018/physical_domain_violations.csv)。',
        '',
        '本轮输入仍含DI=BLH×WS和RI_proxy=NO₂+MDA8。它们是环境特征，不是新增守恒方程；MDA8不是同时刻或日均O₃，不能把RI代理解释为严格化学守恒。原交底书的物化软约束作用于GAN生成器，并未规定峰时动力学。另经原文复核，已有AP参考B未低于0.6，固定109条扩充属于实验扩展，不能称严格触发原专利。详见[专利审查](E:/2026论文2/pm25_experiment/diagnostics/method_rethink_20261018/patent_task_audit.md)。',
        '',
        '这几个历史训练折此前用于过方法对照，旧内部验证年也已多次使用。本轮预先固定方案，不等于盲法注册或独立外测。讨论过的整段GRU路径模型已延期，未实现、未训练。',
        '',
        '## 文件',
        '',
        f"- [逐折结果]({(OUT/'fold_metrics.csv').as_posix()})、[逐事件结果]({(OUT/'event_metrics.csv').as_posix()})、[逐日真实与预测]({(OUT/'all_daily_predictions.csv').as_posix()})",
        f"- [固定协议]({(OUT/'protocol_before_training.json').as_posix()})、[判据结果]({(OUT/'screening_decision.json').as_posix()})",
        '- [独立审计](E:/2026论文2/pm25_experiment/diagnostics/spatial_information_review_20261018/audit_receipt.json)',
        f"- [三个最高过程图]({(report/'figures/Fig01_每折最高真实污染过程.png').as_posix()})、[三折完整时序图]({(report/'figures/Fig02_三个时间折完整时序.png').as_posix()})",
        ''
    ]
    target=report/'本轮结论.md'
    assert not target.exists(),'Do not overwrite an issued summary.'
    target.write_text('\n'.join(lines),encoding='utf-8')
    summary=pd.DataFrame([dict(arm=a,label=LABELS[a],**m[a]) for a in ARMS])
    summary.to_csv(report/'汇总结果.csv',index=False,encoding='utf-8-sig')
    print(summary.to_string(index=False))
    print(json.dumps(dict(report=str(target.resolve()),sha256=sha(target)),ensure_ascii=False))


if __name__=='__main__':main()
