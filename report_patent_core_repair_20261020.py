"""Figures and a provenance-aware report for the completed patent-core audit."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"outputs/patent_core_repair_20261020"

def read(p):return pd.read_csv(p,float_precision="round_trip")
def js(p):return json.loads(p.read_text(encoding="utf-8"))
def table(frame):return frame.to_markdown(index=False,floatfmt=".2f")

def main():
    audit=js(OUT/"independent_verification.json");assert audit["passed"]
    out=OUT/"report";out.mkdir(exist_ok=True)
    folder=OUT/"feature_screen_all_folds"
    metrics=read(folder/"evaluation/fold_metrics.csv")
    means=read(folder/"evaluation/mean_seed_metrics.csv").set_index("arm")
    per_fold=metrics.groupby(["fold","arm"],as_index=False).mean(numeric_only=True)
    pred=read(folder/"predictions.csv")
    ref=read(folder/"reference.csv")
    # HGB is deterministic for this data/configuration. Every seed is retained,
    # but repeating these fits is not independent statistical replication.
    assert pred.groupby(["date","fold","arm"]).predicted_pm25.nunique().max()==1
    draws=pred.groupby(["date","fold","arm"],as_index=False).predicted_pm25.mean()
    draws=draws.merge(ref,on=["date","fold"],validate="many_to_one")
    draws.to_csv(out/"figure_data_all_dates.csv",index=False)
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["SimSun","DejaVu Sans"],
        "font.size":8.5,"axes.unicode_minus":False,"axes.linewidth":.7,"xtick.direction":"in",
        "ytick.direction":"in","pdf.fonttype":42,"svg.fonttype":"none","savefig.dpi":300})
    fig,axs=plt.subplots(2,3,figsize=(7.1,5.2))
    colors={"selected_environment":"#9a9a9a","full_environment":"#276b9b"}
    for j,(key,title) in enumerate([("rmse_all","整体"),("rmse_high","高值日（>75）"),("rmse_clean","普通日（≤75）")]):
        ax=axs[0,j]
        for arm,dx in [("selected_environment",-.18),("full_environment",.18)]:
            values=per_fold[per_fold.arm==arm].sort_values("fold")[key].to_numpy()
            bars=ax.bar(np.arange(3)+dx,values,width=.34,color=colors[arm],edgecolor="none")
            for bar,value in zip(bars,values):
                ax.text(bar.get_x()+bar.get_width()/2,value+.7,f"{value:.1f}",ha="center",fontsize=6.5)
        ax.set_xticks(range(3),["2018","2019","2020"]);ax.set_ylim(0,per_fold[key].max()*1.23)
        ax.set_title(f"({chr(97+j)}) {title}",loc="left",fontsize=9)
        ax.set_ylabel(r"RMSE / ($\mathrm{\mu g\,m^{-3}}$)")
    peakrows=[]
    for j,fold in enumerate([2018,2019,2020]):
        r=ref[ref.fold==fold].copy();peak=r.loc[r.reference_pm25.idxmax()]
        date=pd.Timestamp(peak.date)
        ax=axs[1,j]
        window=r[pd.to_datetime(r.date).between(date-pd.Timedelta(days=5),date+pd.Timedelta(days=5))]
        ax.plot(pd.to_datetime(window.date),window.reference_pm25,"o-",color="#222222",lw=1.1,ms=2.7,zorder=3)
        for arm in colors:
            g=draws[(draws.fold==fold)&(draws.arm==arm)&draws.date.isin(window.date)].sort_values("date")
            ax.plot(pd.to_datetime(g.date),g.predicted_pm25,color=colors[arm],
                    ls="--" if arm=="selected_environment" else "-",lw=1.15)
            peakrows.append(dict(fold=fold,peak_date=peak.date,reference=float(peak.reference_pm25),arm=arm,
                                prediction=float(g.loc[g.date==peak.date,"predicted_pm25"].iloc[0])))
        ax.set_title(f"({chr(100+j)}) {peak.date}",loc="left",fontsize=9)
        ax.set_ylabel(r"PM$_{2.5}$ / ($\mathrm{\mu g\,m^{-3}}$)")
        ax.set_ylim(bottom=0);ax.xaxis.set_major_locator(mdates.DayLocator(interval=4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        ax.tick_params(axis="x",labelsize=8)
    for ax in axs.flat:ax.spines[["top","right"]].set_visible(False)
    handles=[Line2D([0],[0],color="#222222",marker="o",lw=1,ms=3,label="原表参考"),
             Line2D([0],[0],color=colors["selected_environment"],ls="--",lw=2,label="筛选后环境变量"),
             Line2D([0],[0],color=colors["full_environment"],lw=2,label="完整环境变量")]
    fig.legend(handles=handles,loc="upper center",ncol=3,frameon=False,bbox_to_anchor=(.52,1.0))
    fig.subplots_adjust(left=.09,right=.985,bottom=.08,top=.90,hspace=.38,wspace=.42)
    for ext in ["png","pdf","svg"]:fig.savefig(out/f"特征筛选对照.{ext}")
    plt.close(fig)
    pd.DataFrame(peakrows).to_csv(out/"highest_reference_days.csv",index=False)
    mix=read(OUT/"covariance_mixture_audit.csv")
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.85))
    b=mix.drop_duplicates("fold").sort_values("fold")
    axes[0].bar(range(3),b.B,color="#879ca5",width=.55)
    axes[0].axhline(.6,color="#aa4536",lw=1,ls="--")
    axes[0].set_ylim(0,1);axes[0].set_xticks(range(3),["2018","2019","2020"])
    axes[0].set_title("(a) 扩充触发条件",loc="left");axes[0].set_ylabel("均衡指数 B")
    axes[0].text(2.45,.61,"阈值 0.60",ha="right",va="bottom",fontsize=8)
    for i,v in enumerate(b.B):axes[0].text(i,v+.025,f"{v:.3f}",ha="center")
    for mode,dx,color,label in [("natural",-.18,"#276b9b","自然频率"),
                              ("inverse_quota",.18,"#ad6555","倒数配额频率")]:
        q=mix[(mix.feature=="RI_proxy")&(mix.population==mode)].sort_values("fold")
        axes[1].bar(np.arange(3)+dx,q.correlation,width=.34,color=color,label=label)
    axes[1].axhline(0,color="black",lw=.7);axes[1].set_ylim(-.2,.25)
    axes[1].set_xticks(range(3),["2018","2019","2020"]);axes[1].set_ylabel(r"Corr(PM$_{2.5}$, RI)")
    axes[1].set_title("(b) 相同真实样本，改变类别频率",loc="left");axes[1].legend(frameon=False,fontsize=8)
    for ax in axes:ax.spines[["top","right"]].set_visible(False)
    fig.subplots_adjust(left=.08,right=.98,bottom=.14,top=.86,wspace=.33)
    for ext in ["png","pdf","svg"]:fig.savefig(out/f"专利核心诊断.{ext}")
    plt.close(fig)
    renamed={"selected_environment":"筛选后变量","full_environment":"完整环境变量",
             "real_only":"未扩充","quota_resample":"配额重采样","GAN_joint":"原梯度 GAN","GAN_pm_only":"PM 梯度 GAN"}
    aggregate=means.reset_index()[["arm","rmse_all","rmse_high","rmse_clean","n_missed_events","n_false_predicted_events","matched_peak_time_mae"]]
    aggregate["arm"]=aggregate.arm.map(renamed)
    aggregate.columns=["方案","整体RMSE","高值RMSE","普通日RMSE","漏报过程","误报过程","匹配峰时MAE/天"]
    fold_table=per_fold[["fold","arm","rmse_all","rmse_high","rmse_clean"]].copy()
    fold_table["arm"]=fold_table.arm.map(renamed)
    stage1=read(OUT/"evaluation/mean_seed_metrics.csv")
    stage2=read(OUT/"feature_screen_ablation/evaluation/mean_seed_metrics.csv")
    comparison=pd.concat([stage1.assign(inputs="筛选6变量"),stage2.assign(inputs="完整20变量")])
    comparison=comparison[["inputs","arm","rmse_all","rmse_high","rmse_clean","n_missed_events","n_false_predicted_events"]]
    comparison.arm=comparison.arm.map(renamed)
    quality=read(OUT/"generation_quality.csv")
    table_peaks=metrics[["fold","seed","arm","peak_date","peak_observed","peak_prediction",
                       "maximum_prediction_date","global_peak_date_offset_days","highest_event_offset_days"]]
    table_peaks.to_csv(out/"所有种子_最高峰及峰日偏差.csv",index=False,encoding="utf-8-sig")
    gains=100*(1-means.loc["full_environment",["rmse_all","rmse_high","rmse_clean"]]/means.loc["selected_environment",["rmse_all","rmse_high","rmse_clean"]])
    report=f"""# 专利核心排查与本轮结果

确认了一个可重复的改进方向：保留 AP 聚类的原筛选方式，但下游 HGB 使用完整环境变量。三个历史折的整体、高值和普通日 RMSE 均下降。这里是专利 S02 的实现扩展，不能声称严格逐条复现，也不能把这项收益记作 GAN 或物化约束的收益。

## 公平对照

两组使用相同原表、时间划分、HGB 参数，没有新增生成样本，也没有邻城或当天长沙 PM₂.₅ 输入。AP 特征仍按 Pearson/VIF 筛选，DI 与 RI 强制保留；只改变下游估计器输入。2018、2019 折筛选后 6 变量，2020 折 5 变量；完整输入均为 20 个环境变量。

{table(aggregate)}

对应降幅：整体 {gains['rmse_all']:.1f}%，高值 {gains['rmse_high']:.1f}%，普通日 {gains['rmse_clean']:.1f}%。三个 seed 的真实样本 HGB 预测完全一致；不是三次独立的统计重复。54 个污染过程的漏报从 30 降至 21，误报从 43 降至 26。匹配峰时 MAE 从 0.83 变成 0.88 天，匹配过程数也由 24 变成 33，因此不能据此声称峰时问题解决。

{table(fold_table)}

时间折：2018-03-01—2019-02-28、2019-03-01—2020-02-29、2020-03-01—2021-02-21；各训练截止日前置 7 个完整空档日。合计 1089 天，122 个参考高值日。环境输入信息量与既有邻城组合模型不同，不能拿本表 22.88 和邻城模型 8.31 比较后声称退步或提升。

## 专利核心的问题

1. **B 阈值不触发。** 三个训练折 B 为 0.803、0.792、0.753，均高于 0.60。严格执行时应走“不扩充”分支；本次 GAN 明确标为强制机制消融，没有调阈值凑触发。
2. **倒数配额改变总体相关性。** 原始自然频率下 PM–RI 相关系数为 0.155、0.082、0.071；按原始倒数配额重加权同一批真实样本后变为 −0.113、−0.073、−0.125。主要变化来自簇间组成。此问题在早期工作已有讨论，本轮在当前受限前缀重新确认，不作为新发现或创新。
3. **稀有簇不等于有足够支持的高污染机制。** 2018 训练折的最高值簇仅 3 个真实端点，却分配到 326 个新增样本中的 105 个。数量增加不能自动增加独立信息。
4. **总体协方差不是样本保真检验。** RI 整体加常数不改变协方差，PM 全变成常数也能使两项符号惩罚为零。数值反例已复核；不能把“物化损失为零”解释成峰值正确或化学机制已验证。
5. **线性筛选限制当前非线性估计器。** 本轮固定模型后保留完整环境变量，在全部历史折都减少误差。这是当前可继续采用的特征分工方向；不说明应取消专利中的 AP、GAN 或物化部分。

## 本轮 GAN 检验

最早的时间折先固定协议，配对训练 6 个 GAN：3 个 seed × 原梯度/仅 PM 接收协方差梯度。LSTM、联合环境输出、物化软约束、峰值软惩罚均保留；同一初始化、批顺序、噪声、生成条件。每次 20 个预训练 epoch + 80 个对抗 epoch，取最后 checkpoint。新处理只切断物化项对环境输出坐标的直接梯度；共享参数仍会改变环境。

该修改没有通过原先判据。6 个未筛选生成库的类别匹配率仅 {quality.class_match_fraction.min()*100:.1f}%～{quality.class_match_fraction.max()*100:.1f}%，虽然自然频率重加权后的 DI/RI 符号均达标，仍不能称为合格扩充。全部失败输出保留。原梯度与改动梯度均为研究实现，包含类嵌入、较宽判别器、WGAN-GP、重建和矩损失等已披露扩展。

{table(comparison)}

上表仅是 2018 折配对诊断。完整环境下 PM 梯度候选的误差变小，但误报过程仍高于未扩充，生成质量也未合格，因此没有采用。生成库刻意不做筛选是为了比较同一生成预算的原始输出；不代表已经完成专利 S05 的合格样本交付。

## 处理决定

- 下游输入采用“完整环境变量”作为下一轮候选；AP 保留筛选集，DI/RI 保留。该扩展已有三个历史折方向一致的证据，但尚未做独立新时间验证。
- 不采用 PM-only 物化梯度方案，不把已知不合格生成样本写入正式训练集，不以改变相关性符号作为修好模型的唯一证据。
- 专利严格分支、强制机制消融、邻城信息对照分别记录。既有 C 模型和全部旧结果保持不变。
- 峰值问题尚未彻底解决。下图完整显示三个最高参考日，包括仍然低估的 2019-09-21。

## 核验与边界

本轮共新训练 6 个 GAN、36 个 HGB，另重用 6 份已经完成的 2018 HGB；没有重复训练这 6 份模型。重放 6 份首个对抗生成器更新的梯度、6 份生成库、42 组预测（含重用），梯度/生成/预测最大差异均为 0，RMSE 差异不超过 {audit['max_metric_abs_error']:.2g}。

数值访问不超过 2021-02-21，外层测试未使用，原始目标未替换，曲线未平移。后续特征试验是在看到首轮结果后提出的探索性检查；全部历史折已多次用于开发，不能当独立盲测证据。原表 CTGAN 插补来源标记和日均窗口未知，因此图中称“原表参考”，不称认证实测。RI 使用 NO₂+MDA8 代理；它不是已验证的反应动力学或守恒约束。

原交底书还存在 Sigmoid 与 WGAN 评分定义、按测试集选扩充量、日/小时表述的歧义。本轮沿用已有显式 WGAN-GP 扩展、历史开发折与按日任务，没有宣称这些细节完全等同原文。
"""
    (out/"本轮结论.md").write_text(report,encoding="utf-8")
    aggregate.to_csv(out/"三折结果汇总.csv",index=False,encoding="utf-8-sig")
    comparison.to_csv(out/"GAN配对实验结果.csv",index=False,encoding="utf-8-sig")
    print(out)

if __name__=="__main__":main()
