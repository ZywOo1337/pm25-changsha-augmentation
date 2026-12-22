"""Deliver a candid fixed-protocol generator/mass repair report and figures."""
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
OUT=ROOT/"outputs/patent_lipschitz_repair_20261020"
PREV=ROOT/"outputs/patent_core_repair_20261020"

def read(p):return pd.read_csv(p,float_precision="round_trip")
def js(p):return json.loads(p.read_text(encoding="utf-8"))
def table(d):return d.to_markdown(index=False,floatfmt=".2f")

def main():
    a=js(OUT/"independent_verification.json");b=js(OUT/"anchor_mass/independent_verification.json")
    assert a["passed"] and b["passed"]
    report=OUT/"report";report.mkdir(exist_ok=True)
    qual=read(OUT/"qualification_summary.csv")
    eq=read(OUT/"evaluation/mean_seed_metrics.csv").set_index("arm")
    mass=read(OUT/"anchor_mass/evaluation/mean_seed_metrics.csv").set_index("arm")
    fields=["rmse_all","rmse_high","rmse_clean","n_missed_events","n_false_predicted_events","matched_peak_time_mae"]
    rows=[]
    for source,arm,label in [(eq,"real_only","未扩充"),
        (eq,"GP_phys_qualified","GP＋物化＋资格检查"),
        (eq,"LP_phys_qualified","LP＋物化＋资格检查"),
        (mass,"LP_phys_GAN_mass","LP＋物化＋端点权重校正"),
        (mass,"LP_phys_duplicate_mass","对应真实样本重复＋同权重"),
        (mass,"LP_no_cov_GAN_mass","LP去协方差约束＋同权重")]:
        rows.append(dict(方案=label,**source.loc[arm,fields].to_dict()))
    summary=pd.DataFrame(rows)
    summary.columns=["方案","整体RMSE","高值RMSE","普通日RMSE","漏报过程","误报过程","匹配峰时MAE/天"]
    summary.to_csv(report/"方案汇总.csv",index=False,encoding="utf-8-sig")
    qm=qual[["seed","route","n_generated","n_requested","qualified","natural_mean_max_standardized_error","within_class_PM_standard_deviation_ratio"]].copy()
    qm["n_generated"]=qm.n_generated.fillna(0).astype(int)
    qm.to_csv(report/"所有生成集合资格.csv",index=False,encoding="utf-8-sig")
    fm=read(OUT/"anchor_mass/evaluation/fold_metrics.csv")
    seeds=fm[fm.arm=="LP_phys_GAN_mass"][["seed","rmse_all","rmse_high","rmse_clean","n_missed_events","n_false_predicted_events",
        "peak_date","peak_observed","peak_prediction","maximum_prediction_date","global_peak_date_offset_days","highest_event_offset_days"]].copy()
    seeds["used_synthetic"]=seeds.seed.map(qual[qual.route=="LP_phys"].set_index("seed").qualified)
    seeds.to_csv(report/"三个种子_峰值与全部指标.csv",index=False,encoding="utf-8-sig")
    # Apply the original adoption criteria without selecting a seed.
    reasons=[]
    if not bool(qual[qual.route=="LP_phys"].qualified.all()):reasons.append("LP physics bank does not qualify for all three seeds")
    for seed in [42,2026,3407]:
        s=fm[(fm.seed==seed)&(fm.arm=="LP_phys_GAN_mass")].iloc[0]
        real=fm[(fm.seed==seed)&(fm.arm=="real_only")].iloc[0]
        dup=fm[(fm.seed==seed)&(fm.arm=="LP_phys_duplicate_mass")].iloc[0]
        if s.rmse_all>real.rmse_all:reasons.append(f"seed{seed}: overall RMSE worsens")
        if s.rmse_high>.95*real.rmse_high:reasons.append(f"seed{seed}: high RMSE reduction below5%")
        if s.rmse_clean>1.01*real.rmse_clean:reasons.append(f"seed{seed}: ordinary RMSE exceeds1% tolerance")
        if s.n_missed_events>real.n_missed_events or s.n_false_predicted_events>real.n_false_predicted_events:
            reasons.append(f"seed{seed}: missed or false events increase")
        if s.rmse_all>=dup.rmse_all or s.rmse_high>=dup.rmse_high:
            reasons.append(f"seed{seed}: no joint improvement over weighted duplicates")
    assert reasons
    (OUT/"adoption_decision.json").write_text(json.dumps(dict(adopt=False,reasons=reasons,
        prior_checkpoint_retained=True,validation_scope="2018 historical development fold"),ensure_ascii=False,indent=2),encoding="utf-8")
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["SimSun","DejaVu Sans"],
        "font.size":9,"axes.unicode_minus":False,"axes.linewidth":.7,"xtick.direction":"in","ytick.direction":"in",
        "pdf.fonttype":42,"svg.fonttype":"none","savefig.dpi":300})
    # Explicitly display all seeds, including the quality-rejected fallback.
    pred=read(OUT/"anchor_mass/predictions.csv")
    ref=read(PREV/"reference.csv")
    target=ref.loc[ref.reference_pm25.idxmax()]
    peakdate=pd.Timestamp(target.date)
    dates=pd.to_datetime(ref.date)
    chosen=ref[dates.between(peakdate-pd.Timedelta(days=5),peakdate+pd.Timedelta(days=5))]
    fig,axes=plt.subplots(1,3,figsize=(7.1,2.9),sharey=True)
    for ax,seed in zip(axes,[42,2026,3407]):
        ax.plot(pd.to_datetime(chosen.date),chosen.reference_pm25,"o-",color="#222222",lw=1,ms=2.8)
        for arm,color,style in [("real_only","#999999","--"),("LP_phys_GAN_mass","#216e9b","-")]:
            p=pred[(pred.seed==seed)&(pred.arm==arm)].set_index("date").loc[chosen.date]
            ax.plot(pd.to_datetime(chosen.date),p.predicted_pm25,color=color,ls=style,lw=1.25)
        ax.set_title(f"seed {seed}"+("\n资格未通过，回退" if seed==2026 else ""),fontsize=9,loc="left")
        ax.set_ylim(0,300);ax.set_yticks([0,100,200,300])
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=4));ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        ax.spines[["top","right"]].set_visible(False)
        row=seeds[seeds.seed==seed].iloc[0]
        ax.text(.03,.95,f"峰值估计：{row.peak_prediction:.1f}",transform=ax.transAxes,va="top",fontsize=8)
    axes[0].set_ylabel(r"PM$_{2.5}$ / ($\mathrm{\mu g\,m^{-3}}$)")
    handles=[Line2D([0],[0],color="#222222",marker="o",ms=3,label="原表参考"),
             Line2D([0],[0],color="#999999",ls="--",label="未扩充"),
             Line2D([0],[0],color="#216e9b",label="LP＋物化＋权重校正")]
    fig.legend(handles=handles,loc="upper center",ncol=3,frameon=False,bbox_to_anchor=(.53,1))
    fig.supxlabel("2018 年日期（月–日）",fontsize=9,y=.01)
    fig.subplots_adjust(left=.08,right=.99,bottom=.20,top=.73,wspace=.16)
    for ext in ["png","pdf","svg"]:fig.savefig(report/f"三个种子_最高参考峰.{ext}")
    plt.close(fig)
    # Comparable errors and false events, including rejected-seed fallback.
    bar=summary.iloc[[0,2,3]].copy();labels=["未扩充","等权扩充","校正权重"]
    fig,axes=plt.subplots(1,3,figsize=(7.1,2.7))
    for ax,key,title in zip(axes,["整体RMSE","高值RMSE","误报过程"],["(a) 整体误差","(b) 高值日误差","(c) 误报过程"]):
        bars=ax.bar(range(3),bar[key],color=["#999999","#c08d72","#216e9b"],width=.58)
        ax.set_xticks(range(3),labels,fontsize=8);ax.set_ylim(0,float(bar[key].max())*1.25)
        ax.set_title(title,loc="left",fontsize=9)
        ax.spines[["top","right"]].set_visible(False)
        for p,value in zip(bars,bar[key]):ax.text(p.get_x()+p.get_width()/2,value+bar[key].max()*.025,f"{value:.2f}",ha="center",fontsize=8)
        ax.set_ylabel(r"RMSE / ($\mathrm{\mu g\,m^{-3}}$)" if key!="误报过程" else "三 seed 平均过程数")
    fig.supxlabel("LP＋物化约束；2018 开发折，三个 seed（含资格回退）",fontsize=8,y=.025)
    fig.subplots_adjust(left=.08,right=.98,bottom=.22,top=.86,wspace=.45)
    for ext in ["png","pdf","svg"]:fig.savefig(report/f"修复前后误差与误报.{ext}")
    plt.close(fig)
    diag=read(OUT/"critic_regularizer_diagnostic.csv")
    rat=(diag.GP_gradient_l2/diag.adversarial_gradient_l2)
    text=f"""# GAN 稳定性与扩充权重修复

本轮完成两项实现修改：单边判别器梯度惩罚，以及真实端点与其生成样本共享权重。前者改善生成集合稳定性，后者减轻等权扩充引起的普通日误差上升；完整判据仍未通过，未替换现有保留模型。

## 任务与核心

当天长沙浓度估计，输入为完整 20 个当天环境变量。保留训练内 AP 聚类、倒数低频配额、连续七日 LSTM 条件、PM/环境联合生成、DI/RI 软约束和峰值软惩罚。B=0.802555 高于交底书 0.60，严格分支不触发扩充；本轮为明确标识的强制机制消融。RI=NO₂+MDA8 仍只是代理。

训练截止 2018-02-21，空档 7 天，开发期 2018-03-01—2019-02-28，共 365 天、40 个高值参考日、18 个污染过程。仅最早时间折的机制试验，不能与上轮三折合计的 22.88 直接比较，也不能与使用邻城浓度的 C 模型比较。

## 已修改和验证的内容

**1. 判别器正则化。** 保持所有网络、损失权重、训练次数和随机序列，仅把判别器 `(norm−1)²` 改为 `max(norm−1,0)²`。这是 [Petzka 等的 WGAN-LP](https://arxiv.org/pdf/1709.08894v2) 式(8)，已核对[作者代码](https://github.com/lukovnikov/improved_wgan_training/blob/master/gan_toy.py#L95-L110)。原 [WGAN-GP](https://arxiv.org/abs/1704.00028) 的双边公式没有写错；这里是对正则化选择的受控检验，不称代码 bug 或新算法发明。

相同初始批次上，原 GP 项的参数梯度范数是对抗项的 {rat.min():.1f}～{rat.max():.1f} 倍，所有输入梯度范数均低于 1。这个数字只描述第一批次，不代表所有训练步。LP 不在这一批次强迫梯度增大，训练后生成质量出现改善。

**2. 真正执行生成资格检查。** 每个配额位置预先固定 64 次候选、噪声与真实历史条件。按既定顺序选第一个通过类别、非负/边界、训练值域和历史变化范围检查的候选；再检查完整配额、自然频率下的 DI/RI 协方差、均值偏移和类内 PM 离散度。训练值域和变化范围是经验支持检查，不是化学定律。阈值在新训练前固定。

{table(qm)}

原 GP+物化有 1/3 个集合通过；LP+物化有 2/3 个集合通过。seed2026 的 LP 只得到 323/326 个合格样本，缺额来自 AP 类别编号 5（编号从 0 开始），未补入不合格值、未改阈值，整组回退未扩充模型。seed3407 的旧 GP 没有可接受候选，零行文件也正常纳入核验。

**3. 扩充后的训练权重。** 原最高值簇只有 3 个真实样本，却分配 105 个新增样本；等权加入后该簇未归一化权重从 3 增至 108。生成数量与独立信息量不能等同。

本轮追加探索试验：同一真实端点衍生 k 个合格样本，则真实端点及各衍生样本的权重都为 1/(1+k)，每个端点的总权重严格保持 1。生成配额和样本内容均不改，DI/RI 仍保留。该处理扩展了下游训练方式，不再让倒数配额直接改变类别的总损失权重。

HGB 的分箱和最小叶样本数仍可能受重复行影响，因此加入“对应真实样本重复＋相同权重”的对照，不能仅凭权重相同就声称模型完全不变。

## 同一开发折的完整结果

{table(summary)}

数值是三个 seed 指标均值。资格失败时按固定规则回退原模型，这不是三个成功扩充模型的均值。LP 端点权重校正对照：整体 27.36→27.09，高值 57.27→55.75，普通日 20.91→21.01，误报过程 8→9.67。相对等权 LP，普通日恶化减轻，但高值收益也缩小。未达到全部种子改善、高值至少下降 5%、误报不增加的完整标准。

去协方差约束的配对消融已经运行，未以更有利的 seed 选择物化结论。当前有限结果不足以把所有提升归因于物化机制。

{table(seeds)}

最高参考日为 2018-12-01，参考值 265.4。修正候选三个 seed 当日估计为 140.45、96.71（资格回退）、111.69，仍然低估。匹配到该污染过程的峰日偏差均为 0，但各模型全年的最高预测日仍在 12 月 24—25 日；局部事件对齐不等于全局最高峰识别正确。

## 决定与核验

不采用为最终模型，不把 seed42 的改善当作整套方法成功。本轮没有扩大至更多年份训练，因为预定资格和收益判据未通过。当前可保留的工程改进是：完整记录资格失败、自动回退、生成样本来源与端点质量权重；LP 仍是待进一步验证的候选。

新增 6 个 GAN、26 个 HGB；复用原 3 个 GP checkpoint 和已完成的对照模型。核验 187776 个候选、6 对判别器/生成器首次更新梯度、51 组预测重放。梯度最大差异 {a['max_gradient_absolute_error']:.1f}，预测最大差异 {max(a['max_prediction_error'],b['max_prediction_error']):.1f}；生成重放的最大尺度归一差异 {a['max_generated_scaled_error']:.3g}。10 个权重校正模型的每端点总权重误差不超过 {b['max_parent_mass_error']:.3g}。

所有训练/筛选规则只使用各自训练前缀；未替换原表目标，未平移预测曲线，未读取 2021-02-21 之后的数值，未使用外层测试。权重试验是在看到本轮等权结果后提出的探索，单独保留协议。历史开发折反复使用，不能当独立盲测。保留原模型和全部失败结果。
"""
    (report/"本轮结论.md").write_text(text,encoding="utf-8")
    print(report)

if __name__=="__main__":main()
