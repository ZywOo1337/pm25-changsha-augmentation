"""Report complete fixed arms; plots never choose a favourable seed."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from pm25_pipeline_v2 import load_frames

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"outputs/patent_regional_bridge_20261020"
SEEDS=[42,2026,3407];FOLDS=["2018","2019","2020"]
LABELS={"E20_reference":"仅长沙环境（旧机制对照）","N22_direct":"加邻城信息，直接估计",
        "N22_residual":"邻城基准＋本地偏差，未扩充","G_off":"相同输入＋无邻城条件GAN",
        "G_on":"相同输入＋邻城条件GAN","D_off":"无条件组对应真实样本重复",
        "D_on":"条件组对应真实样本重复"}
ORDER=list(LABELS)
KEYS=["rmse_all","rmse_high","rmse_clean","n_missed_events","n_false_predicted_events","matched_peak_time_mae"]
CN=["整体RMSE","高值RMSE","普通日RMSE","漏报过程","误报过程","匹配峰时MAE/天"]
def read(p):return pd.read_csv(p,float_precision="round_trip",dtype={"fold":str})
def js(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def table(t):return t.to_markdown(index=False,floatfmt=".2f")
def main():
    verification=js(OUT/"independent_verification.json");assert verification["passed"]
    report=OUT/"report";report.mkdir(exist_ok=True)
    pred=read(OUT/"predictions.csv");ref=read(OUT/"reference.csv")
    fold=read(OUT/"evaluation/fold_metrics.csv");pool=read(OUT/"evaluation/pooled_metrics.csv")
    metrics=read(OUT/"evaluation/mean_seed_metrics.csv").set_index("arm")
    # Independently recompute per-seed pooled errors from date-aligned rows.
    for row in pool.itertuples(index=False):
        p=pred[(pred.seed==row.seed)&(pred.arm==row.arm)].merge(ref,on=["fold","date"],validate="one_to_one")
        error=p.predicted_pm25.to_numpy()-p.reference_pm25.to_numpy();high=p.reference_pm25.to_numpy()>75
        for mask,name in [(np.ones(len(p),bool),"rmse_all"),(high,"rmse_high"),(~high,"rmse_clean")]:
            assert abs(float(np.sqrt(np.mean(error[mask]**2)))-getattr(row,name))<1e-9
    summary=metrics.loc[ORDER,KEYS].reset_index().rename(columns={"arm":"方案",**dict(zip(KEYS,CN))})
    summary["方案"]=summary["方案"].map(LABELS)
    summary.to_csv(report/"全部方案_三seed池化指标均值.csv",index=False,encoding="utf-8-sig")
    peakcols=["fold","seed","arm","peak_date","peak_observed","peak_prediction","maximum_prediction_date",
        "global_peak_date_offset_days","highest_event_matched","highest_event_offset_days","n_missed_events",
        "n_false_predicted_events","rmse_all","rmse_high","rmse_clean"]
    fold[peakcols].to_csv(report/"全部方案_每年每seed峰值及误差.csv",index=False,encoding="utf-8-sig")
    banks=pd.DataFrame(js(OUT/"all_qualifications.json"))
    q=banks[["fold","seed","route","n_generated","n_requested","qualified","admitted_rows"]]
    q.to_csv(report/"全部生成集合资格.csv",index=False,encoding="utf-8-sig")
    reasons=[]
    if not banks[banks.route=="on"].qualified.all():reasons.append("Not all nine conditional banks qualify.")
    for seed in SEEDS:
        p=pool[pool.seed==seed].set_index("arm");new=p.loc["G_on"]
        for control in ["N22_residual","D_on"]:
            base=p.loc[control]
            if not new.rmse_all<base.rmse_all:reasons.append(f"{seed}: overall does not improve versus {control}")
            if not new.rmse_high<=.95*base.rmse_high:reasons.append(f"{seed}: high reduction below5% versus {control}")
        base=p.loc["N22_residual"]
        if new.rmse_clean>1.01*base.rmse_clean:reasons.append(f"{seed}: ordinary increases more than1%")
        for name in ["n_missed_events","n_false_predicted_events"]:
            if new[name]>base[name]:reasons.append(f"{seed}: {name} increases")
    peaks=fold[fold.arm=="G_on"]
    solved=bool(peaks.highest_event_matched.all() and (peaks.highest_event_offset_days==0).all()
        and (peaks.global_peak_date_offset_days==0).all())
    if not solved:reasons.append("Not all nine highest-event/global-maximum dates match.")
    (OUT/"adoption_decision.json").write_text(json.dumps(dict(adopt=not reasons,peak_problem_solved=solved,
        reasons=reasons,previous_model_retained=True,scope="Repeated historical development folds"),ensure_ascii=False,indent=2),encoding="utf-8")
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["SimSun","DejaVu Sans"],"font.size":9,
        "axes.unicode_minus":False,"axes.linewidth":.7,"xtick.direction":"in","ytick.direction":"in",
        "savefig.dpi":300,"pdf.fonttype":42,"svg.fonttype":"none"})
    colors={"E20_reference":"#a3a3a3","N22_residual":"#bd8057","G_on":"#236b91"}
    display=["E20_reference","N22_residual","G_on"]
    legend=[Line2D([0],[0],color="#222",marker="o",ms=3,label="原表参考"),
            Line2D([0],[0],color=colors["E20_reference"],ls="--",label="旧环境对照"),
            Line2D([0],[0],color=colors["N22_residual"],label="邻城基准，未扩充"),
            Line2D([0],[0],color=colors["G_on"],label="邻城条件GAN")]
    fig,axes=plt.subplots(1,3,figsize=(7.2,2.85),sharey=True)
    for ax,year in zip(axes,FOLDS):
        r=ref[ref.fold==year];peak=r.loc[r.reference_pm25.idxmax()]
        dt=pd.to_datetime(r.date);pk=pd.Timestamp(peak.date)
        r=r[dt.between(pk-pd.Timedelta(days=5),pk+pd.Timedelta(days=5))]
        ax.plot(pd.to_datetime(r.date),r.reference_pm25,"o-",color="#222",ms=2.5,lw=1.1,zorder=5)
        for arm in display:
            p=pred[(pred.fold==year)&(pred.arm==arm)].pivot(index="date",columns="seed",values="predicted_pm25").loc[r.date,SEEDS]
            ax.plot(pd.to_datetime(r.date),p.mean(axis=1),color=colors[arm],ls="--" if arm=="E20_reference" else "-",lw=1.15)
            if arm=="G_on":ax.fill_between(pd.to_datetime(r.date),p.min(axis=1),p.max(axis=1),color=colors[arm],alpha=.16,lw=0)
        ax.set_title(f"({chr(97+FOLDS.index(year))}) {peak.date}",loc="left",fontsize=9)
        ax.set_ylim(0,300);ax.set_yticks([0,100,200,300])
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=4));ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel(r"PM$_{2.5}$ / ($\mathrm{\mu g\,m^{-3}}$)")
    fig.legend(handles=legend,loc="upper center",ncol=2,frameon=False,bbox_to_anchor=(.54,1.025),fontsize=8)
    fig.supxlabel("日期（月–日）；曲线为三 seed 均值，浅带为最小—最大范围",fontsize=8,y=.02)
    fig.subplots_adjust(left=.08,right=.99,bottom=.21,top=.70,wspace=.18)
    for ext in ["png","pdf","svg"]:fig.savefig(report/f"三个年份_最高参考峰.{ext}")
    plt.close(fig)
    fig,axes=plt.subplots(3,1,figsize=(7.2,5.3))
    for ax,year in zip(axes,FOLDS):
        r=ref[ref.fold==year];d=pd.to_datetime(r.date)
        ax.plot(d,r.reference_pm25,color="#222",lw=.65,label="原表参考")
        p=pred[(pred.fold==year)&(pred.arm=="G_on")].pivot(index="date",columns="seed",values="predicted_pm25").loc[r.date,SEEDS]
        ax.plot(d,p.mean(axis=1),color=colors["G_on"],lw=.7,label="邻城条件GAN（含资格回退）")
        ax.fill_between(d,p.min(axis=1),p.max(axis=1),color=colors["G_on"],alpha=.18,lw=0)
        ax.set_title(f"{r.date.iloc[0]} — {r.date.iloc[-1]}",loc="left",fontsize=8)
        ax.set_ylim(0,300);ax.set_yticks([0,100,200,300])
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3));ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.spines[["top","right"]].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=2,frameon=False,fontsize=8)
    fig.supylabel(r"PM$_{2.5}$ / ($\mathrm{\mu g\,m^{-3}}$)",x=.02,fontsize=9)
    fig.supxlabel("日期；曲线为三 seed 均值，浅带为最小—最大范围（不是置信区间）",fontsize=8,y=.01)
    fig.subplots_adjust(left=.085,right=.99,bottom=.10,top=.89,hspace=.48)
    for ext in ["png","pdf","svg"]:fig.savefig(report/f"全部1089日_参考与估计.{ext}")
    plt.close(fig)
    primary=metrics.loc["G_on"];base=metrics.loc["N22_residual"];oldenv=metrics.loc["E20_reference"]
    counts=banks.groupby("route").qualified.sum()
    peaksmall=peaks[["fold","seed","peak_date","peak_observed","peak_prediction","maximum_prediction_date",
        "highest_event_matched","highest_event_offset_days"]]
    source=load_frames(ROOT/"data/multicity_training_prefix_20261018")
    source={city:frame.set_index("Date") for city,frame in source.items()}
    evidence=[]
    support=[]
    for year in FOLDS:
        group=peaks[peaks.fold==year]
        date=group.peak_date.iloc[0]
        neighbours=[max(float(source[c].loc[date,"PM25"]),0.) for c in ["湘潭","株洲"]]
        observed=float(source["长沙"].loc[date,"PM25"])
        evidence.append(dict(年份=year,日期=date,长沙参考=observed,湘潭同日=neighbours[0],株洲同日=neighbours[1],
            邻城均值=float(np.mean(neighbours)),长沙相对邻城差=observed-float(np.mean(neighbours)),
            条件GAN三seed平均估计=float(group.peak_prediction.mean())))
        with np.load(OUT/f"fold_{year}/training_bundle.npz") as z:
            residual=z["raw"][:,0]-z["regions"].mean(axis=1)
            support.append(dict(年份=year,训练端点数=len(residual),训练局地差值最大=float(residual.max()),
                训练差值大于25天数=int((residual>25).sum()),训练差值大于50天数=int((residual>50).sum())))
    evidence=pd.DataFrame(evidence)
    support=pd.DataFrame(support)
    evidence.to_csv(report/"三个最高峰_实际区域信号.csv",index=False,encoding="utf-8-sig")
    support.to_csv(report/"各训练前缀_局地偏差支持.csv",index=False,encoding="utf-8-sig")
    retained=read(ROOT/"outputs/self_pipeline_audit_v2_20261020/evaluation/mean_seed_metrics.csv")
    retained=retained[retained.arm=="C_oof_simplex"]
    completion=js(OUT/"completion.json")
    txt=f"""# 专利生成流程与邻城信息衔接试验

## 结论范围

本轮实际完成 {completion['new_GAN_fits']} 次新 GAN 拟合，复用 3 个已完成 GAN，新增 {completion['new_HGB_fits']} 个 HGB。全部三个年份、三个固定 seed、全部失败生成集合均已保留。最终采用判定：{'通过' if not reasons else '未通过'}；最高峰问题：{'本开发集的预定判据通过' if solved else '仍未全部解决'}。既有保留模型不变。

上一轮 27.36 是最早年份的“仅长沙环境”机制对照，不是当前保留空间模型的误差。前两轮专利生成试验没有接入已经验证有效的同日邻城信息，本轮修复这两条实验分支未衔接的问题。新增信息、预测坐标变化、GAN 增益分别设对照，不能把全部下降归功于 GAN 或物化约束。

## 固定方法

保留 AP、逆频率扩充配额、七日 LSTM 条件、PM/环境联合生成、DI/RI 协方差软约束及峰值软惩罚。生成器和判别器新增同一天株洲/湘潭 PM 条件；对照的相同两通道输入置零，参数量、初始权重、随机序列和预算完全相同。采用标准[条件 GAN](https://arxiv.org/abs/1411.1784)思路，结合上一轮 [WGAN-LP](https://arxiv.org/abs/1709.08894)，不把已有方法包装成原创。

预测器只使用本地20个当天环境变量与2个当天邻城PM，不含长沙当天PM或由其计算的类别。N22_direct 直接估计；N22_residual 及所有扩充组学习长沙与两邻城均值的差，推理时加回邻城均值。这是统计分解，不是物理源解析。所有新预测器使用相同固定 HGB，未调参。

生成样本的邻城条件保留其真实训练端点数值，生成长沙环境与PM；不能把另一日邻城数值随意拼接。真实端点与衍生样本共享总权重1。同样加权的真实重复样本为对照，HGB 分箱和叶样本数不因此保证不变。

每个配额位置64个预定候选，选择第一个合格者，沿用类别/定义域/训练值域/变化范围及整集合检查；新增训练内区域偏差值域、归一化区域协方差误差≤0.20检查。资格规则在训练前保存，未按成绩改变。集合失败则整个方案回退 N22_residual，不补入失败样本。

三个时间折 B 均≥0.60，严格原流程不触发扩充。本轮明确为强制扩充机制试验及区域条件扩展。RI=NO₂+MDA8 为代理；符号约束不等于化学动力学。邻城负PM输入按固定规则置0并记录，长沙目标完全不改；沿用 engineer 的 RH 边界投影。

## 全部1089日结果

训练截止分别2018-02-21、2019-02-21、2020-02-22，各留7天空档。开发期为2018-03-01至2019-02-28、2019-03-01至2020-02-29、2020-03-01至2021-02-21。先按每seed合并所有日期算误差，再求seed指标均值；失败回退也包含在表内。未平均每折RMSE来代替池化指标。

{table(summary)}

仅环境对照整体/高值RMSE为 {oldenv.rmse_all:.2f}/{oldenv.rmse_high:.2f}；接入邻城基准且不扩充为 {base.rmse_all:.2f}/{base.rmse_high:.2f}；条件GAN方案为 {primary.rmse_all:.2f}/{primary.rmse_high:.2f}。前一段变化主要检验信息与预测坐标，后两者之差才反映本轮扩充政策的增量效果。

历史保留 C_oof_simplex 的同一1089日结果（不同输入、历史特征、模型容量及校准流程，不是纯GAN对照）：

{table(retained[['arm']+KEYS])}

因此不能仅凭胜过旧环境对照就声称胜过当前主模型。主检验需要同时胜过相同输入未扩充及真实重复对照，并通过训练资格与完整误差/误报判据。

## 生成质量与峰值

无邻城条件组 {int(counts['off'])}/9 集合通过，带邻城条件组 {int(counts['on'])}/9 通过；不是9个都成功扩充。

{table(q)}

条件GAN全部9个最高参考峰实例：

{table(peaksmall)}

同日区域输入与参考峰的实际关系：

{table(evidence)}

对应训练前缀的局地偏差支持，按生成器的七日历史可用端点统计：

{table(support)}

2018与2020最高日的长沙相对邻城均值差分别约2.11和0.80，区域信息对这些同步峰很有帮助。2019-09-21的差值约125.22，而该折此前训练最大约93.46，差值大于50的仅3天。该日甚至超出本轮生成样本训练残差支持范围；这不是把最终预测硬截为93.46，但说明本轮合格生成库不能提供此幅度的新训练证据。其困难主要是局地突增幅度与条件支持，不能统一归结为滞后一天。单纯取消支持检查、制造更大数值也不等于获得真实的新信息。

三年峰图按各年最高参考日固定±5天，不择seed、不移动日期；完整1089日图另存。2019-09-21保留原表196.04参考值，未因难预测而改标签。既往支持诊断提示极端局地偏差缺少相似训练样本，但不证明标签错误或该峰绝对不可预测。

## 独立核验与决定

独立重放 {verification['new_GAN_gradient_replays']} 个新GAN首次对抗阶段生成器梯度，验证区域输入确实进入G和D；检查 {verification['candidate_rows_checked']} 行候选、所有资格规则与配额、真实父样本来源；重放 {verification['predictor_replays']} 组预测。最大预测差异 {verification['max_prediction_error']:.3g}，最大生成归一差异 {verification['max_generated_scaled_error']:.3g}，每父样本质量权重误差 {verification['max_parent_mass_error']:.3g}。

核验脚本首次运行遇到“关闭区域条件且冻结判别器时，输出没有梯度图”的检查处理问题，已修正核验逻辑后完整重跑；训练代码、模型、样本和评价没有因此修改或重训。

协议判定未通过项：{'; '.join(reasons) if reasons else '无'}。

所有方案使用训练内拟合与统计，原始目标、旧checkpoint和结果保持不变；数值上限2021-02-21，未访问外层测试。历史开发折多次使用，不能当独立盲测；原CTGAN插补来源仍不完全可追溯。本轮不自动替换既有模型。
"""
    (report/"本轮结论.md").write_text(txt,encoding="utf-8")
    print(summary.to_string(index=False));print(peaksmall.to_string(index=False))
if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf-8");main()
