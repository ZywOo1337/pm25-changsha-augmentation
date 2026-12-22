"""Full-cohort report; missing reference days remain visible."""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"outputs/patent_aligned_reference_20261021"
NAMES={"E20":"仅本地环境","R22":"邻城信息，未扩充","G_no_cov":"GAN，关闭DI/RI软约束",
       "G_phys":"GAN，开启DI/RI软约束","D_no_cov":"关闭约束组的真实重复对照","D_phys":"开启约束组的真实重复对照"}
def csv(p):return pd.read_csv(p,float_precision="round_trip",dtype={"fold":str})
def js(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def main():
    assert js(OUT/"completion.json")["completed"]
    assert js(OUT/"independent_verification.json")["passed"]
    report=OUT/"report";report.mkdir(exist_ok=True)
    p=csv(OUT/"predictions_full_calendar.csv")
    fm=csv(OUT/"fold_metrics.csv")
    availability=csv(OUT/"availability.csv")
    pool=[]
    for (seed,arm),g in p.groupby(["seed","arm"]):
        a=g[g.evaluable];e=a.predicted_pm25.to_numpy()-a.reference_pm25.to_numpy()
        hi=a.reference_pm25.to_numpy()>75
        r=dict(seed=int(seed),arm=arm,n=len(a),calendar_n=len(g),n_high=int(hi.sum()),
               rmse_all=float(np.sqrt(np.mean(e**2))),rmse_high=float(np.sqrt(np.mean(e[hi]**2))),
               rmse_clean=float(np.sqrt(np.mean(e[~hi]**2))),bias=float(e.mean()))
        f=fm[(fm.seed==seed)&(fm.arm==arm)]
        for key in ["n_observed_events","n_matched_events","n_missed_events","n_false_predicted_events",
                    "matched_peak_time_absolute_error_sum","n_boundary_censored_events"]:
            r[key]=int(f[key].sum())
        r["matched_peak_time_mae"]=r["matched_peak_time_absolute_error_sum"]/r["n_matched_events"] if r["n_matched_events"] else None
        pool.append(r)
    pool=pd.DataFrame(pool);pool.to_csv(OUT/"pooled_metrics.csv",index=False)
    means=pool.groupby("arm").mean(numeric_only=True).drop(columns="seed").reindex(NAMES)
    means.to_csv(OUT/"mean_seed_metrics.csv")
    quality=pd.DataFrame(js(OUT/"all_qualifications.json"))
    quality.to_csv(report/"全部生成集合资格.csv",index=False,encoding="utf-8-sig")
    stages=[];classes=[]
    for fold in availability.fold:
        fd=OUT/f"fold_{fold}";b=np.load(fd/"training_bundle.npz")
        real_counts=np.bincount(b["labels"],minlength=len(b["quotas"]))
        for seed in [42,2026,3407]:
            sd=fd/f"seed_{seed}"
            plan=np.load(sd/"fixed_generation_plan.npz")
            for route in ["no_cov","phys"]:
                z=np.load(sd/route/"all_candidates.npz")
                combined=np.ones(len(z["raw"]),bool)
                for key in ["finite","domains","support","match","history","regional_residual_support"]:
                    combined &= z["pass_"+key]
                    stages.append(dict(fold=fold,seed=seed,route=route,stage=key,
                        individual_pass_rate=float(z["pass_"+key].mean()),
                        cumulative_candidates=int(combined.sum()),
                        quota_slots_with_candidate=int(combined.reshape(-1,64).any(1).sum()),
                        quota_slots=len(plan["requested"])))
                fulfilled=z["eligible"].reshape(-1,64).any(1)
                for c,q in enumerate(b["quotas"]):
                    slots=plan["requested"]==c
                    classes.append(dict(fold=fold,seed=seed,route=route,AP_class=c,
                        eligible_real_contexts=int(real_counts[c]),requested=int(q),
                        accepted=int(fulfilled[slots].sum()),missing=int(q-fulfilled[slots].sum())))
    pd.DataFrame(stages).to_csv(report/"生成筛选分步骤.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(classes).to_csv(report/"逐类别配额缺口.csv",index=False,encoding="utf-8-sig")
    reasons=[]
    if not quality.loc[quality.route.eq("phys"),"qualified"].all():
        reasons.append("Not all nine physics banks qualify.")
    for seed in [42,2026,3407]:
        q=pool[pool.seed.eq(seed)].set_index("arm");new=q.loc["G_phys"]
        for control in ["R22","G_no_cov","D_phys"]:
            base=q.loc[control]
            if not new.rmse_all<base.rmse_all:reasons.append(f"{seed}: overall does not improve versus {control}")
            if not new.rmse_high<base.rmse_high:reasons.append(f"{seed}: high does not improve versus {control}")
        base=q.loc["R22"]
        if new.rmse_high>.95*base.rmse_high:reasons.append(f"{seed}: high improvement below5%")
        if new.rmse_clean>1.01*base.rmse_clean:reasons.append(f"{seed}: ordinary error increased >1%")
        for k in ["n_missed_events","n_false_predicted_events"]:
            if new[k]>base[k]:reasons.append(f"{seed}: {k} worsened")
    decision=dict(adopt=not reasons,reasons=reasons,original_models_retained=True,
                  second_peak_solved=False,scope="separate archived reference, repeatedly used historical periods")
    dump(OUT/"adoption_decision.json",decision)
    peaks=fm[["fold","seed","arm","peak_date","peak_observed","peak_prediction",
              "maximum_prediction_date","global_peak_date_offset_days","highest_event_offset_days",
              "highest_event_matched","n_missed_events","n_false_predicted_events","rmse_all","rmse_high","rmse_clean"]]
    peaks.to_csv(report/"每折每seed最高峰与误差.csv",index=False,encoding="utf-8-sig")
    # Save every fixed three-date estimate, including unavailable second peak.
    p[p.date.isin(["2018-12-01","2019-09-21","2021-01-05"])].to_csv(
        report/"原先三个日期_全部seed.csv",index=False,encoding="utf-8-sig")
    plt.rcParams.update({"font.family":["Times New Roman","SimSun"],"font.size":9,
        "axes.unicode_minus":False,"axes.linewidth":.8,"xtick.direction":"in","ytick.direction":"in",
        "pdf.fonttype":42,"svg.fonttype":"none","savefig.dpi":300})
    colors={"R22":"#b67840","G_phys":"#246d94","E20":"#a7a7a7"}
    def curves(ax,sub,arms=("R22","G_phys"),legend=False):
        ref=sub[(sub.arm=="R22")&(sub.seed==42)].sort_values("date")
        t=pd.to_datetime(ref.date)
        y=ref.reference_pm25.where(ref.evaluable).to_numpy()
        ax.plot(t,y,"o-",color="#252525",ms=2.0,lw=1.05,label="档案日均参考")
        for arm in arms:
            a=sub[sub.arm==arm].pivot(index="date",columns="seed",values="predicted_pm25").reindex(ref.date)
            v=a.to_numpy()
            mean=a.mean(axis=1).to_numpy()
            ax.plot(t,mean,color=colors[arm],lw=1.05,ls="--" if arm=="R22" else "-",label=NAMES[arm])
            if arm=="G_phys":
                ax.fill_between(t,a.min(axis=1).to_numpy(),a.max(axis=1).to_numpy(),
                                color=colors[arm],alpha=.18,lw=0)
        return ref
    fig,axes=plt.subplots(3,1,figsize=(8.8,6.3),sharey=True)
    for ax,fold in zip(axes,["2018","2019","2020"]):
        sub=p[p.fold==fold];rr=curves(ax,sub)
        ax.set_title(f"{rr.date.iloc[0]} — {rr.date.iloc[-1]}；可评价 {int(rr.evaluable.sum())}/{len(rr)} 天",
                     loc="left",fontsize=9)
        ax.set_ylim(0,310);ax.set_yticks([0,100,200,300])
        ax.set_ylabel("PM₂.₅ / (μg·m⁻³)")
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.spines[["top","right"]].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=3,frameon=False,
               bbox_to_anchor=(.54,1.0),fontsize=8)
    fig.text(.5,.02,"相同可用日期；预测为三seed均值，浅带为范围；缺档处断线。GAN含整组合格失败回退。",ha="center",fontsize=8)
    fig.subplots_adjust(left=.09,right=.985,bottom=.09,top=.91,hspace=.45)
    for ext in ["png","pdf","svg"]:fig.savefig(report/f"全年参考与估计.{ext}")
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(8.8,3.1),sharey=True)
    for ax,date in zip(axes,["2018-12-01","2019-09-21","2021-01-05"]):
        t=pd.Timestamp(date);lo=str((t-pd.Timedelta(days=5)).date());hi=str((t+pd.Timedelta(days=5)).date())
        sub=p[p.date.between(lo,hi)]
        curves(ax,sub)
        ax.axvline(t,color=".6",lw=.6,ls=":")
        ax.set_title(date,loc="left",fontsize=9)
        ax.set_ylim(0,300);ax.set_yticks([0,100,200,300])
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        ax.spines[["top","right"]].set_visible(False)
        if date=="2019-09-21":
            ax.plot([t],[196.0421584685],"x",color="#a33b35",ms=6)
            ax.annotate("原表196.04，来源未明\n当日无可核验参考",xy=(t,196.04),xytext=(.06,.83),
                        textcoords="axes fraction",fontsize=8,color="#8d342e")
    axes[0].set_ylabel("PM₂.₅ / (μg·m⁻³)")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=3,frameon=False,fontsize=8)
    fig.text(.5,.025,"三seed全部保留；第二峰缺档未填补。第一、第三峰此前已经对齐，本图不表示首次解决。",ha="center",fontsize=8)
    fig.subplots_adjust(left=.075,right=.985,bottom=.20,top=.79,wspace=.16)
    for ext in ["png","pdf","svg"]:fig.savefig(report/f"原先三个峰_可核验范围.{ext}")
    plt.close(fig)
    keys=["rmse_all","rmse_high","rmse_clean","n_missed_events","n_false_predicted_events"]
    tab=means[keys].reset_index()
    tab.arm=tab.arm.map(NAMES)
    tab.columns=["方法","整体RMSE","高值RMSE","普通日RMSE","分段漏报数","分段误报数"]
    tab.to_csv(report/"三seed指标均值.csv",index=False,encoding="utf-8-sig")
    qualification_counts=quality.groupby("route").qualified.agg(["sum","count"])
    cov=[]
    for fold in ["2018","2019","2020"]:
        m=js(OUT/f"fold_{fold}/training_metadata.json")
        cov.append(dict(fold=fold,B=m["AP"]["B"],corr_DI=m["full_train_corr_DI"],corr_RI=m["full_train_corr_RI"]))
    cov=pd.DataFrame(cov)
    n=int(pool.n.iloc[0]);calendar_n=int(pool.calendar_n.iloc[0])
    complete=js(OUT/"completion.json")
    text=f"""# 统一日窗口后的专利机制对照

本轮完成18个新GAN、{complete['unique_HGB_checkpoints']}个新HGB，54组完整日历预测与独立重放。全部使用新建档案研究参考，原表、旧模型和原任务完整评分不变。未读取2021-02-21之后的数值或外层测试。

## 可比范围

{availability.to_markdown(index=False,floatfmt=".3f")}

评价日历共{calendar_n}天，其中所有方法共同可评价{n}天，其余{calendar_n-n}天逐日保留缺失原因。缺失处理依据事先确定的档案覆盖规则，与模型误差无关；这仍然构成数据覆盖选择，不能用新RMSE与旧1089日原表RMSE直接宣传提升。此参考不是完成站点质量审核的官方城市日值。

本轮修正的是旧完整表流程不支持缺失日时的接入规则：先保持完整日历，再构造七日上下文；训练截止检查真实最后来源时刻；逐日标签、特征和生成父样本按日期连接；每个评价缺口切断事件匹配。当天长沙PM₂.₅不进入本市预测输入，缺失标签没有插补或回退。

## 结果

{tab.to_markdown(index=False,floatfmt=".2f")}

单位μg/m³。每个seed先池化全部可评价日期计算RMSE，再对三个seed取均值。事件数只描述可观察的连续片段，不是全年完整污染过程数量；缺口边界的过程另有删失标记。逐seed、逐折峰日与幅度、漏报、误报详见CSV，不择取有利seed。

关闭/开启DI-RI软约束的生成集合合格数：

{qualification_counts.to_markdown()}

未通过整组资格的GAN使用R22未扩充模型，新增合成样本为0。因此相同评分可能来自回退，不能解释为GAN独立改善。配套真实重复对照使用相同父样本和权重，控制重复行对HGB分箱及叶样本数的影响。

预定采用判定：**{"通过" if decision["adopt"] else "不通过"}**。详细未通过项保存在adoption_decision.json。没有根据本轮评价结果放宽配额、物化阈值或选择新的epoch。旧主模型继续保留。

## 物化约束及配额问题

{cov.to_markdown(index=False,floatfmt=".4f")}

这是训练期关联，不是因果或化学守恒的验证。B仍高于原0.60触发阈值；本轮GAN分支是明确标记的强制机制对照。训练中的DI/RI损失开关是唯一GAN配对差异，非负映射与峰值惩罚两组均保留，最终集合均使用相同质量筛选。

逐候选筛选率见`生成筛选分步骤.csv`，逐类样本数、请求配额和未填配额见`逐类别配额缺口.csv`。配额不完整只证明当前预算下没有找到全部合格候选，不等于没有任何合格样本，也不等于物化方向错误。

## 第二峰

2019-09-21依旧缺乏足够小时来源。当前新参考和新预测在这个日期明确保留不可评价状态；图中196.04只标为原表来源未明值，未拿模型值替换。不能说已经拟合了该峰，也不能把它从旧完整评分中删除后称为提升。第一、第三峰以前就已对齐。

## 局限

这里只统一污染物日归属；原表气象日窗口、CTGAN插补来源、历史站点覆盖仍未完全核实。DI是日气象代理，RI是NO₂日均与MDA8之和，二者仍不是严格物化方程。区域同日输入适用于完整一天结束后的浓度估计，不能称提前预报。三个历史折多次用于开发，本轮仍是探索证据。

独立核验已重建全部模型输入、生成候选及首个对抗梯度，并重放全部54组预测；检查原表未改、连续上下文、来源截止、缺失事件断开和权重守恒。见`../independent_verification.json`。
"""
    (report/"本轮结论.md").write_text(text,encoding="utf-8")
    print(tab.to_string(index=False))
    print(qualification_counts.to_string())
    print("adopt:",decision["adopt"])


if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf-8"); main()
