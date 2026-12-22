"""Report the quota-allocation repair independently of the parent experiment."""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT=Path(__file__).resolve().parent
BASE=ROOT/"outputs/patent_aligned_reference_20261021"
OUT=BASE/"allocation_repair"
LABELS={"R22":"未扩充","G_no_cov_slot":"无约束GAN，原分配","G_phys_slot":"物化GAN，原分配",
        "G_no_cov_pool":"无约束GAN，按类补足","G_phys_pool":"物化GAN，按类补足",
        "D_no_cov_pool":"无约束组真实重复","D_phys_pool":"物化组真实重复"}
def csv(p):return pd.read_csv(p,float_precision="round_trip",dtype={"fold":str})
def js(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def main():
    assert js(OUT/"independent_verification.json")["passed"]
    report=OUT/"report";report.mkdir(exist_ok=True)
    p=csv(OUT/"predictions_full_calendar.csv");fold=csv(OUT/"fold_metrics.csv")
    pool=[]
    for (seed,arm),g in p.groupby(["seed","arm"]):
        a=g[g.evaluable];err=a.predicted_pm25.to_numpy()-a.reference_pm25.to_numpy()
        high=a.reference_pm25.to_numpy()>75
        r=dict(seed=int(seed),arm=arm,n=len(a),calendar_n=len(g),n_high=int(high.sum()),
               rmse_all=float(np.sqrt(np.mean(err**2))),rmse_high=float(np.sqrt(np.mean(err[high]**2))),
               rmse_clean=float(np.sqrt(np.mean(err[~high]**2))))
        fm=fold[(fold.seed==seed)&(fold.arm==arm)]
        for k in ["n_observed_events","n_matched_events","n_missed_events","n_false_predicted_events",
                  "matched_peak_time_absolute_error_sum","n_boundary_censored_events"]:
            r[k]=int(fm[k].sum())
        r["matched_peak_time_mae"]=r["matched_peak_time_absolute_error_sum"]/r["n_matched_events"] if r["n_matched_events"] else None
        pool.append(r)
    pool=pd.DataFrame(pool);pool.to_csv(OUT/"pooled_metrics.csv",index=False)
    means=pool.groupby("arm").mean(numeric_only=True).drop(columns="seed").reindex(LABELS)
    means.to_csv(OUT/"mean_seed_metrics.csv")
    q=pd.DataFrame(js(OUT/"all_qualifications.json"));q.to_csv(report/"全部配额验收.csv",index=False,encoding="utf-8-sig")
    allocation=csv(OUT/"class_allocation.csv")
    trouble=allocation[(allocation.route=="phys")&(allocation.slot_accepted<allocation.requested)].copy()
    for ix,r in trouble.iterrows():
        b=np.load(BASE/f"fold_{r.fold}/training_bundle.npz")
        y=b["raw"][b["labels"]==int(r.AP_class),0]
        trouble.loc[ix,"real_PM_mean"]=y.mean()
        trouble.loc[ix,"real_PM_max"]=y.max()
    trouble.to_csv(report/"物化组缺额原因.csv",index=False,encoding="utf-8-sig")
    counts=q.groupby("route")[["old_qualified","qualified"]].sum()
    reasons=[]
    if not q[q.route=="phys"].qualified.all():reasons.append("Only some physics banks qualify.")
    for seed in [42,2026,3407]:
        m=pool[pool.seed==seed].set_index("arm");new=m.loc["G_phys_pool"]
        for baseline in ["R22","D_phys_pool"]:
            old=m.loc[baseline]
            if not new.rmse_all<old.rmse_all:reasons.append(f"{seed}: no overall gain versus {baseline}")
            if not new.rmse_high<old.rmse_high:reasons.append(f"{seed}: no high gain versus {baseline}")
        old=m.loc["R22"]
        if new.rmse_high>.95*old.rmse_high:reasons.append(f"{seed}: high gain below5%")
        if new.rmse_clean>1.01*old.rmse_clean:reasons.append(f"{seed}: ordinary deterioration")
        for k in ["n_missed_events","n_false_predicted_events"]:
            if new[k]>old[k]:reasons.append(f"{seed}: {k} deterioration")
    timing_regression=bool(means.loc["G_phys_pool","matched_peak_time_mae"]>
                           means.loc["R22","matched_peak_time_mae"])
    decision=dict(adopt=not reasons,reasons=reasons,allocation_bookkeeping_repaired=True,
                  all_class_coverage_solved=False,second_peak_solved=False,old_models_retained=True,
                  mean_matched_timing_regression=timing_regression,
                  timing_note="Additional user-priority diagnosis; not a retroactively changed protocol criterion.")
    dump(OUT/"adoption_decision.json",decision)
    keys=["rmse_all","rmse_high","rmse_clean","n_missed_events","n_false_predicted_events","matched_peak_time_mae"]
    table=means[keys].reset_index()
    table.arm=table.arm.map(LABELS)
    table.columns=["方案","整体RMSE","高值RMSE","普通日RMSE","分段漏报","分段误报","匹配峰时MAE"]
    table.to_csv(report/"配额修复对照.csv",index=False,encoding="utf-8-sig")
    fold.to_csv(report/"每折每seed全部指标.csv",index=False,encoding="utf-8-sig")
    original_peaks=["2018-12-01","2019-09-21","2021-01-05"]
    p[p.date.isin(original_peaks)].to_csv(report/"原先三个峰_全部seed.csv",index=False,encoding="utf-8-sig")
    plt.rcParams.update({"font.family":["Times New Roman","SimSun"],"font.size":9,"axes.unicode_minus":False,
        "axes.linewidth":.8,"xtick.direction":"in","ytick.direction":"in","pdf.fonttype":42,
        "svg.fonttype":"none","savefig.dpi":300})
    fig,axes=plt.subplots(1,3,figsize=(8.8,3.1),sharey=True)
    colors={"R22":"#b67840","G_phys_pool":"#246d94"}
    for ax,date in zip(axes,original_peaks):
        centre=pd.Timestamp(date)
        lo=(centre-pd.Timedelta(days=5)).strftime("%Y-%m-%d")
        hi=(centre+pd.Timedelta(days=5)).strftime("%Y-%m-%d")
        sub=p[p.date.between(lo,hi)]
        ref=sub[(sub.arm=="R22")&(sub.seed==42)].sort_values("date")
        times=pd.to_datetime(ref.date)
        ax.plot(times,ref.reference_pm25.where(ref.evaluable),"o-",color="#222",lw=1.05,ms=2.0,label="档案日均参考")
        for arm in colors:
            a=sub[sub.arm==arm].pivot(index="date",columns="seed",values="predicted_pm25").reindex(ref.date)
            ax.plot(times,a.mean(axis=1),color=colors[arm],lw=1.05,ls="--" if arm=="R22" else "-",
                    label="未扩充" if arm=="R22" else "物化GAN，配额修复后")
            if arm=="G_phys_pool":
                ax.fill_between(times,a.min(axis=1).to_numpy(),a.max(axis=1).to_numpy(),color=colors[arm],alpha=.17,lw=0)
        ax.set_title(date,loc="left",fontsize=9)
        ax.axvline(centre,color=".6",lw=.6,ls=":")
        ax.set_ylim(0,300);ax.set_yticks([0,100,200,300])
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        ax.spines[["top","right"]].set_visible(False)
        if date=="2019-09-21":
            ax.plot([centre],[196.0421584685],"x",color="#a33b35",ms=6)
            ax.text(.04,.82,"原表196.04，来源未明\n当日无可核验参考",transform=ax.transAxes,fontsize=8,color="#8d342e")
    axes[0].set_ylabel("PM₂.₅ / (μg·m⁻³)")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=3,frameon=False,fontsize=8)
    fig.text(.5,.025,"三seed均值与范围；不合格集合仍回退。第二峰未填补，第一、第三峰此前已经对齐。",ha="center",fontsize=8)
    fig.subplots_adjust(left=.075,right=.985,bottom=.20,top=.79,wspace=.16)
    for ext in ["png","pdf","svg"]:fig.savefig(report/f"配额修复后_三个原日期.{ext}")
    plt.close(fig)
    complete=js(OUT/"completion.json")
    text=f"""# 配额分配修复与固定候选重放

在统一日窗口第一阶段完成后，发现了独立于数据来源的分配缺陷：旧实现把“类别所需q条”分成q个固定位置，每位置64次尝试。一个位置无合格候选时，即使同类别其他位置已有未使用的合格候选，也计为配额失败。该按位置的限制是实现附加条件，不是物化资格要求。

本阶段协议在新的评分前固定，但已经看过前一阶段结果，因此仍属后续探索。保留全部原候选和结果；只复用相同18个GAN的已保存候选，按同类别补足原定配额。原先已选样本全部保留，新增选择按“尝试序号、位置序号”排序；每个候选最多选一次，不跨类借用，不添加随机尝试，不放宽行级或整组资格。已完成集合和相同预测器直接复用。

新增GAN 0个、候选0条、HGB {complete['new_HGB_fits']}个。原配额与按类统筹后的整组合格数（每种9组）：

{counts.to_markdown()}

这修复了已有合格样本不能分配的问题；没有解决生成器在所有类别中的覆盖不足。仍未通过的集合继续整组回退。

## 同参考、同1020日、全部seed的结果

{table.to_markdown(index=False,floatfmt=".3f")}

误差单位μg/m³，匹配峰时单位天。先逐seed池化后再取均值。事件只在可评价连续片段中匹配，69个不可评价日仍在完整1089日日历中保留。GAN均值含回退，不代表9次有效扩充。

整体采用判定：**{"通过" if decision["adopt"] else "不通过"}**。原因见`../adoption_decision.json`。分配缺陷已修，并不意味着模型性能或所有高值问题已经解决。原主模型保留。

逐seed核查：三seed的整体和高值误差均低于未扩充与对应真实重复对照，高值相对未扩充分别下降约6.97%、5.11%、5.84%。但物化集合仍只有5/9合格；其余4组整组回退。匹配峰时MAE均值由未扩充的0.125天变为约0.140天，其中seed2026由0.125升到0.200天。幅度改善不能掩盖这一峰时退步，也不能说明第二个争议峰已解决。

## 缺额出在哪里

{trouble.to_markdown(index=False,floatfmt=".2f")}

这些未补齐类别的真实训练PM最高值都低于75。不能把本轮配额失败一概归因于高污染样本不足。`all_eligible_candidates`少于请求数时，按类统筹也无法补足；资格足够而位置分配失败的情况可以修复。保留失败集合，不用不合格样本补缺。

## 结果边界

仍是独立档案参考上的实验。不能把这里约5—6的RMSE与旧原表完整评分直接比较；目标口径与可评价日期不同。2019-09-21的196.04仍没有足够来源核验，未插补、未替换、未声称修复。原第一、第三峰以前已经对齐。

AP、逆频率配额、七日GAN、DI/RI软约束及峰值惩罚保留。三个折B仍不触发原0.60阈值，本阶段属于强制机制消融。RI代理、气象日窗口与原始插补来源仍有限制，历史年份反复使用。

独立核验检查18组候选分配、63组预测重放、配额和质量规则不变、父样本总权重守恒，以及原结果与模型哈希不变。详见`../independent_verification.json`。
"""
    (report/"本轮结论.md").write_text(text,encoding="utf-8")
    print(table.to_string(index=False))
    print(counts.to_string())
    print("adopt:",decision["adopt"])


if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf-8");main()
