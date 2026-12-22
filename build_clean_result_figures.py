"""Compact scientific figures from saved experiment results only."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.transforms import blended_transform_factory
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

import build_clean_chemistry_figures as chemistry

ROOT=Path(__file__).resolve().parent
AUDIT=ROOT/"outputs/clean_figures_20261014/data_audit"
OUT=ROOT.parent/"实验结果图_20261014"
DATA=OUT/"数据"
FOLDS=["main","historical_2020","historical_2021"]
FLABELS={"main":"主折","historical_2020":"2020","historical_2021":"2021"}
COLORS={"real_only":"#646A73","bootstrap_0.30":"#ADB5BD","bootstrap_0.20":"#BCAC95",
        "original_direction_baseline":"#4E79A7","natural_reference_ri":"#86A0A6",
        "natural_reference_ri_sparse_means":"#3B8C6E","threshold_0.20":"#C78A47",
        "incumbent":"#7B6F97"}
PROFILES=["real_only","bootstrap_0.30","original_direction_baseline","natural_reference_ri",
          "natural_reference_ri_sparse_means","threshold_0.20","bootstrap_0.20"]
LABELS=["真实数据","重采样\n0.30","原约束\n0.30","自然RI","自然RI＋\n稀疏均值","筛选\n0.20","重采样\n0.20"]
STYLE=dict(font_family="Microsoft YaHei",canvas_inches=[12.8,7.2],dpi=300)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def style():
    chemistry.setup_style()
    plt.rcParams.update({"axes.titlesize":13,"axes.labelsize":10,"xtick.labelsize":10,
        "ytick.labelsize":10,"legend.fontsize":10,"savefig.facecolor":"white"})


def axes_style(ax,axis="y"):
    for edge in ["top","right"]:ax.spines[edge].set_visible(False)
    for edge in ["bottom","left"]:ax.spines[edge].set_linewidth(.7)
    ax.set_axisbelow(True);ax.grid(axis=axis,color="#E7E9EC",linewidth=.6)
    ax.tick_params(length=3)


def fig_prediction_matrix(summary):
    rows=[(f,k) for f in FOLDS for k in ["rf","hgb","svr"]]
    fig,axs=plt.subplots(1,2,figsize=(12.8,7.2))
    fig.subplots_adjust(left=.12,right=.985,top=.80,bottom=.22,wspace=.13)
    cmap=LinearSegmentedColormap.from_list("relative_rmse",["#99B8D0","#FFFFFF","#D8A487"])
    all_data=[]
    for ax,metric,title in zip(axs,["rmse_all","rmse_pollution"],["整体 RMSE","污染日 RMSE"]):
        values,changes=[],[]
        for fold,kind in rows:
            s=summary[(summary.fold==fold)&(summary.kind==kind)].set_index("profile")
            assert set(PROFILES).issubset(s.index)
            vs=s.loc[PROFILES,f"{metric}_mean"].to_numpy()
            delta=s.loc[PROFILES,f"{metric}_change_pct"].to_numpy()
            values.append(vs);changes.append(delta)
            for p,value,d in zip(PROFILES,vs,delta):
                all_data.append(dict(fold=fold,kind=kind,profile=p,metric=metric,mean=value,change_pct=d,
                    standard_deviation=s.loc[p,f"{metric}_std"],seed_count=int(s.loc[p,"seed_count"])))
        values=np.asarray(values);changes=np.asarray(changes)
        assert np.isfinite(values).all() and np.abs(changes).max()<=5
        im=ax.imshow(changes,cmap=cmap,norm=TwoSlopeNorm(vmin=-5,vcenter=0,vmax=5),aspect="auto")
        ax.set_xticks(np.arange(7),LABELS,fontsize=9)
        ax.set_yticks(np.arange(9),[f"{FLABELS[f]} · {k.upper()}" for f,k in rows] if ax is axs[0] else [""]*9)
        ax.tick_params(length=0,pad=8)
        ax.set_title(title,pad=14)
        ax.set_xticks(np.arange(-.5,7,1),minor=True);ax.set_yticks(np.arange(-.5,9,1),minor=True)
        ax.grid(which="minor",color="#E4E6E8",linewidth=.45);ax.tick_params(which="minor",length=0)
        for y in range(9):
            for x in range(7):ax.text(x,y,f"{values[y,x]:.2f}",ha="center",va="center",fontsize=9.8,color="#25313A")
        for y in [2.5,5.5]:ax.axhline(y,color="#A5AAAF",lw=.9)
        for spine in ax.spines.values():spine.set_visible(False)
    cax=fig.add_axes([.36,.103,.33,.020])
    cbar=fig.colorbar(im,cax=cax,orientation="horizontal",ticks=[-4,-2,0,2,4])
    cbar.outline.set_visible(False);cbar.ax.tick_params(labelsize=9,length=2)
    cbar.set_label("相对真实数据 RMSE 变化（%）",fontsize=9,labelpad=5)
    fig.suptitle("预测误差（μg/m³）",fontsize=16,y=.95)
    fig.text(.5,.020,"GAN：epoch100；三次重复均值；时间验证",ha="center",fontsize=9,color="#606970")
    pd.DataFrame(all_data).to_csv(DATA/"01_预测误差_data.csv",index=False,encoding="utf-8-sig")
    return fig


def fig_svr_context(summary,incumbent):
    order=["real_only","incumbent","bootstrap_0.30","original_direction_baseline","natural_reference_ri",
           "natural_reference_ri_sparse_means","threshold_0.20","bootstrap_0.20"]
    names=["真实数据","原候选*","重采样 0.30","原约束 0.30","自然RI","自然RI＋稀疏均值","筛选 0.20","重采样 0.20"]
    fig,axs=plt.subplots(1,3,figsize=(12.8,7.2))
    fig.subplots_adjust(left=.18,right=.98,bottom=.16,top=.82,wspace=.20)
    data=[]
    for ax,fold in zip(axs,FOLDS):
        s=summary[(summary.fold==fold)&(summary.kind=="svr")].set_index("profile")
        old=incumbent[(incumbent.fold==fold)&(incumbent.kind=="svr")].iloc[0]
        means=[];sds=[]
        for p in order:
            row=old if p=="incumbent" else s.loc[p]
            means.append(row.rmse_pollution_mean);sds.append(row.rmse_pollution_std)
            data.append(dict(fold=fold,profile=p,rmse_pollution_mean=row.rmse_pollution_mean,
                rmse_pollution_std=row.rmse_pollution_std,seed_count=3,
                checkpoint_strategy="training_selected" if p=="incumbent" else "final",
                quota_policy="patent_inverse" if p=="incumbent" else "capped_inverse"))
        means=np.asarray(means);sds=np.asarray(sds)
        spread=max(float((means+sds).max()-(means-sds).min()),.25)
        lo=float((means-sds).min())-.12*spread
        hi=float((means+sds).max())+.55*spread
        for y,p in enumerate(order):
            color=COLORS[p]
            ax.errorbar(means[y],y,xerr=sds[y],fmt="s" if p.startswith("bootstrap") else "o",
                color=color,ms=5,elinewidth=1.1,capsize=3,zorder=3)
            ax.text(.985,y,f"{means[y]:.2f}",transform=blended_transform_factory(ax.transAxes,ax.transData),
                ha="right",va="center",fontsize=10,color="#30373D")
        ax.set_yticks(range(8),names if ax is axs[0] else [""]*8)
        ax.set_ylim(7.65,-.65);ax.set_xlim(lo,hi);axes_style(ax,axis="x")
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.set_title(FLABELS[fold],pad=13);ax.set_xlabel("RMSE（μg/m³）",labelpad=8)
    fig.suptitle("SVR · 污染日误差",fontsize=16,y=.95)
    fig.text(.5,.062,"*原候选：逆频配额＋训练库选轮次；其余GAN：限额配额、epoch100",ha="center",fontsize=9,color="#606970")
    fig.text(.5,.030,"污染日：PM2.5 > 75；三次重复，误差线为标准差",ha="center",fontsize=9,color="#606970")
    pd.DataFrame(data).to_csv(DATA/"02_SVR污染日误差_data.csv",index=False,encoding="utf-8-sig")
    return fig


def fig_qualification(quality):
    order=["original_direction_baseline","natural_reference_ri","natural_reference_ri_sparse_means","threshold_0.20"]
    names=["原约束 0.30","自然RI","自然RI＋稀疏均值","筛选 0.20"]
    q=quality.set_index("profile").loc[order]
    fig,axs=plt.subplots(1,2,figsize=(12.8,7.2))
    fig.subplots_adjust(left=.19,right=.96,bottom=.17,top=.80,wspace=.20)
    for ax,column,title,color in zip(axs,["original_constraint_count","reference_constraint_count"],
        ["原方向门槛","自然参考门槛"],["#4E79A7","#3B8C6E"]):
        for y,p in enumerate(order):
            row=q.loc[p]
            if column=="reference_constraint_count" and row.reference_constraint_applicable_count==0:
                ax.text(.50,y,"—",transform=blended_transform_factory(ax.transAxes,ax.transData),ha="center",va="center",color="#888888",fontsize=14)
                continue
            value=int(row[column]);denom=int(row.generation_count)
            ax.barh(y,value,height=.42,color=color,alpha=.86)
            ax.text(value+.14,y,f"{value}/{denom}",ha="left",va="center",fontsize=12,color="#30373D")
        ax.set_yticks(range(4),names if ax is axs[0] else [""]*4)
        ax.set_ylim(3.7,-.7);ax.set_xlim(0,10.1);ax.set_xticks([0,3,6,9])
        axes_style(ax,axis="x");ax.set_title(title,pad=15);ax.set_xlabel("通过数",labelpad=9)
    fig.suptitle("约束通过数",fontsize=16,y=.95)
    fig.text(.5,.064,"epoch100；每组9次；两套门槛分别判定",ha="center",fontsize=10,color="#606970")
    fig.text(.5,.032,"—：未按该门槛评估",ha="center",fontsize=10,color="#606970")
    q.reset_index().to_csv(DATA/"05_约束通过数_data.csv",index=False,encoding="utf-8-sig")
    return fig


def fig_threshold():
    source=ROOT/"outputs/correlation_threshold_sensitivity_20261014/threshold_sensitivity_summary.csv"
    data=pd.read_csv(source,float_precision="round_trip")
    fig,axs=plt.subplots(1,2,figsize=(12.8,7.2))
    fig.subplots_adjust(left=.08,right=.965,bottom=.18,top=.77,wspace=.30)
    thresholds=[.30,.25,.20];colors=["#4E79A7","#86A0A6","#C78A47"]
    x=np.arange(3);handles=[]
    for j,(t,color) in enumerate(zip(thresholds,colors)):
        s=data[data.correlation_threshold==t].set_index("fold").loc[FOLDS]
        offset=(j-1)*.21
        h=axs[0].plot(x+offset,s.B,linestyle="none",marker="o",ms=7,color=color,label=f"{t:.2f}")[0]
        handles.append(h)
        vals=s.quota_exact_class_moments_U.to_numpy()
        bars=axs[1].bar(x+offset,vals,width=.195,color=color,alpha=.90)
        for bar,value in zip(bars,vals):
            label_offset=(24 if j==1 else 7) if value>=0 else -9
            axs[1].text(bar.get_x()+bar.get_width()/2,value+label_offset,f"{value:.1f}",
                ha="center",va="bottom" if value>=0 else "top",fontsize=9,color="#30373D")
    for ax in axs:
        axes_style(ax);ax.set_xticks(x,[FLABELS[f] for f in FOLDS]);ax.set_xlim(-.6,2.6)
    axs[0].set_ylim(.55,.88);axs[0].set_ylabel("B")
    axs[0].set_title("类别平衡度",pad=15)
    axs[0].axhline(.6,color="#8D9398",ls=(0,(5,4)),lw=1)
    axs[0].text(2.5,.606,"触发阈值 0.60",ha="right",fontsize=10,color="#70777D")
    axs[1].set_ylim(-320,165);axs[1].axhline(0,color="#8D9398",lw=.9)
    axs[1].set_ylabel("U（μg/m³）²");axs[1].set_title("RI 协方差上界",pad=15)
    fig.suptitle("筛选阈值与聚类",fontsize=16,y=.95)
    fig.legend(handles,["0.30","0.25","0.20"],ncol=3,loc="upper center",bbox_to_anchor=(.5,.89),frameon=False,title="相关筛选阈值")
    fig.text(.5,.065,"训练数据；5%整数配额。U<0：类矩与RI非负约束不可同时成立",ha="center",fontsize=9.5,color="#606970")
    fig.text(.5,.034,"U≥0 不证明完整联合分布可行",ha="center",fontsize=9.5,color="#606970")
    data.to_csv(DATA/"06_筛选阈值与聚类_data.csv",index=False,encoding="utf-8-sig")
    return fig


def main():
    OUT.mkdir(exist_ok=True);DATA.mkdir(exist_ok=True)
    png=OUT/"PNG";svg=OUT/"SVG";png.mkdir(exist_ok=True);svg.mkdir(exist_ok=True)
    style()
    summary=pd.read_csv(AUDIT/"prediction_summary.csv",float_precision="round_trip")
    assert (summary.seed_count==3).all() and len(summary)==63
    incumbent=pd.read_csv(AUDIT/"incumbent_context.csv",float_precision="round_trip")
    quality=pd.read_csv(AUDIT/"qualification_summary.csv",float_precision="round_trip")
    figures=[("01_预测误差",fig_prediction_matrix(summary)),("02_SVR污染日误差",fig_svr_context(summary,incumbent))]
    figures.extend(chemistry.build_figures())
    figures.extend([("05_约束通过数",fig_qualification(quality)),("06_筛选阈值与聚类",fig_threshold())])
    chemistry.export_data()
    for name in chemistry.NAMES:
        shutil.copyfile(chemistry.OUT/f"{name}_data.csv",DATA/f"{name}_data.csv")
    pdf=OUT/"实验结果图.pdf"
    with PdfPages(pdf,metadata={"Title":"实验结果图","Subject":"PM2.5 experiments","Author":""}) as book:
        for name,fig in figures:
            assert np.allclose(fig.get_size_inches(),[12.8,7.2])
            fig.savefig(png/f"{name}.png",dpi=300,facecolor="white")
            fig.savefig(svg/f"{name}.svg",facecolor="white")
            book.savefig(fig,facecolor="white")
            plt.close(fig)
    hashes={str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob("*")) if p.is_file() and p.name!="图表核验.json"}
    manifest=dict(figures=[n for n,_ in figures],pages=6,style=STYLE,sources={str(p):sha(p) for p in
        [AUDIT/"prediction_summary.csv",AUDIT/"incumbent_context.csv",AUDIT/"qualification_summary.csv",chemistry.SOURCE]},
        fixed100_primary=True,incumbent_context_selection_explicit=True,all_groups_three_repeats=True,
        no_training=True,no_new_scoring=True,no_checkpoint_selection=True,hashes=hashes)
    (OUT/"图表核验.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    archive=ROOT.parent/"实验结果图_20261014.zip"
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob("*")):
            if p.is_file():z.write(p,arcname=str(Path(OUT.name)/p.relative_to(OUT)))
    print(json.dumps(dict(output=str(OUT),pdf=str(pdf),zip=str(archive),figures=6),ensure_ascii=False))


if __name__=="__main__":main()
