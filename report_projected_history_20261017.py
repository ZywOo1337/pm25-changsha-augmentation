"""Static scientific figures and complete results; no model fitting."""
from pathlib import Path
import json
import hashlib
import audit_seasonal_pilot_20261017 as arithmetic
import report_history_hybrid_20261017 as design
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/projected_history_hybrid_20261017'
REPORT=OUT/'report'
PRIMARY='R1_w010'
SEEDS=[42,2026,3407]
ARMS=['A','B']+[f'{p}_w{w}' for p in ['R0','R1'] for w in ['005','010','025']]
METRICS=['rmse_all','rmse_high','rmse_clean','rmse_gt150','rmse_transition_down',
         'event_peak_amplitude_rmse','n_missed_events','matched_peak_time_absolute_error_sum','peak_prediction']
LABELS={'A':'无扩充','B':'重采样',**{arm:f'{arm.split("_w")[0]} / {int(arm.split("_w")[1])/100:.2f}' for arm in ARMS if '_w' in arm}}
SOURCES={}
sha=arithmetic.sha


def track(p):
    p=Path(p).resolve();SOURCES[str(p)]=sha(p);return p
def read(p):return json.loads(track(p).read_text(encoding='utf-8'))
def csv(p):return pd.read_csv(track(p),float_precision='round_trip')
def dump(p,obj):
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def save(fig,name):return design.save_figure(fig,REPORT/'figures',name)
def textfont(size=7):return design.cjk(size)


def figures(t,frames,g):
    design.style();(REPORT/'figures').mkdir(parents=True,exist_ok=True);paths=[]
    maxval=max(max(f.observed_pm25.max(),f.predicted_pm25.max()) for key,f in frames.items() if key[2]=='selected')
    limit=np.ceil(maxval/25)*25
    fig,axes=plt.subplots(2,3,figsize=(7.1,4.9),constrained_layout=True)
    for j,seed in enumerate(SEEDS):
        for i,arm in enumerate(['A',PRIMARY]):
            ax=axes[i,j];design.axes_style(ax)
            f=frames[seed,arm,'selected'];high=f.observed_pm25>75
            ax.scatter(f.loc[~high,'observed_pm25'],f.loc[~high,'predicted_pm25'],s=4,c='#B7B7B7',alpha=.65,edgecolors='none')
            ax.scatter(f.loc[high,'observed_pm25'],f.loc[high,'predicted_pm25'],s=12,facecolors='none',
                       edgecolors='#0072B2' if arm=='A' else '#009E73',linewidths=.65)
            ax.plot([0,limit],[0,limit],'--',c='#222222',lw=.7)
            ax.set(xlim=(0,limit),ylim=(0,limit),aspect='equal')
            row=t[t.seed.eq(seed)&t.arm.eq(arm)&t.policy.eq('selected')].iloc[0]
            ax.text(.04,.96,f'RMSE = {row.rmse_all:.2f}\n>75: {row.rmse_high:.2f}\n>150: {row.rmse_gt150:.2f}',
                    transform=ax.transAxes,va='top',fontproperties=textfont(6))
            ax.set_title(f"{'abcdef'[i*3+j]}. {'无扩充' if i==0 else '历史约束＋修正'}，seed {seed}",loc='left',fontproperties=textfont(7))
            if i==1:ax.set_xlabel('观测 / (μg·m⁻³)',fontproperties=textfont())
            if j==0:ax.set_ylabel('预测 / (μg·m⁻³)',fontproperties=textfont())
    fig.supxlabel('内部365天；空心点为观测>75；虚线为1∶1。主方案扩充权重固定0.10，展示全部3个seed。',fontproperties=textfont())
    paths+=save(fig,'Fig01_主方案_三个种子等轴散点')

    fig,axes=plt.subplots(3,1,figsize=(7.1,5.2),constrained_layout=True)
    for ax,seed in zip(axes,SEEDS):
        design.axes_style(ax);f=frames[seed,'A','selected'];q=frames[seed,PRIMARY,'selected']
        ax.plot(f.date,f.observed_pm25,color='#222222',lw=.7,label='观测')
        ax.plot(f.date,f.predicted_pm25,color='#888888',lw=.65,ls='--',label='无扩充')
        ax.plot(q.date,q.predicted_pm25,color='#009E73',lw=.65,label='历史约束＋修正')
        ax.set(xlim=(f.date.min(),f.date.max()),ylim=(0,limit))
        ax.set_title(f'seed {seed}',loc='left',fontproperties=textfont())
        ax.set_ylabel('PM₂.₅ / (μg·m⁻³)',fontproperties=textfont())
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2));ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    axes[0].legend(prop=textfont(6),ncol=3,loc='upper left')
    fig.supxlabel('全部内部留出日期（2021-03—2022-02）；各方法分别按整体RMSE选择轮次。',fontproperties=textfont())
    paths+=save(fig,'Fig02_主方案_完整日期曲线')

    titles=['整体','观测>75','普通日（≤75）','观测>150']
    fig,axes=plt.subplots(2,2,figsize=(7.1,4.3),constrained_layout=True)
    labels=['无扩充','重采样']+[f'{p}\n{w}' for p in ['R0','R1'] for w in ['0.05','0.10','0.25']]
    for ax,key,title in zip(axes.flat,METRICS[:4],titles):
        design.axes_style(ax);vals=[]
        for x,arm in enumerate(ARMS):
            r=g[g.arm.eq(arm)&g.policy.eq('selected')].iloc[0]
            color='#0072B2' if arm=='A' else '#999999' if arm=='B' or arm.startswith('R0') else '#009E73'
            ax.errorbar(x,r[key+'_mean'],yerr=r[key+'_sd'],fmt='o',ms=3,c=color,capsize=2,lw=.7)
            s=t[t.arm.eq(arm)&t.policy.eq('selected')].set_index('seed')
            for j,seed in enumerate(SEEDS):ax.scatter(x+(j-1)*.12,s.loc[seed,key],marker=['o','s','^'][j],s=8,facecolors='none',edgecolors=color,lw=.5)
            vals.extend([r[key+'_mean']-r[key+'_sd'],r[key+'_mean']+r[key+'_sd'],*s[key].tolist()])
        lo,hi=min(vals),max(vals);pad=max((hi-lo)*.13,.1)
        ax.set(ylim=(lo-pad,hi+pad),xlim=(-.55,len(ARMS)-.45));ax.set_xticks(range(len(ARMS)),labels,fontproperties=textfont(6))
        ax.set_title(title,loc='left',fontproperties=textfont(8));ax.set_ylabel('RMSE / (μg·m⁻³)',fontproperties=textfont())
    fig.supxlabel('R0：物化GAN＋修正；R1：历史惩罚GAN＋修正。数字为扩充权重；实心为均值±SD，空心为全部seed，数值轴为局部范围。',fontproperties=textfont(6))
    paths+=save(fig,'Fig03_全部权重_误差对比')

    f=frames[42,'A','selected'];high=f.observed_pm25>150
    dates=f.loc[high,'date'];observed=f.loc[high,'observed_pm25'].to_numpy();positions=np.arange(len(dates))
    fig,ax=plt.subplots(figsize=(7.1,2.8),constrained_layout=True);design.axes_style(ax)
    ax.scatter(positions,observed,c='#222222',marker='D',s=16,label='观测',zorder=4)
    for k,(arm,color,label) in enumerate([('A','#888888','无扩充'),(PRIMARY,'#009E73','历史约束＋修正')]):
        values=np.stack([frames[s,arm,'selected'].loc[high,'predicted_pm25'].to_numpy() for s in SEEDS])
        off=(-.16 if k==0 else .16)
        ax.errorbar(positions+off,values.mean(0),yerr=values.std(0,ddof=1),fmt='o',ms=3,c=color,capsize=2,lw=.7,label=label)
        for j in range(3):ax.scatter(positions+off+(j-1)*.04,values[j],s=8,facecolors='none',edgecolors=color,marker=['o','s','^'][j],lw=.6)
    ax.set_xticks(positions,[d.strftime('%Y-%m-%d') for d in dates],rotation=25,ha='right',fontsize=6)
    ax.set_ylabel('浓度 / (μg·m⁻³)',fontproperties=textfont());ax.set_ylim(70,limit+5)
    ax.legend(prop=textfont(6),ncol=3,loc='lower left',bbox_to_anchor=(0,1.01),borderaxespad=0.)
    fig.supxlabel('全部7个观测>150的日期；均值±seed间SD及全部seed。浓度轴从70起；SD不是置信区间。',fontproperties=textfont(6))
    paths+=save(fig,'Fig04_全部极端日期_预测与观测')
    return paths


def main():
    complete=read(OUT/'run_complete.json');assert complete['completed']
    audit=read(ROOT/'diagnostics/projected_history_review_20261017/audit_receipt.json');assert audit['verified']
    t=csv(OUT/'validation_metrics.csv');generation=csv(OUT/'generation_summary.csv');screen=read(OUT/'screening_decision.json')
    assert len(t)==48 and set(t.arm)==set(ARMS)
    frames={};maxerror=0.
    for r in t.itertuples():
        f=csv(r.prediction_path);assert len(f)==365 and f.date.min()=='2021-03-01' and f.date.max()=='2022-02-28'
        s=arithmetic.independent_metrics(f.observed_pm25.to_numpy(),f.observed_lag1.to_numpy(),f.predicted_pm25.to_numpy())
        for k,v in s.items():
            if hasattr(r,k):maxerror=max(maxerror,arithmetic.close(getattr(r,k),v,1e-10,1e-12))
        f['date']=pd.to_datetime(f.date);frames[r.seed,r.arm,r.policy]=f
    rows=[]
    for policy in ['selected','fixed200']:
        for arm in ARMS:
            sub=t[t.arm.eq(arm)&t.policy.eq(policy)];assert len(sub)==3 and set(sub.seed)==set(SEEDS)
            rows.append(dict(arm=arm,policy=policy,**{f'{k}_{stat}':float(getattr(sub[k],stat)()) for k in METRICS for stat in ['mean','std']}))
    g=pd.DataFrame(rows);g.rename(columns={k:k[:-4]+'_sd' for k in g.columns if k.endswith('_std')},inplace=True)
    REPORT.mkdir(parents=True,exist_ok=True)
    t.to_csv(REPORT/'all_seed_metrics.csv',index=False);g.to_csv(REPORT/'group_mean_sd.csv',index=False)
    contrasts=[]
    for seed in SEEDS:
        a=t[t.seed.eq(seed)&t.arm.eq('A')&t.policy.eq('selected')].iloc[0]
        for arm in ARMS[2:]:
            q=t[t.seed.eq(seed)&t.arm.eq(arm)&t.policy.eq('selected')].iloc[0]
            contrasts.append(dict(seed=seed,arm=arm,**{f'delta_{k}':float(q[k]-a[k]) for k in METRICS}))
    pd.DataFrame(contrasts).to_csv(REPORT/'matched_seed_differences.csv',index=False)
    lines=['# 修正失败槽位后的完整实验','',
        '6个扩充池均达到109条，完成18个预测模型。复用6个已有GAN，未新训GAN；固定候选中1280行做范围修正，PM标签未修改。原已接受样本保持逐值一致，未放宽任何验收条件。','',
        'R0为原物化／季节GAN加范围修正；R1为历史惩罚GAN加同样修正。三个扩充权重0.05、0.10、0.25全部运行。主方案在训练前固定为R1、权重0.10，不能事后改选有利组。','',
        '以下为内部365天、按整体RMSE选轮次的三个种子均值±样本SD，单位μg/m³。','',
        '|方案|整体RMSE|>75 RMSE|普通日RMSE|>150 RMSE|转折RMSE|',
        '|---|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        r=g[g.arm.eq(arm)&g.policy.eq('selected')].iloc[0]
        lines.append('|'+LABELS[arm]+'|'+'|'.join(f'{r[k+"_mean"]:.2f} ± {r[k+"_sd"]:.2f}' for k in METRICS[:5])+'|')
    lines+=['','主方案逐种子结果：','','|seed|整体A→R1|高值A→R1|普通日A→R1|>150 A→R1|真实最高日预测A→R1|全部筛选满足|',
            '|---:|---:|---:|---:|---:|---:|---|']
    for seed in SEEDS:
        a=t[t.seed.eq(seed)&t.arm.eq('A')&t.policy.eq('selected')].iloc[0]
        q=t[t.seed.eq(seed)&t.arm.eq(PRIMARY)&t.policy.eq('selected')].iloc[0]
        d=next(r for r in screen['results'] if r['seed']==seed)
        lines.append(f'|{seed}|'+'|'.join(f'{a[k]:.2f} → {q[k]:.2f}' for k in ['rmse_all','rmse_high','rmse_clean','rmse_gt150','peak_prediction'])+f'|{"是" if d["passed"] else "否"}|')
    passed=sum(r['passed'] for r in screen['results'])
    lines+=['',f'主方案完整筛选通过{passed}/3个seed。真实最高日为2021-12-08，观测168.1。观测>75共39天，>150共7天；平均高值误差和最强峰值分别检查。',
        '', '按主轮次规则，六组扩充设置的平均高值RMSE均下降，但普通日RMSE均上升。降低扩充权重缓和了部分代价，未消除高值与普通日之间的取舍。三种子是在同一年份上重复训练，不是三个独立外部测试。',
        '', '验收完整不代表预测有效。修正只处理训练经验范围内的环境量；不把经验范围叫化学定律，RI仍为NO₂+MDA8代理。所有GAN原有物化约束保留。',
        '', '最终六个扩充池的PM–RI相关均为负（generation_summary.csv）。类配额重加权会改变总体相关；保留训练内关联软损失，也不保证最终池全局正相关。这项已知限制没有在本轮得到解决，不能声称物化机制已经验证。',
        '',f'保持原样的R1 seed3407、权重0.25，其200轮轨迹复现上一轮，最大绝对误差{complete["unchanged_pool_replication_max_abs_error"]:.3g}。',
        '', '全部权重和两个轮次策略在all_seed_metrics.csv，事件、漏检和峰时记录在实验目录event_metrics.csv。相同内部年份既用于选轮次也用于实验筛选，属于探索结果；本轮未做外部测试。','',
        '独立数值实现复核了候选修正、原硬验收、首个接受索引、全部18模型的首批梯度和Adam更新、200轮评价以及48条评价和576条事件。']
    paths=figures(t,frames,g)
    lines+=['','## 图','']
    for p in paths:
        if str(p).endswith('.png'):lines.append(f'![{Path(p).stem}]({Path(p).resolve().as_posix()})\n')
    md=REPORT/'完整结果.md';md.write_text('\n'.join(lines),encoding='utf-8')
    track(__file__)
    for p,d in SOURCES.items():assert sha(p)==d,p
    outputs={str(p):sha(p) for p in REPORT.rglob('*') if p.is_file() and p.name!='report_integrity.json'}
    dump(REPORT/'report_integrity.json',dict(verified=True,report_fits=0,predictions_checked=48,
        metric_max_abs_error=maxerror,input_hashes=SOURCES,output_hashes=outputs,
        primary=PRIMARY,all_seeds_and_weights_reported=True,no_independent_test_claim=True))
    print(json.dumps(dict(verified=True,figures=4,report=str(md),prediction_rows=48,primary_pass_count=passed),ensure_ascii=False))


if __name__=='__main__':main()
