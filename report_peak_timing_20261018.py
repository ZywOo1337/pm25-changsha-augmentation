"""Zero-fit report of both frozen peak-timing experiments; all seeds retained."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.lines import Line2D
import report_epl_mlp_20261017 as design

ROOT = Path(__file__).resolve().parent
STAGES = {'A': ROOT/'outputs/peak_timing_priority_20261018',
          'B': ROOT/'outputs/peak_environment_delta_20261018'}
OUT = ROOT/'outputs/peak_timing_report_20261018'
SEEDS = [42, 2026, 3407]
ARMS = ['F_mse','F_p01','F_p05','E_mse','E_p01','E_p05','D_mse','D_p01','D_p05']
LABELS = {'F_mse':'原输入 / MSE','F_p01':'原输入 / 排序0.1','F_p05':'原输入 / 排序0.5',
          'E_mse':'去PM历史 / MSE','E_p01':'去PM历史 / 排序0.1','E_p05':'去PM历史 / 排序0.5',
          'D_mse':'加环境变化 / MSE','D_p01':'加环境变化 / 排序0.1','D_p05':'加环境变化 / 排序0.5'}
COLORS = {'F_mse':'#777777','D_mse':'#0072B2','D_p01':'#D55E00'}
HASHES = {}

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def track(path):
    path=Path(path).resolve()
    assert path.name != 'supplied_data.csv', 'Reports use saved outcomes only.'
    digest=sha(path)
    assert str(path) not in HASHES or HASHES[str(path)]==digest
    HASHES[str(path)]=digest
    return path
def csv(path): return pd.read_csv(track(path),float_precision='round_trip')
def js(path): return json.loads(track(path).read_text(encoding='utf-8-sig'))
def dump(path,value): Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def font(size=8): return design.cjk(size)
def save(fig,name): return design.save_figure(fig,OUT/'figures',name)
def boolean(x): return str(x).lower()=='true'
def fmt(x,n=3): return '—' if pd.isna(x) else f'{float(x):.{n}f}'

def read_all():
    tables=[];events=[];inventories=[];audits=[];epochs=[];frames={}
    for stage,out in STAGES.items():
        audits.append(js(ROOT/f'diagnostics/{"peak_timing" if stage=="A" else "peak_environment_delta"}_review_20261018/audit_receipt.json'))
        assert audits[-1]['verified'] and audits[-1]['source_files_unchanged']
        assert js(out/'run_complete.json')['completed']
        for name in ['protocol_before_training.json','screening_decision.json','source_hashes.json']:
            js(out/name)
        t=csv(out/'validation_metrics.csv');t['stage']=stage;tables.append(t)
        e=csv(out/'event_metrics.csv');e['stage']=stage;events.append(e)
        inv=csv(out/'fit_inventory.csv');inv['stage']=stage;inventories.append(inv)
        for row in t.itertuples(index=False):
            f=csv(row.prediction_path);f.date=pd.to_datetime(f.date)
            assert len(f)==365 and f.date.min()==pd.Timestamp('2021-03-01') and f.date.max()==pd.Timestamp('2022-02-28')
            assert f.date.is_monotonic_increasing and not f.date.duplicated().any()
            assert np.isclose(np.sqrt(np.mean((f.predicted_pm25-f.observed_pm25)**2)),row.rmse_all,rtol=1e-12,atol=1e-12)
            frames[int(row.seed),row.arm,row.policy]=f
        for row in inv.itertuples(index=False):
            h=csv(out/f'predictor/seed_{row.seed}/arm_{row.arm}/training_history.csv')
            assert len(h)==200 and h.epoch.tolist()==list(range(1,201))
            h['seed']=int(row.seed);h['arm']=row.arm;h['stage']=stage;epochs.append(h)
    t=pd.concat(tables,ignore_index=True);e=pd.concat(events,ignore_index=True)
    inv=pd.concat(inventories,ignore_index=True);h=pd.concat(epochs,ignore_index=True)
    assert len(inv)==27 and int(inv.actual_new_fits.sum())==27
    assert len(t)==66 and len(e)==792
    reference=frames[42,'F_mse','rmse_selected']
    for f in frames.values():
        assert np.array_equal(reference.observed_pm25.to_numpy(),f.observed_pm25.to_numpy())
        assert np.array_equal(reference.date.to_numpy(),f.date.to_numpy())
    return t,e,inv,h,frames,audits

def summaries(t,h):
    metrics=['rmse_all','rmse_clean','rmse_high','rmse_gt150','event_peak_amplitude_rmse',
             'weighted_timing_cost','matched_peak_time_mae','n_missed_events','n_false_predicted_events',
             'on_time_events','peak_prediction']
    records=[]
    for arm in ARMS:
        for policy in ['rmse_selected','timing_selected','fixed200']:
            r=t[t.arm.eq(arm)&t.policy.eq(policy)]
            rec={'arm':arm,'label':LABELS[arm],'policy':policy,'n_seeds':len(r),'complete_three_seeds':len(r)==3}
            for key in metrics:
                rec[key+'_mean']=float(r[key].mean()) if len(r)==3 else None
                rec[key+'_sd']=float(r[key].std(ddof=1)) if len(r)==3 else None
            records.append(rec)
    summary=pd.DataFrame(records)
    counts=[]
    for (seed,arm),g in h.groupby(['seed','arm'],sort=False):
        eligible=g.timing_eligible.map(boolean)
        top=g.highest_event_offset_days.eq(0)&g.highest_event_matched.map(boolean)
        counts.append({'seed':int(seed),'arm':arm,'eligible_epochs':int(eligible.sum()),
                       'highest_event_on_time_epochs':int(top.sum()),
                       'highest_event_on_time_and_eligible_epochs':int((top&eligible).sum()),
                       'global_max_on_time_epochs':int(g.global_peak_date_offset_days.eq(0).sum())})
    return summary,pd.DataFrame(counts)

def make_figures(t,e,h,frames,counts):
    design.style();paths=[]
    reference=frames[42,'F_mse','rmse_selected'];highest_date=reference.loc[reference.observed_pm25.idxmax(),'date']
    # The window is determined solely by the observed maximum, not selected to flatter a model.
    window=(highest_date-pd.Timedelta(days=4),highest_date+pd.Timedelta(days=4))
    fig,axs=plt.subplots(1,3,figsize=(8.5,2.9),sharey=True,constrained_layout=True)
    for j,(ax,seed) in enumerate(zip(axs,SEEDS)):
        design.axes_style(ax);f=frames[seed,'F_mse','rmse_selected'];m=f.date.between(*window)
        ax.plot(f.loc[m,'date'],f.loc[m,'observed_pm25'],'o-',color='#222222',ms=3,lw=1.2,label='观测')
        for arm in COLORS:
            f=frames[seed,arm,'rmse_selected'];p=f.loc[m]
            ax.plot(p.date,p.predicted_pm25,marker={'F_mse':'s','D_mse':'^','D_p01':'o'}[arm],ms=2.3,
                    color=COLORS[arm],lw=.9,ls='--' if arm=='F_mse' else '-',label=LABELS[arm])
        ax.axvline(highest_date,color='#222222',lw=.65,ls=':')
        row=t[t.seed.eq(seed)&t.arm.eq('D_p01')&t.policy.eq('rmse_selected')].iloc[0]
        ax.text(.03,.97,f'新方案峰日：{int(row.highest_event_offset_days):+d} 天',transform=ax.transAxes,va='top',fontproperties=font(8))
        ax.set_title(f'{"abc"[j]}. seed {seed}',loc='left',fontsize=9)
        ax.set(xlim=window,ylim=(0,190));ax.xaxis.set_major_locator(mdates.DayLocator(interval=2));ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
        ax.set_xlabel('2021年12月',fontproperties=font())
    axs[0].set_ylabel('PM₂.₅ / (μg·m⁻³)',fontproperties=font())
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,['观测','原26输入','加环境日变化','环境日变化＋峰日排序'],
               ncol=4,loc='outside lower center',prop=font(7.5),columnspacing=1.4)
    paths+=save(fig,'Fig01_最高污染过程_三个种子')

    # Complete three-seed RMSE-selected policies for every arm, so eligibility never creates survivor means.
    fig,axs=plt.subplots(1,3,figsize=(8.5,4.7),sharey=True,constrained_layout=True)
    cmap=ListedColormap(['#2166AC','#92C5DE','#F5F5F5','#F4A582','#B2182B']);cmap.set_bad('#808080')
    norm=BoundaryNorm([-2.5,-1.5,-.5,.5,1.5,2.5],cmap.N)
    for ax,seed in zip(axs,SEEDS):
        r=e[e.seed.eq(seed)&e.policy.eq('rmse_selected')]
        matrix=np.full((len(ARMS),12),np.nan)
        for i,arm in enumerate(ARMS):
            v=r[r.arm.eq(arm)].sort_values('event_id');assert len(v)==12
            for k,q in enumerate(v.itertuples(index=False)):
                if boolean(q.matched):matrix[i,k]=q.peak_offset_days
        ax.imshow(matrix,cmap=cmap,norm=norm,aspect='auto')
        for (i,k),value in np.ndenumerate(matrix):
            text='漏' if np.isnan(value) else str(int(value)) if value==0 else f'{int(value):+d}'
            ax.text(k,i,text,ha='center',va='center',fontproperties=font(6.3),color='white' if np.isnan(value) or abs(value)>=2 else '#222222')
        dates=r[r.arm.eq('F_mse')].sort_values('event_id').observed_peak_date
        ax.set_xticks(range(12),[d[5:] for d in dates],rotation=90,fontsize=6.5)
        ax.set_yticks(range(len(ARMS)),[LABELS[a] for a in ARMS],fontproperties=font(7))
        ax.set_title(f'seed {seed}',loc='left',fontsize=9)
        ax.set_xlabel('真实过程峰日（月-日）',fontproperties=font())
        for y in [2.5,5.5]:ax.axhline(y,color='white',lw=2)
        ax.tick_params(length=0)
    fig.supxlabel('负值：提前；0：同日；正值：滞后（天）；灰色：漏报。全部方法均按整体RMSE选轮次。',fontproperties=font(7))
    paths+=save(fig,'Fig02_全部污染过程_时间偏差')

    fig,axs=plt.subplots(1,3,figsize=(8.5,4.0),sharey=True,constrained_layout=True)
    columns=['weighted_timing_cost','rmse_all','rmse_high']
    titles=['含漏报惩罚的加权时间误差 / 天','整体 RMSE / (μg·m⁻³)','观测>75日 RMSE / (μg·m⁻³)']
    r=t[t.policy.eq('rmse_selected')]
    for ax,key,title in zip(axs,columns,titles):
        design.axes_style(ax)
        for i,arm in enumerate(ARMS):
            v=r[r.arm.eq(arm)].set_index('seed').loc[SEEDS,key].to_numpy()
            color='#777777' if arm.startswith('F') else '#8870A9' if arm.startswith('E') else '#009E73'
            ax.plot([v.min(),v.max()],[i,i],color=color,lw=.7,alpha=.5)
            for j in range(3):ax.scatter(v[j],i+(j-1)*.13,marker=['o','s','^'][j],s=14,facecolors='none',edgecolors=color,lw=.65)
            ax.scatter(v.mean(),i,s=16,c=color,marker='D',zorder=4)
        ax.set_yticks(range(len(ARMS)),[LABELS[a] for a in ARMS],fontproperties=font(7.5))
        ax.set_ylim(len(ARMS)-.6,-.6);ax.set_xlabel(title,fontproperties=font(7.5))
        ax.grid(axis='x',color='#EEEEEE',lw=.5)
        for y in [2.5,5.5]:ax.axhline(y,color='#CCCCCC',lw=.5)
    fig.supxlabel('全部365天、全部3个seed；空心符号为单次运行，实心菱形为三次均值。时间误差中漏报按3天计。',fontproperties=font(7))
    paths+=save(fig,'Fig03_时间与浓度误差_全部方法')

    fig,axs=plt.subplots(1,2,figsize=(8.5,4.0),constrained_layout=True,gridspec_kw={'width_ratios':[1,1.5]})
    ax=axs[0];matrix=np.zeros((len(ARMS),3))
    for i,arm in enumerate(ARMS):
        for j,seed in enumerate(SEEDS):matrix[i,j]=counts[(counts.arm.eq(arm))&counts.seed.eq(seed)].eligible_epochs.iloc[0]
    ax.imshow(matrix,cmap='Greens',vmin=0,vmax=max(matrix.max(),1),aspect='auto')
    for (i,j),v in np.ndenumerate(matrix):ax.text(j,i,str(int(v)),ha='center',va='center',fontsize=8,color='white' if v>matrix.max()*.6 else '#222222')
    ax.set_xticks(range(3),[str(s) for s in SEEDS]);ax.set_yticks(range(9),[LABELS[a] for a in ARMS],fontproperties=font(7))
    ax.set_title('a. 200轮中满足全部保护条件的轮数',loc='left',fontproperties=font(8))
    ax.tick_params(length=0)
    ax=axs[1];design.axes_style(ax)
    for j,seed in enumerate(SEEDS):
        for k,(arm,offset) in enumerate([('F_mse',-.15),('D_p01',.15)]):
            g=t[t.seed.eq(seed)&t.arm.eq(arm)&t.policy.eq('timing_selected')]
            y=j+offset
            if len(g):
                q=g.iloc[0];ax.scatter(q.weighted_timing_cost,y,c=COLORS[arm],s=24,marker='o' if arm=='F_mse' else 's')
                ax.text(q.weighted_timing_cost+.04,y,f'漏{int(q.n_missed_events)} / 误{int(q.n_false_predicted_events)}',va='center',fontproperties=font(7))
            else:ax.text(.04,y,'无合格轮次',va='center',color=COLORS[arm],fontproperties=font(8))
    ax.set_yticks(range(3),[f'seed {s}' for s in SEEDS]);ax.set_ylim(2.5,-.5);ax.set_xlim(0,1.75)
    ax.set_xlabel('含漏报惩罚的加权时间误差 / 天',fontproperties=font(8))
    ax.set_title('b. 按峰时优先选轮次；保留未合格结果',loc='left',fontproperties=font(8))
    ax.legend(handles=[Line2D([],[],color=COLORS[a],marker=m,ls='',label=LABELS[a]) for a,m in [('F_mse','o'),('D_p01','s')]],prop=font(7),loc='lower right')
    fig.supxlabel('保护条件相对旧无扩充模型：整体RMSE≤1.10倍、普通日≤1.05倍、漏报不增加、误报最多增加1个。',fontproperties=font(7))
    paths+=save(fig,'Fig04_峰时优先选择_资格与代价')

    fig,axs=plt.subplots(3,1,figsize=(8.5,4.8),sharex=True,sharey=True,constrained_layout=True)
    for ax,seed in zip(axs,SEEDS):
        design.axes_style(ax)
        f=frames[seed,'F_mse','rmse_selected']
        ax.plot(f.date,f.observed_pm25,c='#222222',lw=.75,label='观测')
        ax.plot(f.date,f.predicted_pm25,c=COLORS['F_mse'],ls='--',lw=.65,label=LABELS['F_mse'])
        f=frames[seed,'D_p01','rmse_selected'];ax.plot(f.date,f.predicted_pm25,c=COLORS['D_p01'],lw=.7,label=LABELS['D_p01'])
        ax.set_title(f'seed {seed}',loc='left',fontsize=8);ax.set_ylim(0,190)
        ax.set_ylabel('μg·m⁻³',fontsize=8)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2));ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    axs[0].legend(prop=font(7),ncol=3,loc='upper left')
    axs[-1].set_xlim(reference.date.min(),reference.date.max())
    paths+=save(fig,'Fig05_完整留出期_观测与预测')
    return paths,window

def markdown(t,summary,counts,window):
    def get(arm):return summary[summary.arm.eq(arm)&summary.policy.eq('rmse_selected')].iloc[0]
    f=get('F_mse');d=get('D_p01');d0=get('D_mse')
    lines=['# 峰值滞后专项实验（2026-10-18）','',
           '本轮完成27次预测器训练：第一组18次、第二组9次。没有重新训练GAN；沿用已有物化/季节/历史软约束GAN扩充池，每seed109条，扩充权重0.10。',
           '', '**结论：加入环境日变化后，部分过程更准、整体误差也下降，但最高峰尚未对齐，并增加了漏报。本轮不宣布解决滞后，也不自动替换现有主方案。**',
           '', '## 设计与数据', '',
           '- 第一组：原26输入（F）与屏蔽6个PM历史输入（E）；各自比较MSE、峰日排序权重0.1、0.5，共6方案×3seed。',
           '- 第二组：保留26输入，再加入20个当天减昨日的环境变化量（D），比较相同3种损失，共3方案×3seed。新增分支1280参数、初始为0；初始输出与旧网络完全一致。特征和容量同时改变，不能把全部收益归因于排序损失。',
           '- 真实训练截止2021-02-21，7天空档；内部留出2021-03-01至2022-02-28，共365天、39个>75日、12个污染过程。每次200轮、1800次更新，3seed全部保留。未评估外层年份。',
           '- 从129个训练期真实高值过程中构造504组“峰日—邻日”排序对，邻日为±1、±2天且浓度更低。训练约束预测的峰日值高于邻日，间隔目标为真实浓度差的一半。验证日期不进入训练对；合成行不被拼成虚假的时间序列。',
           '- 每天输入使用当天环境、昨日环境和截至昨日的PM。没有使用明天特征，没有把预测曲线事后左移。这是有当天环境输入的浓度估计，不能直接当作提前一天预报。',
           '', '## 同一选择规则下的完整比较', '',
           '下表均按各自内部整体RMSE最低轮次选模型，数值为完整3seed均值。峰时优先的资格筛选另列，避免只平均合格seed。', '',
           '| 方法 | 整体RMSE | 高值日RMSE | 普通日RMSE | 加权时间误差/天 | 匹配峰时MAE/天 | 同日/12过程 | 漏报/12过程 | 误报过程 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        r=get(arm);keys=['rmse_all','rmse_high','rmse_clean','weighted_timing_cost','matched_peak_time_mae','on_time_events','n_missed_events','n_false_predicted_events']
        lines.append('|'+LABELS[arm]+'|'+'|'.join(fmt(r[k+'_mean'],2) for k in keys)+'|')
    lines += ['',f'相对原输入MSE，新方案（D_p01）的整体RMSE由{f.rmse_all_mean:.2f}降至{d.rmse_all_mean:.2f}，高值日由{f.rmse_high_mean:.2f}降至{d.rmse_high_mean:.2f}；但每次平均漏报由{f.n_missed_events_mean:.2f}增至{d.n_missed_events_mean:.2f}个。',
              f'同一46输入下，D_mse的整体RMSE为{d0.rmse_all_mean:.2f}，优于D_p01的{d.rmse_all_mean:.2f}；D_p01的加权峰时误差{d.weighted_timing_cost_mean:.3f}天低于D_mse的{d0.weighted_timing_cost_mean:.3f}天。因此排序损失的收益主要体现在时间指标，存在浓度精度取舍。',
              '', '## 最高峰必须单独看', '',
              '真实最高值为2021-12-08的168.1 μg·m⁻³。下面保留全部seed，正值表示晚、负值表示早。', '',
              '| seed | 原输入MSE：事件峰日偏差 | 新方案：事件峰日偏差 | 新方案在真实峰日的预测 | 新方案全年最大预测日期 |',
              '|---|---:|---:|---:|---|']
    for seed in SEEDS:
        old=t[t.seed.eq(seed)&t.arm.eq('F_mse')&t.policy.eq('rmse_selected')].iloc[0]
        new=t[t.seed.eq(seed)&t.arm.eq('D_p01')&t.policy.eq('rmse_selected')].iloc[0]
        lines.append(f'|{seed}|{int(old.highest_event_offset_days):+d}天|{int(new.highest_event_offset_days):+d}天|{new.peak_prediction:.2f}|{new.maximum_prediction_date}|')
    lines += ['', '三次新方案为提前1天、滞后1天、滞后1天，最高峰没有一次同日。不能把“由滞后变提前”视为到位。',
              '', '## 峰时优先选轮次的结果', '',
              '在看新训练结果之前已固定：整体RMSE不超过旧无扩充模型的1.10倍、普通日不超过1.05倍，漏报过程不增加，误报最多增加1个；通过后再优先最小化峰时误差。没有合格轮次就记缺失，绝不补选一个看起来更好的轮次。', '',
              '| seed | 原输入MSE：轮次/加权误差/漏报/误报 | 新方案：轮次/加权误差/漏报/误报 |',
              '|---|---|---|']
    for seed in SEEDS:
        values=[]
        for arm in ['F_mse','D_p01']:
            r=t[t.seed.eq(seed)&t.arm.eq(arm)&t.policy.eq('timing_selected')]
            values.append('无合格轮次' if not len(r) else f'{int(r.iloc[0].epoch)} / {r.iloc[0].weighted_timing_cost:.3f}天 / {int(r.iloc[0].n_missed_events)} / {int(r.iloc[0].n_false_predicted_events)}')
        lines.append(f'|{seed}|'+ '|'.join(values)+'|')
    lines += ['', 'D_p01只有2/3seed存在合格轮次；同输入对照D_mse比较时，seed2026多漏1个过程，seed3407加权时间指标持平。因此预先固定的“三个seed均改善且最高峰同日”判据未通过。第一组主方案F_p05也未通过全部判据。',
              '', '## 这次结果说明什么', '',
              '1. PM历史包含必要信息。直接屏蔽后，整体RMSE约18.4–18.9，明显变差；不能靠去掉昨日浓度解决问题。',
              '2. 当前环境的日变化是有用信号。D_mse整体RMSE低于原F_mse；但这一对照同时增加了输入和参数，需要后续再验证可迁移性。',
              '3. 邻日排序能改善部分峰日，仍不能稳定识别最强过程的转折。D的9次训练共1800个轮次，全年预测最大值日期均没有与真实最高峰日期一致；这排除了单靠现有轨迹换一个轮次就能对齐最高峰的做法，不证明其他模型不可能成功。',
              '4. 匹配成功后的时间MAE会遗漏漏报代价，必须同时报告漏报、误报；加权时间指标也不能代替最高峰单项检查。',
              '', '## 下一步顺序', '',
              '先保留当前环境变化输入和PM历史，把上升—峰顶—下降的转折识别作为下一项独立验证：在训练期划出更早的时间验证块，对短窗变化斜率和峰后回落分别监督，并检查最大污染过程的样本支持；达到固定的漏报/误报保护条件后，再考虑幅度增强。物化约束继续保留在扩充端，暂不靠增加合成条数补偿时间信息不足。',
              '', '## 边界和核验', '',
              '- 两组均通过独立NumPy梯度、第一步Adam、全部200轮验证指标、选轮次、66份保存预测及792条事件记录核验；报告和核验不拟合模型、不更新参数。原MSE对照逐轮复现旧结果。',
              '- DI/RI等约束沿用已有GAN端软约束。RI使用NO₂+MDA8代理，不能称为已验证的化学守恒；修正池已知存在配额筛选改变总体相关方向的问题，本轮没有据此声称机理成立。',
              '- 本内部年份此前已经多次使用，两组又是顺序探索，结果属于探索性调优，不是独立盲测或论文最终结论。最终CTGAN插补数据的原始插补独立性仍未证实。',
              '- 排序目标受“区分幅度与时间误差”的研究思路启发；本轮是邻日排序损失，不是DILATE复现，也未据此宣称创新性。[DILATE原论文](https://proceedings.neurips.cc/paper_files/paper/2019/hash/466accbac9a66b805ba50e42ad715740-Abstract.html)。',
              '', '## 图与数据', '',
              '- figures/Fig01：真实最高峰±4天，所有seed；Fig02：全部12过程偏差；Fig03：9方案完整三次结果；Fig04：峰时选择资格与漏报误报；Fig05：完整365天。PNG为600 dpi，另存SVG。',
              '- all66_validation_results.csv、all792_event_records.csv、all27_training_inventory.csv保留完整结果；complete_three_seed_summary.csv对缺少合格seed的组合不计算均值；all200_epoch_diagnostics.csv记录资格和峰日情况。', '']
    (OUT/'本轮结论.md').write_text('\n'.join(lines),encoding='utf-8')

def main():
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'figures').mkdir(exist_ok=True)
    track(Path(__file__));track(ROOT/'report_epl_mlp_20261017.py')
    t,e,inv,h,frames,audits=read_all();summary,counts=summaries(t,h)
    for name,frame in [('all66_validation_results.csv',t),('all792_event_records.csv',e),
                       ('all27_training_inventory.csv',inv),('complete_three_seed_summary.csv',summary),
                       ('all200_epoch_diagnostics.csv',counts)]:
        frame.to_csv(OUT/name,index=False,encoding='utf-8-sig')
    paths,window=make_figures(t,e,h,frames,counts);markdown(t,summary,counts,window)
    assert all(sha(p)==s for p,s in HASHES.items())
    dump(OUT/'report_input_hashes.json',HASHES)
    outputs={str(p.resolve()):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name not in ['report_integrity.json','交付核验.json']}
    dump(OUT/'report_integrity.json',{'verified':True,'report_fits':0,'report_optimizer_steps':0,
         'new_predictor_fits':27,'new_GAN_fits':0,'evaluation_rows':len(t),'event_rows':len(e),
         'input_files_unchanged':True,'source_file_count':len(HASHES),'figures':paths,
         'window_rule':'observed annual maximum date +/-4 days','numeric_date_cap':'2022-02-28',
         'complete_seed_means_only':True,'no_outer_evaluation':True,'lag_solved':False,'outputs':outputs})
    print(json.dumps({'completed':True,'report':str(OUT),'figures':len(paths)//2,'new_predictor_fits':27,'lag_solved':False},ensure_ascii=False))

if __name__=='__main__':main()
