"""Report only saved, capped outcomes; no models/arrays/raw data or fitting."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
import report_epl_mlp_20261017 as design

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/tabular_signal_20261018'
AUDIT=ROOT/'diagnostics/tabular_signal_review_20261018'
REPORT=OUT/'report'
SEEDS=[42,2026,3407]
ARMS=['P_pool','C46_real','C46_GAN','C50_real','C50_GAN','H_half']
LABEL={'P_pool':'原模型','C46_real':'树46·真实','C46_GAN':'树46·GAN','C50_real':'树50·真实','C50_GAN':'树50·GAN','H_half':'固定组合'}
COLOR={'P_pool':'#0072B2','C46_real':'#777777','C46_GAN':'#B89C62','C50_real':'#8D63A6','C50_GAN':'#009E73','H_half':'#D55E00'}
CURVES=['P_pool','C50_GAN','H_half']
STYLE={'P_pool':'--','C50_GAN':'-.','H_half':'-'}
HASHES={}


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def track(p):
    p=Path(p).resolve();assert p.suffix in ['.py','.json','.csv','.md'] and p.name!='supplied_data.csv'
    assert p.is_relative_to(OUT) or p.is_relative_to(AUDIT) or p in [Path(__file__).resolve(),ROOT/'report_epl_mlp_20261017.py'],p
    h=sha(p);assert str(p) not in HASHES or HASHES[str(p)]==h,p
    HASHES[str(p)]=h;return p
def js(p):return json.loads(track(p).read_text(encoding='utf-8-sig'))
def csv(p):return pd.read_csv(track(p),float_precision='round_trip')
def save(name,t):t.to_csv(REPORT/name,index=False,encoding='utf-8-sig')
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def fmt(v,n=2):return '—' if pd.isna(v) else f'{float(v):.{n}f}'
def truth(v):return str(v).lower()=='true'
def off(v):return '漏报' if pd.isna(v) else '0' if v==0 else f'{int(v):+d}'


def load():
    audit=js(AUDIT/'audit_receipt.json');done=js(OUT/'run_complete.json')
    assert audit['verified'] and done['completed'] and done['actual_new_predictor_fits']==18
    assert audit['new_GAN_fits']==audit['audit_fits']==audit['audit_optimizer_steps']==0
    decision=js(OUT/'screening_decision.json');js(OUT/'protocol_before_training.json')
    js(OUT/'preparatory_metadata_scope_incident.json')
    t=csv(OUT/'validation_metrics.csv');ev=csv(OUT/'event_metrics.csv');frames={}
    assert len(t)==18 and len(ev)==216 and not t.duplicated(['seed','arm']).any()
    for i,row in t.iterrows():
        f=csv(row.prediction_path);assert f.date.iloc[0]=='2021-03-01' and f.date.iloc[-1]=='2022-02-28' and len(f)==365
        y,lag,p=[f[k].to_numpy() for k in ['observed_pm25','observed_lag1','predicted_pm25']]
        err=p-y;groups={'high_rise':(y>75)&(y>lag),'high_fall':(y>75)&(y<=lag),'transition_down':(lag>75)&(y<=75)}
        for label,mask in groups.items():
            t.loc[i,'n_'+label]=int(mask.sum());t.loc[i,'rmse_'+label]=np.sqrt(np.mean(err[mask]**2)) if mask.any() else np.nan
            t.loc[i,'bias_'+label]=np.mean(err[mask]) if mask.any() else np.nan
        ee=ev[ev.seed.eq(row.seed)&ev.arm.eq(row.arm)]
        highest=ee.sort_values(['observed_peak','event_id'],ascending=[False,True]).iloc[0]
        t.loc[i,'highest_event_predicted_peak_date']=highest.predicted_peak_date if truth(highest.matched) else ''
        t.loc[i,'highest_event_predicted_peak']=highest.predicted_peak if truth(highest.matched) else np.nan
        f['date']=pd.to_datetime(f.date);frames[(int(row.seed),row.arm)]=f
    return t,ev,frames,done,decision,audit


def figures(t,ev,frames):
    design.style();folder=REPORT/'figures';folder.mkdir();paths=[]
    observed=ev[ev.seed.eq(42)&ev.arm.eq('P_pool')].sort_values('observed_peak',ascending=False)
    peaks=sorted(pd.to_datetime(observed.head(2).observed_peak_date).tolist())
    event_max=200.
    for frame in frames.values():
        for date in peaks:
            mask=frame.date.between(date-pd.Timedelta(days=4),date+pd.Timedelta(days=4))
            event_max=max(event_max,float(frame.predicted_pm25[mask].max())*1.05,float(frame.observed_pm25[mask].max())*1.05)
    event_max=np.ceil(event_max/50)*50
    handles=[Line2D([],[],color='black',lw=1.2,label='观测')]+[Line2D([],[],color=COLOR[a],ls=STYLE[a],label=LABEL[a]) for a in CURVES]
    fig,axs=plt.subplots(2,3,figsize=(8.5,5.0),sharey=True)
    fig.subplots_adjust(left=.075,right=.985,bottom=.12,top=.90,wspace=.2,hspace=.44)
    for r,date in enumerate(peaks):
        for c,seed in enumerate(SEEDS):
            ax=axs[r,c];design.axes_style(ax)
            f=frames[(seed,'P_pool')];mask=f.date.between(date-pd.Timedelta(days=4),date+pd.Timedelta(days=4))
            ax.plot(f.date[mask],f.observed_pm25[mask],'-o',color='black',lw=1.2,ms=2)
            for a in CURVES:
                q=frames[(seed,a)];ax.plot(q.date[mask],q.predicted_pm25[mask],ls=STYLE[a],color=COLOR[a],lw=1.,marker='o',ms=1.8)
            ax.axvline(date,color='#BBBBBB',ls=':',lw=.6);ax.set_ylim(0,event_max)
            ee=ev[ev.seed.eq(seed)&ev.arm.eq('H_half')&ev.observed_peak_date.eq(date.strftime('%Y-%m-%d'))].iloc[0]
            ax.text(.04,.95,'组合峰日偏差：'+off(ee.peak_offset_days)+'天',transform=ax.transAxes,va='top',fontproperties=design.cjk(7))
            ax.set_title(f'({chr(97+r*3+c)}) seed {seed} · {date:%m-%d}',loc='left')
            ax.xaxis.set_major_locator(mdates.DayLocator(interval=2));ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
            ax.set_xlabel(f'{date.year}年',fontproperties=design.cjk(7.5))
            if c==0:ax.set_ylabel('PM₂.₅ / (μg·m⁻³)',fontproperties=design.cjk(8))
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.53,.985),ncol=4,prop=design.cjk(7.5))
    fig.text(.53,.025,'两个最高真实过程，全部三个seed；树固定1200轮，组合比例固定1∶1。',ha='center',fontproperties=design.cjk(7))
    paths+=design.save_figure(fig,folder,'Fig01_最强两个过程_全部三个种子')

    fig,axs=plt.subplots(3,1,figsize=(8.5,5.0),sharex=True,sharey=True)
    fig.subplots_adjust(left=.075,right=.985,bottom=.115,top=.90,hspace=.35)
    ymax=max(200,max(frames[(s,a)].predicted_pm25.max() for s in SEEDS for a in CURVES)*1.05)
    for ax,seed in zip(axs,SEEDS):
        design.axes_style(ax);f=frames[(seed,'P_pool')]
        ax.plot(f.date,f.observed_pm25,color='black',lw=.8)
        for a in CURVES:
            q=frames[(seed,a)];ax.plot(q.date,q.predicted_pm25,color=COLOR[a],ls=STYLE[a],lw=.65,alpha=.9)
        ax.set_ylim(0,ymax);ax.axhline(75,color='#BBBBBB',ls=':',lw=.5);ax.set_title(f'seed {seed}',loc='left');ax.set_ylabel('μg·m⁻³')
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2));ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.53,.985),ncol=4,prop=design.cjk(7.5))
    axs[-1].set_xlabel('日期',fontproperties=design.cjk(8));paths+=design.save_figure(fig,folder,'Fig02_完整365天真实与预测')

    fig,axs=plt.subplots(2,3,figsize=(8.5,5.1))
    fig.subplots_adjust(left=.075,right=.985,bottom=.16,top=.95,wspace=.32,hspace=.5)
    fields=[('rmse_all','整体RMSE / (μg·m⁻³)'),('rmse_high','高值日RMSE / (μg·m⁻³)'),('rmse_clean','普通日RMSE / (μg·m⁻³)'),
        ('weighted_timing_cost','含漏报峰时 / 天'),('n_missed_events','漏报过程 / 12'),('n_false_predicted_events','误报过程')]
    short={'P_pool':'原模型','C46_real':'46真','C46_GAN':'46GAN','C50_real':'50真','C50_GAN':'50GAN','H_half':'组合'}
    for ax,(field,title),letter in zip(axs.flat,fields,'abcdef'):
        design.axes_style(ax)
        for i,a in enumerate(ARMS):
            values=t[t.arm.eq(a)].set_index('seed').loc[SEEDS,field].to_numpy(float)
            ax.scatter(i+np.array([-.1,0,.1]),values,s=14,color=COLOR[a],edgecolors='white',linewidths=.3,zorder=3)
            ax.plot([i-.2,i+.2],[values.mean()]*2,color=COLOR[a],lw=1.4)
        ax.set_xticks(range(6),[short[a] for a in ARMS],fontproperties=design.cjk(6.5),rotation=30);ax.set_xlim(-.5,5.5)
        ax.set_title(f'({letter}) {title}',loc='left',fontproperties=design.cjk(7.5))
    fig.text(.53,.025,'点为全部三个seed，横线为均值；“真”指仅真实样本，50维包含四个日历特征。',ha='center',fontproperties=design.cjk(7))
    paths+=design.save_figure(fig,folder,'Fig03_全部方案的完整三次结果')

    fig,axs=plt.subplots(3,1,figsize=(8.5,5.3));fig.subplots_adjust(left=.13,right=.985,bottom=.17,top=.94,hspace=.42)
    dates=ev[ev.seed.eq(42)&ev.arm.eq('P_pool')].sort_values('event_id').observed_peak_date.tolist()
    for ax,seed in zip(axs,SEEDS):
        matrix=[]
        for a in ARMS:
            ee=ev[ev.seed.eq(seed)&ev.arm.eq(a)].sort_values('event_id')
            matrix.append([float(v) if truth(m) else np.nan for v,m in zip(ee.peak_offset_days,ee.matched)])
        matrix=np.asarray(matrix);cm=plt.get_cmap('RdBu_r').copy();cm.set_bad('#DDDDDD')
        ax.imshow(matrix,cmap=cm,vmin=-3,vmax=3,aspect='auto')
        for i in range(6):
            for j in range(12):ax.text(j,i,'漏' if np.isnan(matrix[i,j]) else off(matrix[i,j]),ha='center',va='center',fontproperties=design.cjk(6.5),
                color='white' if np.isfinite(matrix[i,j]) and abs(matrix[i,j])>=2.5 else 'black')
        ax.set_yticks(range(6),[LABEL[a] for a in ARMS],fontproperties=design.cjk(6.8));ax.set_xticks(range(12),[d[5:] for d in dates],fontsize=7)
        ax.set_title(f'seed {seed}',loc='left');ax.tick_params(length=0)
    fig.text(.55,.055,'真实峰日（月-日）；负值提前、正值滞后；灰色为漏报。色阶在±3天处饱和，格内为实际天数。',ha='center',fontproperties=design.cjk(6.8))
    paths+=design.save_figure(fig,folder,'Fig04_全部12个过程峰日偏差')
    return paths


def main():
    assert not REPORT.exists(),'No overwrite of a delivered report.'
    t,ev,frames,done,decision,audit=load();track(__file__);track(ROOT/'report_epl_mlp_20261017.py')
    REPORT.mkdir();save('all_results.csv',t);save('all_events.csv',ev)
    extra=track(OUT/'附加过程信息可行性.md')
    (REPORT/'附加过程信息可行性.md').write_text(extra.read_text(encoding='utf-8'),encoding='utf-8')
    oof=csv(OUT/'training_OOF_metrics.csv')
    for i,row in oof.iterrows():
        f=csv(row.prediction_path);assert f.date.max()<='2021-02-21'
        oof.loc[i,'persistence_rmse']=float(np.sqrt(np.mean((f.observed_pm25-f.observed_lag1)**2)))
        oof.loc[i,'direction_accuracy']=float(np.mean((f.predicted_pm25>f.observed_lag1)==(f.observed_pm25>f.observed_lag1)))
    save('training_OOF_metrics.csv',oof)
    save('training_OOF_events.csv',csv(OUT/'training_OOF_events.csv'))
    neighbour=csv(OUT/'training_only_neighbour_summary.csv');save('training_only_neighbour_summary.csv',neighbour)
    augmentation=csv(OUT/'training_augmentation_support.csv');save('training_augmentation_support.csv',augmentation)
    js(OUT/'training_augmentation_support_receipt.json')
    save('independent_daily_detection.csv',csv(AUDIT/'independent_daily_detection.csv'))
    fields=['rmse_all','rmse_high','rmse_clean','bias_high','weighted_timing_cost','matched_peak_time_mae','n_missed_events','n_false_predicted_events',
        'event_peak_amplitude_rmse','peak_prediction','rmse_high_rise','rmse_high_fall','rmse_transition_down']
    means=[]
    for arm in ARMS:
        q=t[t.arm.eq(arm)]
        for field in fields:
            complete=len(q)==3 and set(q.seed)==set(SEEDS) and q[field].notna().all()
            means.append(dict(arm=arm,metric=field,complete_three_seeds=complete,mean=q[field].mean() if complete else np.nan,sd=q[field].std() if complete else np.nan))
    means=pd.DataFrame(means);save('complete_three_seed_means.csv',means)
    cols=['seed','arm','policy','highest_event_predicted_peak_date','highest_event_offset_days','highest_event_predicted_peak',
        'peak_date','peak_observed','peak_prediction','maximum_prediction_date','maximum_prediction','global_peak_date_offset_days']
    save('highest_peak_all_seeds.csv',t[cols]);paths=figures(t,ev,frames)
    def mean(arm,k):return means[means.arm.eq(arm)&means.metric.eq(k)].iloc[0]['mean']
    lines=['# 强表格模型与固定组合实验','',
        '**固定组合达到本轮全部修复判据，但仍需独立评价；不自动替换。**' if decision['solved_all_three'] else '**固定组合未达到本轮全部峰时修复判据，不替换原模型。**','',
        '本轮完成18次拟合：训练段逐年回测6次，完整训练段12次；0次新GAN训练，组合不新增拟合。所有树固定1200轮，未向fit传验证集，不用验证年选择树数量、深度、组合权重或有利seed。','',
        '## 为什么换路线','',
        '上一轮只改变历史组织仍未稳定改善转折。本轮先在训练段检查相似状态的涨跌歧义，再建立成熟的表格模型强对照，检验现有特征能否被另一类函数更有效地利用。训练段近邻几何中，57个明显高值上涨端点的历史相似样本平均约41%为反向变化；这只是既定46维距离下的描述，不证明数据原则上不可预测。尺度来自原完整训练段，不能把该描述称为在线预测成绩。','',
        '[NeurIPS 2022的跨数据集基准](https://proceedings.neurips.cc/paper_files/paper/2022/hash/0378c7692da36807bdec87ab043cdadc-Abstract-Datasets_and_Benchmarks.html)支持在中等规模表格数据上认真建立树模型对照。它不是PM污染过程研究，也不能保证对本数据更优；本轮18次拟合用于实际检验。','',
        'CatBoost是已有方法。[原论文](https://proceedings.neurips.cc/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html)的prediction shift指训练与推理的统计偏移，不是污染峰晚一天。Ordered也不等于自动修正峰日。使用的1.2.10、固定参数和输入均已保存。','',
        '四个树方案构成2×2：原46维/增加年周期和星期周期四维日历，以及仅真实/加入既有物化GAN。日历不含年份编号、特定峰日或目标统计。主方案为原神经网络与50维GAN树预测各占一半；等权组合是[已有方法](https://otexts.com/fpp3/practical.html#forecast-combinations)，不是本轮创新。','',
        '原池化网络还使用环境历史统计；树46/50未输入该完整附加分支，因此这不是同容量、完全同信息的算法消融。组合保留原模型信息。原网络此前按内部验证整体RMSE选轮次，本轮树为固定1200轮，两者政策不同。','',
        '## 训练段逐年回测','',
        '每折只用该验证期以前且留7天空档的真实数据，seed42。没有把完整训练段拟合的GAN或神经网络放入这些折；因此不存在借用未来折标签训练生成器的混用。这六次结果仅作可行性诊断，没有据此选方案、调参或改变正式矩阵。','',
        '|年度|方案|整体RMSE|高值RMSE|持久性RMSE|','|---|---|---:|---:|---:|']
    for row in oof.itertuples():lines.append(f'|{row.fold}|{LABEL[row.arm]}|{fmt(row.rmse_all)}|{fmt(row.rmse_high)}|{fmt(row.persistence_rmse)}|')
    lines+=['','## 内部验证：完整三个seed','',
        '统一为2021-03-01至2022-02-28的365天，39个高值日、12个真实高值过程。浓度误差单位μg·m⁻³。只有三个seed全部存在才计算均值。','',
        '|方案|整体RMSE|高值RMSE|普通日RMSE|含漏报峰时/天|匹配MAE/天|漏报/12|误报过程|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        ff=['rmse_all','rmse_high','rmse_clean','weighted_timing_cost','matched_peak_time_mae','n_missed_events','n_false_predicted_events']
        lines.append('|'+LABEL[arm]+'|'+'|'.join(fmt(mean(arm,k)) for k in ff)+'|')
    lines+=['',f"固定组合的整体RMSE由{mean('P_pool','rmse_all'):.2f}降到{mean('H_half','rmse_all'):.2f}，高值RMSE由{mean('P_pool','rmse_high'):.2f}降到{mean('H_half','rmse_high'):.2f}；含漏报峰时却由{mean('P_pool','weighted_timing_cost'):.2f}升到{mean('H_half','weighted_timing_cost'):.2f}天。真实最高峰日的三seed平均预测由{mean('P_pool','peak_prediction'):.2f}降到{mean('H_half','peak_prediction'):.2f}，真实值168.10，峰顶低估加重。因此平均误差改善不能解释为峰顶修复。",'',
        f"树50的真实数据对照与GAN方案，整体RMSE分别为{mean('C50_real','rmse_all'):.2f}和{mean('C50_GAN','rmse_all'):.2f}，高值分别为{mean('C50_real','rmse_high'):.2f}和{mean('C50_GAN','rmse_high'):.2f}。当前样本池、权重与固定树配置没有显示均值上的GAN收益；这不能单独检验物化约束本身，因为本轮没有另训无物化约束GAN。"]
    lines+=['',f"固定主方案在全部三个seed同时满足浓度、峰时、漏报与误报改善条件：{'是' if decision['improved_all_three'] else '否'}；全部峰时解决判据：{'是' if decision['solved_all_three'] else '否'}。",'',
        '不能因为其他单个树方案或seed好看，就把它事后改称主方案。全部对照和失败结果保留，后续若研究另一方案须重新说明假设。','',
        '## 最高真实过程：日期与幅度','',
        '真实最高峰为2021-12-08、168.10。事件预测峰、真实峰日预测和全年最大预测分开列出。','',
        '|seed|方案|事件预测峰日|偏差/天|事件峰值|真实峰日预测|全年最大预测日期|全年最大预测值|','|---:|---|---|---:|---:|---:|---|---:|']
    for seed in SEEDS:
        for arm in ARMS:
            row=t[t.seed.eq(seed)&t.arm.eq(arm)].iloc[0]
            lines.append(f'|{seed}|{LABEL[arm]}|{row.highest_event_predicted_peak_date or "漏报"}|{off(row.highest_event_offset_days)}|{fmt(row.highest_event_predicted_peak)}|{fmt(row.peak_prediction)}|{row.maximum_prediction_date}|{fmt(row.maximum_prediction)}|')
    lines+=['','## 物化约束与数据边界','',
        '保留每seed109条既有经季节、历史与物化资格核验的GAN端点，真实权重1、合成权重0.10；日历按真实来源日期附加，不生成伪时序。RI=NO₂+MDA8仍是代理，不是化学守恒；本轮没有证明新的物理规律。此为交底书生成流程基础上的下游预测器扩展，不称完整专利方法复现。','',
        '训练段真实PM范围上界265.70，>150的真实端点有36个；各seed的GAN端点中有31、35、31个>150。高浓度范围已有覆盖，但合成的是端点而非新增的真实过程。109条合成点总权重质量为10.9，高值点的权重质量为6.2、6.6、6.4；这些数不能解释为独立样本数或独立污染事件数。完整支持统计见training_augmentation_support.csv。','',
        '模型训练截止2021-02-21，7天空档，内部评价数值截至2022-02-28。没有外层评价，没有未来真实值/环境进入推理，没有事后平移曲线。当前环境已知，任务仍是同日估计，不能称提前一天预报。验证年份已多次使用，不能把本轮称为盲预注册或独立泛化证据。','',
        '前期检查历史方法时，两个既有诊断摘要意外显示了后期数值示例；未载入后期原始行，未用于本轮模型、近邻诊断、参数、组合权重或方法选择。已单独记录preparatory_metadata_scope_incident.json，不能声称整个会话从未接触后期元数据。随后数值工作只读明确封顶的缓存数组。上游CTGAN插补独立性和小时聚合口径仍未得到原始处理记录认证。','',
        '独立核验按保存JSON逐树复算所有18个模型，独立核对输入、时间折、日历、合成来源、等权组合及全部事件指标；核验0次拟合。它不重演CatBoost贪心建树决策，不宣称从头重训复现。四组600dpi PNG和SVG保留全部三个seed及全部12个事件。']
    lines+=['','附加过程信息可行性.md记录CAMS历史预报的目录与接入限制，仅为后续可检验的数据路线，尚未取得数据，未用于本轮模型。']
    (REPORT/'本轮结论.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    for p,h in HASHES.items():assert sha(p)==h,p
    dump(REPORT/'report_input_hashes.json',HASHES)
    outputs={str(p.resolve()):sha(p) for p in REPORT.rglob('*') if p.is_file()}
    receipt=dict(verified=True,time=datetime.now(timezone(timedelta(hours=8))).isoformat(),new_predictor_fits=18,new_GAN_fits=0,
        report_fits=0,report_optimizer_steps=0,evaluation_rows=len(t),event_rows=len(ev),numeric_cap='2022-02-28',no_outer_evaluation=True,
        metadata_scope_incident_documented=True,primary_solved=decision['solved_all_three'],adopted=False,
        reporter_sha256=sha(__file__),figures=paths,outputs=outputs)
    dump(REPORT/'report_integrity.json',receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k not in ['figures','outputs']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
