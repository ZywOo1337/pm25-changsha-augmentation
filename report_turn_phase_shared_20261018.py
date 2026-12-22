"""Build figures from audited, capped saved results; never fits or loads models."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import hashlib
import json
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
import report_epl_mlp_20261017 as design

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/turn_phase_shared_20261018'
AUDIT=ROOT/'diagnostics/turn_phase_shared_review_20261018'
REPORT=OUT/'report'
SEEDS=[42,2026,3407]
ARMS=['T0_point','T_phase']
LABEL={'T0_point':'原模型','T_phase':'转折辅助'}
COLORS={'T0_point':'#0072B2','T_phase':'#D55E00'}
HASHES={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def track(p):
    p=Path(p).resolve();assert p.suffix in ['.json','.csv','.md','.py'] and p.name!='supplied_data.csv'
    h=sha(p);assert str(p) not in HASHES or HASHES[str(p)]==h,p
    HASHES[str(p)]=h;return p
def read(p):return json.loads(track(p).read_text(encoding='utf-8-sig'))
def csv(p):return pd.read_csv(track(p),float_precision='round_trip')
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def save(n,t):t.to_csv(REPORT/n,index=False,encoding='utf-8-sig')
def fmt(v):return '—' if pd.isna(v) else f'{float(v):.2f}'
def off(v):return '漏报' if pd.isna(v) else f'{int(v):+d}' if v else '0'
def true(v):return str(v).lower()=='true'

def figures(t,ev,frames,feasibility):
    design.style();folder=REPORT/'figures';folder.mkdir();paths=[]
    handles=[Line2D([],[],color='black',lw=1.2,label='观测')]+[Line2D([],[],color=COLORS[a],ls='--' if a=='T0_point' else '-',label=LABEL[a]) for a in ARMS]
    e0=ev[ev.seed.eq(42)&ev.arm.eq('T0_point')&ev.policy.eq('rmse_selected')]
    peaks=sorted(pd.to_datetime(e0.sort_values('observed_peak',ascending=False).head(2).observed_peak_date))
    fig,axs=plt.subplots(2,3,figsize=(8.5,4.9),sharey=True)
    fig.subplots_adjust(left=.078,right=.985,bottom=.13,top=.89,wspace=.22,hspace=.45)
    for r,date in enumerate(peaks):
        for c,seed in enumerate(SEEDS):
            ax=axs[r,c];design.axes_style(ax);f=frames[(seed,'T0_point','rmse_selected')]
            mask=f.date.between(date-pd.Timedelta(days=4),date+pd.Timedelta(days=4))
            ax.plot(f.date[mask],f.observed_pm25[mask],'-o',color='black',lw=1.2,ms=2.4)
            for a in ARMS:
                q=frames[(seed,a,'rmse_selected')];ax.plot(q.date[mask],q.predicted_pm25[mask],color=COLORS[a],ls='--' if a=='T0_point' else '-',marker='o',ms=1.9,lw=1.)
            ee=ev[ev.seed.eq(seed)&ev.arm.eq('T_phase')&ev.policy.eq('rmse_selected')&ev.observed_peak_date.eq(date.strftime('%Y-%m-%d'))].iloc[0]
            ax.text(.04,.95,'新模型峰日：'+off(ee.peak_offset_days)+'天',transform=ax.transAxes,va='top',fontproperties=design.cjk(7))
            ax.axvline(date,color='#BBBBBB',ls=':',lw=.7);ax.set_ylim(0,200);ax.set_title(f'({chr(97+r*3+c)}) seed {seed} · {date:%m-%d}',loc='left')
            ax.xaxis.set_major_locator(mdates.DayLocator(interval=2));ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
            ax.set_xlabel('2021年',fontproperties=design.cjk(7.5))
            if c==0:ax.set_ylabel('PM₂.₅ / (μg·m⁻³)',fontproperties=design.cjk(8))
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.53,.985),ncol=3,prop=design.cjk(8))
    fig.text(.53,.025,'按观测选取最高两个过程，完整三个seed；沿用整体RMSE选轮次。',ha='center',fontproperties=design.cjk(7))
    paths+=design.save_figure(fig,folder,'Fig01_最高两个过程_全部三个种子')

    fig,axs=plt.subplots(3,1,figsize=(8.5,4.9),sharex=True,sharey=True)
    fig.subplots_adjust(left=.078,right=.985,bottom=.12,top=.90,hspace=.32)
    for ax,seed in zip(axs,SEEDS):
        design.axes_style(ax);f=frames[(seed,'T0_point','rmse_selected')]
        ax.plot(f.date,f.observed_pm25,color='black',lw=.8)
        for a in ARMS:
            q=frames[(seed,a,'rmse_selected')];ax.plot(q.date,q.predicted_pm25,color=COLORS[a],lw=.65,ls='--' if a=='T0_point' else '-')
        ax.axhline(75,color='#AAAAAA',ls=':',lw=.5);ax.set_ylim(0,200);ax.set_ylabel('μg·m⁻³');ax.set_title(f'seed {seed}',loc='left')
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2));ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.53,.985),ncol=3,prop=design.cjk(8))
    axs[-1].set_xlabel('日期',fontproperties=design.cjk(8));paths+=design.save_figure(fig,folder,'Fig02_全年真实与预测')

    fig,axs=plt.subplots(2,3,figsize=(8.5,4.7));fig.subplots_adjust(left=.08,right=.985,bottom=.13,top=.94,wspace=.38,hspace=.46)
    fields=[('rmse_all','整体RMSE / (μg·m⁻³)'),('rmse_high','高值日RMSE / (μg·m⁻³)'),('rmse_clean','普通日RMSE / (μg·m⁻³)'),
            ('weighted_timing_cost','含漏报峰时 / 天'),('n_missed_events','漏报过程 / 12'),('n_false_predicted_events','误报过程')]
    tt=t[t.policy.eq('rmse_selected')]
    for ax,(field,title),letter in zip(axs.flat,fields,'abcdef'):
        design.axes_style(ax)
        values=[]
        for a in ARMS:values.append(tt[tt.arm.eq(a)].set_index('seed').loc[SEEDS,field].to_numpy())
        for i,seed in enumerate(SEEDS):ax.plot([0+[-.08,0,.08][i],1+[-.08,0,.08][i]],[values[0][i],values[1][i]],color='#CCCCCC',lw=.6,zorder=1)
        for i,a in enumerate(ARMS):
            ax.scatter(i+np.array([-.08,0,.08]),values[i],color=COLORS[a],s=14,zorder=3)
            ax.plot([i-.17,i+.17],[values[i].mean()]*2,color=COLORS[a],lw=1.5)
        ax.set_xlim(-.4,1.4);ax.set_xticks([0,1],[LABEL[a] for a in ARMS],fontproperties=design.cjk(7.5))
        ax.set_title(f'({letter}) {title}',loc='left',fontproperties=design.cjk(7.5))
    fig.text(.53,.025,'点为全部三个seed，细线连接同一seed；短横线为三次均值。',ha='center',fontproperties=design.cjk(7))
    paths+=design.save_figure(fig,folder,'Fig03_浓度误差与峰时完整结果')

    fig,axs=plt.subplots(3,1,figsize=(8.5,3.8));fig.subplots_adjust(left=.12,right=.985,bottom=.2,top=.91,hspace=.65)
    dates=e0.sort_values('event_id').observed_peak_date.tolist()
    for ax,seed in zip(axs,SEEDS):
        matrix=[]
        for a in ARMS:
            ee=ev[ev.seed.eq(seed)&ev.arm.eq(a)&ev.policy.eq('rmse_selected')].sort_values('event_id')
            matrix.append([float(v) if true(m) else np.nan for v,m in zip(ee.peak_offset_days,ee.matched)])
        matrix=np.asarray(matrix);cm=plt.get_cmap('RdBu_r').copy();cm.set_bad('#DDDDDD')
        ax.imshow(matrix,cmap=cm,vmin=-3,vmax=3,aspect='auto')
        for i in range(2):
            for j in range(12):ax.text(j,i,off(matrix[i,j]),ha='center',va='center',fontproperties=design.cjk(7),color='white' if np.isfinite(matrix[i,j]) and abs(matrix[i,j])>=2.5 else 'black')
        ax.set_yticks([0,1],[LABEL[a] for a in ARMS],fontproperties=design.cjk(7));ax.set_xticks(range(12),[d[5:] for d in dates],fontsize=7)
        ax.tick_params(length=0);ax.set_title(f'seed {seed}',loc='left')
    fig.text(.55,.055,'真实峰日（月-日）；负值提前、正值滞后；灰色为漏报。色阶±3天饱和，文字为实际偏差。',ha='center',fontproperties=design.cjk(7))
    paths+=design.save_figure(fig,folder,'Fig04_全部12个过程峰日偏差')

    fig,axs=plt.subplots(1,2,figsize=(6.7,2.8),sharey=True);fig.subplots_adjust(left=.10,right=.98,bottom=.24,top=.87,wspace=.30)
    for ax,sub,title in zip(axs,['all_days','true_high_days'],['全部日','高值日内部']):
        design.axes_style(ax)
        for i,arm in enumerate(['PM6','Full50']):
            q=feasibility[feasibility.arm.eq(arm)&feasibility.subgroup.eq(sub)].set_index('fold').loc[[2018,2019,2020]]
            ax.plot(np.arange(3)+(i-.5)*.10,q.peak_ROC_AUC,'o-',ms=3,lw=.8,color=['#0072B2','#D55E00'][i],label=['仅历史PM','原特征＋日历'][i])
        ax.axhline(.5,color='#888888',lw=.6,ls=':');ax.set_ylim(.25,.85);ax.set_xticks(range(3),['2018','2019','2020']);ax.set_xlabel('训练段年度回测',fontproperties=design.cjk(8))
        ax.set_title(title,fontproperties=design.cjk(8))
    axs[0].set_ylabel('局部峰类 ROC-AUC',fontproperties=design.cjk(8));fig.legend(*axs[1].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.55,.005),ncol=2,prop=design.cjk(7))
    paths+=design.save_figure(fig,folder,'Fig05_训练段转折可辨识性')
    return paths

def main():
    assert not REPORT.exists(),'No overwrite'
    done=read(OUT/'run_complete.json');audit=read(AUDIT/'audit_receipt.json');decision=read(OUT/'screening_decision.json')
    assert done['completed'] and done['actual_new_predictor_fits']==6 and audit['verified']
    t=csv(OUT/'validation_metrics.csv');ev=csv(OUT/'event_metrics.csv');frames={}
    assert len(t[t.policy.eq('rmse_selected')])==6
    for row in t.itertuples():
        f=csv(row.prediction_path);assert len(f)==365 and f.date.iloc[0]=='2021-03-01' and f.date.iloc[-1]=='2022-02-28'
        f.date=pd.to_datetime(f.date);frames[(int(row.seed),row.arm,row.policy)]=f
    feasibility=csv(ROOT/'diagnostics/turn_phase_training_20261018/peak_probability_diagnostics.csv')
    REPORT.mkdir();save('all_results.csv',t);save('all_events.csv',ev);save('training_phase_probability_diagnostics.csv',feasibility)
    phase_receipt=read(OUT/'phase_diagnostics/completion_receipt.json')
    assert phase_receipt['completed']
    for p in (OUT/'phase_diagnostics').glob('*.csv'):save(p.name,csv(p))
    means=[]
    fields=['rmse_all','rmse_high','rmse_clean','weighted_timing_cost','matched_peak_time_mae','n_missed_events','n_false_predicted_events','event_peak_amplitude_rmse','peak_prediction']
    for policy in ['rmse_selected','timing_selected','fixed200']:
        for a in ARMS:
            q=t[t.arm.eq(a)&t.policy.eq(policy)]
            complete=len(q)==3 and set(q.seed)==set(SEEDS)
            for k in fields:means.append(dict(policy=policy,arm=a,metric=k,complete_three_seeds=complete,mean=q[k].mean() if complete else np.nan,sd=q[k].std() if complete else np.nan))
    means=pd.DataFrame(means);save('complete_three_seed_means.csv',means)
    highest=[]
    for row in t.itertuples():
        ee=ev[ev.seed.eq(row.seed)&ev.arm.eq(row.arm)&ev.policy.eq(row.policy)].sort_values(['observed_peak','event_id'],ascending=[False,True]).iloc[0]
        highest.append(dict(seed=row.seed,arm=row.arm,policy=row.policy,epoch=row.epoch,
           observed_peak_date=ee.observed_peak_date,observed_peak=ee.observed_peak,matched=ee.matched,
           event_predicted_peak_date=ee.predicted_peak_date,event_offset_days=ee.peak_offset_days,event_predicted_peak=ee.predicted_peak,
           prediction_on_true_peak=row.peak_prediction,annual_max_date=row.maximum_prediction_date,annual_max=row.maximum_prediction))
    highest=pd.DataFrame(highest);save('highest_peak_all_seeds_all_policies.csv',highest)
    paths=figures(t,ev,frames,feasibility)
    def mean(a,k,policy='rmse_selected'):return means[means.arm.eq(a)&means.metric.eq(k)&means.policy.eq(policy)].iloc[0]['mean']
    solved=decision['main']['solved_all_three'];improved=decision['main']['improved_all_three']
    lines=['# 转折辅助联合训练','',
      '**本轮没有达到全部三个seed的峰时修复判据，不替换原模型。**' if not solved else '**本轮达到预定内部峰时判据；仍需独立年份验证，不自动替换。**','',
      '本轮完成训练段可辨识性分类6次拟合、配对浓度网络6次拟合（3个seed×有无辅助任务），0次新GAN拟合。新增网络全部200轮、1800步；对照的完整200轮浓度预测与原P_pool核对一致。','',
      '## 这轮改了什么','',
      '保留原46维输入、全部历史PM及其梯度、原池化历史分支和绝对浓度回归头。在共享32维隐层增加5类辅助头：持续上涨、峰顶转折、持续下降、谷底转折、其他；以相邻两侧日变化严格超过±5构造训练标签。分类只影响训练梯度，不选择浓度分支，不把真实相位或未来值作为推理输入。','',
      '训练标签为2015-03-09至2021-02-20的2176个真实端点，最后使用的监督值为2021-02-21。5类计数309/310/204/317/1036。第一、最后端点无相位损失。每seed109条既有物化GAN端点仍只参加浓度点损失，权重0.10，不继承来源日期的未来阶段标签。','',
      '相位交叉熵使用训练类别计数平方根倒数权重。系数只在训练初始状态计算，使相位损失对共享隐层的梯度范数为真实浓度点损失的20%，随后固定；三个系数约0.00772/0.00899/0.00815。该比例不保证后续每步梯度仍为20%。原浓度损失、Adam和样本顺序不变。','',
      '## 为什么一般峰能辨认，高污染峰仍难','',
      '先只在训练年份进行2018/2019/2020三折、7天空档的固定分类回测，不用完整训练段GAN。原特征加日历的全日峰类AUC为0.712/0.749/0.747，高于仅历史PM的0.571/0.539/0.543；在真实高值日内部却仅0.566/0.451/0.494。说明一般局部转折有可学信号，而本配置对高值日内部峰顶的排序没有稳定增益。这不是数据不可预测的证明，也不能通过改硬分类阈值自动解决。','',
      '局部峰类要求两侧日变化超过5，与连续高值过程的最大值日期不是同一评价对象。全日AUC改善不等于事件峰时改善；真实高值分组仅用于事后诊断，不能用于部署门控。','',
      '## 内部验证：完整三次结果','',
      '2021-03-01至2022-02-28，共365天、39个>75的高值日、12个真实高值过程。下表为相同整体RMSE选轮次政策的三seed均值；浓度误差单位μg·m⁻³。','',
      '|方案|整体RMSE|高值RMSE|普通日RMSE|含漏报峰时/天|匹配MAE/天|漏报/12|误报过程|',
      '|---|---:|---:|---:|---:|---:|---:|---:|']
    for a in ARMS:lines.append('|'+LABEL[a]+'|'+'|'.join(fmt(mean(a,k)) for k in fields[:7])+'|')
    lines+=['',f"全部三个seed同时通过峰时、漏报、误报和浓度误差联合改善判据：{'是' if improved else '否'}；全部修复判据：{'是' if solved else '否'}。不因个别seed或均值改善而宣称峰时解决。",'',
      '## 最高真实过程','',
      '|seed|方案|事件预测峰日|偏差/天|事件峰值|真实峰日预测|全年最大预测日期|全年最大预测值|',
      '|---:|---|---|---:|---:|---:|---|---:|']
    for row in highest[highest.policy.eq('rmse_selected')].itertuples():
        lines.append(f'|{row.seed}|{LABEL[row.arm]}|{row.event_predicted_peak_date}|{off(row.event_offset_days)}|{fmt(row.event_predicted_peak)}|{fmt(row.prediction_on_true_peak)}|{row.annual_max_date}|{fmt(row.annual_max)}|')
    lines+=['',
      '全部轮次轨迹、三种选轮次政策、缺少资格的结果和12个过程已保留；timing_selected不合格不以其他轮次替代。完整结果见all_results.csv、all_events.csv及highest_peak_all_seeds_all_policies.csv。phase_diagnostics保存分类任务的训练/验证差距和峰前后概率；分类头变好仍须以浓度峰时验收。','',
      '## 与文献、交底书的关系','',
      '[Yao等的CaReTS稿件](https://arxiv.org/html/2511.09789v3)联合趋势分类与回归，但其方向是未来值相对最后观测的涨跌，并非相邻两侧峰顶；其公开匿名代码当前过期，不能称复现作者实现。[多任务峰谷研究](https://link.springer.com/chapter/10.1007/978-3-030-38961-1_22)已有局部转折思路，但目前仅核实出版社摘要，不能照称完整复现。多任务和转折监督本身不作为创新点，本轮是针对现有问题的可检验适配。','',
      '保留交底书路线中既有GAN的DI/RI物化软约束及来源核验；本轮没有新训GAN，也没有新增严格化学动力学方程。RI=NO₂+MDA8为代理，MDA8与日均O₃统计口径不同，不是化学守恒。当前工作是该生成路线上的下游预测扩展，不称完整专利复现。','',
      '## 数据边界与核验','',
      '训练截止2021-02-21，7天空档，数值评价止于2022-02-28，无外层评价。推理使用当天环境和截至前一天的PM，是同日估计，不能称提前一天预报；训练t+1只作合法监督。未平移预测曲线。此内部验证年份已被反复使用，结果属于探索，不能称盲预注册或独立泛化证据。上游CTGAN插补独立性及小时聚合口径仍待原始记录认证。之前会话的后期摘要意外读取已在上一轮单独留档，本轮不再读取该类混合日期摘要。','',
      '独立NumPy核验覆盖新相位头的全部参数梯度、每个模型首两步Adam状态、全部200轮指标与选轮次、保存检查点前向输出和概率、事件匹配及历史文件哈希。审计没有新增拟合。训练前修复的检查图复用及完成回执文件名问题已记录，不影响方法、协议或实际拟合。','']
    (REPORT/'本轮结论.md').write_text('\n'.join(lines),encoding='utf-8')
    # Only the style functions are imported; no historical reporting main is run.
    track(__file__);track(ROOT/'report_epl_mlp_20261017.py')
    for p,h in HASHES.items():assert sha(p)==h,p
    dump(REPORT/'report_source_hashes.json',HASHES)
    dump(REPORT/'figure_manifest.json',dict(paths=paths,png_dpi=600,all_three_seeds=True,complete365days=True,all12events=True,
       policy='rmse_selected',figures_generated_from_saved_audited_predictions=True))
    dump(REPORT/'report_receipt.json',dict(completed=True,time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
       new_fits=0,model_loads=0,source_files=len(HASHES),figures=len(paths)//2,solved=solved))
    print(json.dumps(dict(completed=True,figures=len(paths)//2,solved=solved,report=str(REPORT)),ensure_ascii=False))
if __name__=='__main__':main()
