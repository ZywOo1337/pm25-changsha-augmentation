"""Outcome-only report; no model, optimizer, raw data or array reads."""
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
OUT=ROOT/'outputs/synchronous_state_20261018'
OLD=ROOT/'outputs/sequence_context_20261018'
AUDIT=ROOT/'diagnostics/synchronous_state_review_20261018'
REPORT=OUT/'report_final'
SEEDS=[42,2026,3407]
ARMS=['P_pool','O_order','S_pool','S_order']
CURVES=['P_pool','S_pool','S_order']
LABEL={'P_pool':'原池化','O_order':'原有序','S_pool':'同期池化','S_order':'同期有序'}
COLOR={'P_pool':'#0072B2','O_order':'#777777','S_pool':'#009E73','S_order':'#D55E00'}
STYLE={'P_pool':'--','O_order':':','S_pool':'-.','S_order':'-'}
POLICIES=['rmse_selected','timing_selected','fixed200']
METRICS=['rmse_all','rmse_high','rmse_clean','bias_high','rmse_high_rise','rmse_high_fall','rmse_transition_down',
    'weighted_timing_cost','matched_peak_time_mae','n_missed_events','n_false_predicted_events','event_peak_amplitude_rmse','peak_prediction']
HASHES={}


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def track(p):
    p=Path(p).resolve()
    assert p.suffix in ['.py','.json','.csv','.md'] and p.name!='supplied_data.csv',p
    h=sha(p);assert str(p) not in HASHES or HASHES[str(p)]==h,p
    HASHES[str(p)]=h;return p
def js(p):return json.loads(track(p).read_text(encoding='utf-8-sig'))
def csv(p):return pd.read_csv(track(p),float_precision='round_trip')
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def save(name,t):t.to_csv(REPORT/name,index=False,encoding='utf-8-sig')
def fmt(v,n=2):return '—' if pd.isna(v) else f'{float(v):.{n}f}'
def truth(v):return str(v).lower()=='true'
def off(v):return '漏报' if pd.isna(v) else '0' if v==0 else f'{int(v):+d}'


def load():
    done=js(OUT/'run_complete.json');audit=js(AUDIT/'audit_receipt.json')
    assert done['completed'] and audit['verified'] and done['actual_new_predictor_fits']==6
    assert done['new_GAN_fits']==audit['audit_fits']==audit['audit_optimizer_steps']==0
    recovery=js(OUT/'completion_log_recovery.json');assert recovery['recovered'] and recovery['new_model_fits']==0
    decision=js(OUT/'screening_decision.json');js(OUT/'protocol_before_training.json')
    t=pd.concat([csv(OUT/'cached_controls.csv'),csv(OUT/'validation_metrics.csv')],ignore_index=True)
    old=csv(OLD/'event_metrics.csv');old=old[old.arm.isin(['P_pool','O_order'])]
    ev=pd.concat([old,csv(OUT/'event_metrics.csv')],ignore_index=True)
    assert len(ev)==12*len(t) and not t.duplicated(['seed','arm','policy']).any()
    frames={}
    for i,row in t.iterrows():
        f=csv(row.prediction_path)
        assert len(f)==365 and f.date.iloc[0]=='2021-03-01' and f.date.iloc[-1]=='2022-02-28'
        p,y,lag=[f[k].to_numpy() for k in ['predicted_pm25','observed_pm25','observed_lag1']]
        assert np.isfinite(p).all() and (p>=0).all()
        err=p-y
        groups={'high_rise':(y>75)&(y>lag),'high_fall':(y>75)&(y<=lag),'transition_down':(lag>75)&(y<=75)}
        for k,mask in groups.items():
            t.loc[i,'n_'+k]=int(mask.sum());t.loc[i,'rmse_'+k]=float(np.sqrt(np.mean(err[mask]**2))) if mask.any() else np.nan
            t.loc[i,'bias_'+k]=float(np.mean(err[mask])) if mask.any() else np.nan
        ee=ev[ev.seed.eq(row.seed)&ev.arm.eq(row.arm)&ev.policy.eq(row.policy)]
        highest=ee.sort_values(['observed_peak','event_id'],ascending=[False,True]).iloc[0]
        t.loc[i,'highest_event_predicted_peak_date']=highest.predicted_peak_date if truth(highest.matched) else ''
        t.loc[i,'highest_event_predicted_peak']=highest.predicted_peak if truth(highest.matched) else np.nan
        f['date']=pd.to_datetime(f.date);frames[(int(row.seed),row.arm,row.policy)]=f
    return t,ev,frames,done,decision,audit


def figures(t,ev,frames):
    design.style();folder=REPORT/'figures';folder.mkdir();paths=[]
    sample=frames[(42,'P_pool','rmse_selected')]
    observed=ev[ev.seed.eq(42)&ev.arm.eq('P_pool')&ev.policy.eq('rmse_selected')].sort_values('observed_peak',ascending=False)
    peaks=sorted(pd.to_datetime(observed.head(2).observed_peak_date).tolist())
    handles=[Line2D([],[],color='black',lw=1.2,label='观测')]+[Line2D([],[],color=COLOR[a],ls=STYLE[a],label=LABEL[a]) for a in CURVES]
    fig,axs=plt.subplots(2,3,figsize=(8.5,5.0),sharey=True)
    fig.subplots_adjust(left=.075,right=.985,bottom=.12,top=.90,wspace=.20,hspace=.44)
    for r,date in enumerate(peaks):
        for c,seed in enumerate(SEEDS):
            ax=axs[r,c];design.axes_style(ax)
            f=frames[(seed,'P_pool','rmse_selected')];m=f.date.between(date-pd.Timedelta(days=4),date+pd.Timedelta(days=4))
            ax.plot(f.date[m],f.observed_pm25[m],'-o',color='black',lw=1.2,ms=2)
            for a in CURVES:
                q=frames[(seed,a,'rmse_selected')]
                ax.plot(q.date[m],q.predicted_pm25[m],ls=STYLE[a],color=COLOR[a],lw=1.,marker='o',ms=1.8)
            ax.axvline(date,color='#BBBBBB',ls=':',lw=.6);ax.set_ylim(0,200)
            ee=ev[ev.seed.eq(seed)&ev.arm.eq('S_order')&ev.policy.eq('rmse_selected')&ev.observed_peak_date.eq(date.strftime('%Y-%m-%d'))].iloc[0]
            ax.text(.04,.95,'同期有序偏差：'+off(ee.peak_offset_days)+'天',transform=ax.transAxes,va='top',fontproperties=design.cjk(7))
            ax.set_title(f'({chr(97+r*3+c)}) seed {seed} · {date:%m-%d}',loc='left')
            ax.xaxis.set_major_locator(mdates.DayLocator(interval=2));ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
            ax.set_xlabel(f'{date.year}年',fontproperties=design.cjk(7.5))
            if c==0:ax.set_ylabel('PM₂.₅ / (μg·m⁻³)',fontproperties=design.cjk(8))
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.53,.985),ncol=4,prop=design.cjk(7.5))
    fig.text(.53,.025,'两个最高真实过程；全部三个seed；统一按整体RMSE选轮次。',ha='center',fontproperties=design.cjk(7))
    paths+=design.save_figure(fig,folder,'Fig01_两个最强过程_三个种子')

    fig,axs=plt.subplots(3,1,figsize=(8.5,5.0),sharex=True,sharey=True)
    fig.subplots_adjust(left=.075,right=.985,bottom=.115,top=.90,hspace=.35)
    ymax=max(200,float(max(frames[(s,a,'rmse_selected')].predicted_pm25.max() for s in SEEDS for a in CURVES)*1.05))
    for ax,seed in zip(axs,SEEDS):
        design.axes_style(ax);f=frames[(seed,'P_pool','rmse_selected')]
        ax.plot(f.date,f.observed_pm25,color='black',lw=.8)
        for a in CURVES:
            q=frames[(seed,a,'rmse_selected')];ax.plot(q.date,q.predicted_pm25,color=COLOR[a],ls=STYLE[a],lw=.65,alpha=.9)
        ax.set_ylim(0,ymax);ax.axhline(75,color='#BBBBBB',ls=':',lw=.5)
        ax.set_title(f'seed {seed}',loc='left');ax.set_ylabel('μg·m⁻³')
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2));ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.53,.985),ncol=4,prop=design.cjk(7.5))
    axs[-1].set_xlabel('日期',fontproperties=design.cjk(8))
    paths+=design.save_figure(fig,folder,'Fig02_全年真实与预测')

    fig,axs=plt.subplots(2,3,figsize=(8.5,4.9))
    fig.subplots_adjust(left=.075,right=.985,bottom=.12,top=.95,wspace=.32,hspace=.4)
    fields=[('rmse_all','整体RMSE / (μg·m⁻³)'),('rmse_high','高值日RMSE / (μg·m⁻³)'),('rmse_clean','普通日RMSE / (μg·m⁻³)'),
            ('weighted_timing_cost','含漏报峰时 / 天'),('n_missed_events','漏报过程 / 12'),('n_false_predicted_events','误报过程')]
    selected=t[t.policy.eq('rmse_selected')]
    for ax,(field,title),letter in zip(axs.flat,fields,'abcdef'):
        design.axes_style(ax)
        for i,a in enumerate(ARMS):
            vals=selected[selected.arm.eq(a)].set_index('seed').loc[SEEDS,field].to_numpy(float)
            ax.scatter(i+np.array([-.10,0,.10]),vals,s=16,color=COLOR[a],edgecolors='white',linewidths=.3,zorder=3)
            ax.plot([i-.22,i+.22],[vals.mean()]*2,color=COLOR[a],lw=1.5)
        ax.set_xticks(range(4),[LABEL[a] for a in ARMS],fontproperties=design.cjk(7));ax.set_xlim(-.5,3.5)
        ax.set_title(f'({letter}) {title}',loc='left',fontproperties=design.cjk(7.5))
    fig.text(.53,.025,'点为三个seed，横线为均值；整体RMSE选轮次，不筛选有利seed。',ha='center',fontproperties=design.cjk(7))
    paths+=design.save_figure(fig,folder,'Fig03_完整三次结果')

    fig,axs=plt.subplots(3,1,figsize=(8.5,4.4))
    fig.subplots_adjust(left=.11,right=.985,bottom=.19,top=.94,hspace=.4)
    dates=ev[ev.seed.eq(42)&ev.arm.eq('P_pool')&ev.policy.eq('rmse_selected')].sort_values('event_id').observed_peak_date.tolist()
    for ax,seed in zip(axs,SEEDS):
        matrix=[]
        for a in ARMS:
            ee=ev[ev.seed.eq(seed)&ev.arm.eq(a)&ev.policy.eq('rmse_selected')].sort_values('event_id')
            matrix.append([float(v) if truth(m) else np.nan for v,m in zip(ee.peak_offset_days,ee.matched)])
        matrix=np.asarray(matrix);cm=plt.get_cmap('RdBu_r').copy();cm.set_bad('#DDDDDD')
        ax.imshow(matrix,cmap=cm,vmin=-3,vmax=3,aspect='auto')
        for i in range(4):
            for j in range(12):ax.text(j,i,'漏' if np.isnan(matrix[i,j]) else off(matrix[i,j]),ha='center',va='center',fontproperties=design.cjk(7),color='white' if np.isfinite(matrix[i,j]) and abs(matrix[i,j])>=2.5 else 'black')
        ax.set_yticks(range(4),[LABEL[a] for a in ARMS],fontproperties=design.cjk(7))
        ax.set_xticks(range(12),[d[5:] for d in dates],rotation=0,fontsize=7)
        ax.set_title(f'seed {seed}',loc='left');ax.tick_params(length=0)
    fig.text(.53,.055,'真实峰日（月-日）；负值提前、正值滞后；灰色为漏报。色阶在±3天处饱和，格内为实际天数。',ha='center',fontproperties=design.cjk(7))
    paths+=design.save_figure(fig,folder,'Fig04_全部12个过程峰日偏差')
    return paths


def main():
    assert not REPORT.exists(),'Do not overwrite a delivered report.'
    t,ev,frames,done,decision,audit=load()
    track(__file__);track(ROOT/'report_epl_mlp_20261017.py')
    REPORT.mkdir()
    save('all_results.csv',t);save('all_events.csv',ev)
    means=[];qualification=[]
    for policy in POLICIES:
        for arm in ARMS:
            q=t[t.arm.eq(arm)&t.policy.eq(policy)]
            for field in METRICS:
                complete=len(q)==3 and set(q.seed)==set(SEEDS) and q[field].notna().all()
                means.append(dict(arm=arm,policy=policy,metric=field,complete_three_seeds=complete,mean=q[field].mean() if complete else np.nan,sd=q[field].std() if complete else np.nan))
            for seed in SEEDS:
                z=q[q.seed.eq(seed)]
                qualification.append(dict(seed=seed,arm=arm,policy=policy,available=not z.empty,epoch=int(z.iloc[0].epoch) if not z.empty else np.nan))
    means=pd.DataFrame(means);save('complete_three_seed_means.csv',means);save('qualification.csv',pd.DataFrame(qualification))
    columns=['seed','arm','policy','epoch','highest_event_predicted_peak_date','highest_event_offset_days','highest_event_predicted_peak',
        'peak_date','peak_observed','peak_prediction','maximum_prediction_date','maximum_prediction','global_peak_date_offset_days']
    save('highest_peak_all_seeds_and_policies.csv',t[columns])
    for name in ['independent_daily_detection.csv','independent_merged_predicted_runs.csv']:
        save(name,csv(AUDIT/name))
    histories=[]
    for seed in SEEDS:
        for arm in ARMS:
            base=OLD if arm in ['P_pool','O_order'] else OUT
            h=csv(base/f'predictor/seed_{seed}/arm_{arm}/training_history.csv');h.insert(0,'arm',arm);h.insert(0,'seed',seed);histories.append(h)
    save('all_training_histories.csv',pd.concat(histories,ignore_index=True))
    paths=figures(t,ev,frames)
    def mean(arm,field):return means[(means.arm==arm)&(means.policy=='rmse_selected')&(means.metric==field)].iloc[0]['mean']
    lines=['# 同期历史状态实验','', '**本轮达到全部峰时修复判据。保留为候选，尚无独立外层结论。**' if decision['solved'] else '**本轮未达到全部峰时修复判据，不替换原池化参考模型。**', '',
        '完成6次新预测器训练（两方案×三个seed），0次新GAN训练。保留完整46维输入及PM梯度，不再采用上一轮的PM遮蔽与记忆梯度隔离。', '',
        '## 修改内容与对照', '',
        '把七步分支改为同日环境与PM配对的历史状态（t−7至t−1），当天环境与当天减昨日环境仍进入原端点预测头。同期池化和同期有序使用完全相同的数值、模型、初始化、训练顺序与MSE；两者只区别是否保留时间顺序。', '',
        '原分支的ENV(t−6至t)与PM(t−7至t−1)是合法的滞后表示，不是日期代码错误。新旧比较还改变了一天的历史环境覆盖以及合成历史的组织，不能把结果单独归因于“纠正错位”。过去已有HGB环境轨迹试验；本轮是当前同容量网络的历史状态组装对照，不声称提出新原理。', '',
        '原109条/seed经物化、季节及历史资格检查的GAN端点及0.10权重不变；新分支只复制真实来源的过去，不用合成当天环境替换昨日环境。合成点仍不等于完整生成过程。RI=NO₂+MDA8是代理，不是化学守恒。', '',
        '## 完整三个seed结果', '',
        '下表统一按内部验证整体RMSE最低轮次；均值仅在三个seed全部存在时计算，浓度单位μg·m⁻³。', '',
        '|方案|整体RMSE|高值RMSE|普通日RMSE|含漏报峰时/天|匹配峰时MAE/天|漏报/12|误报过程|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        fields=['rmse_all','rmse_high','rmse_clean','weighted_timing_cost','matched_peak_time_mae','n_missed_events','n_false_predicted_events']
        lines.append('|'+LABEL[arm]+'|'+'|'.join(fmt(mean(arm,k)) for k in fields)+'|')
    lines+=['',f"预设主方案同期有序相对同期池化，峰时优先选轮次的全部三seed改善判据：{'通过' if decision['primary']['improved_all_three'] else '未通过'}。相对原池化完整误差与峰时保护条件：{'通过' if decision['practical']['improved_all_three'] else '未通过'}。全部峰时解决判据：{'通过' if decision['solved'] else '未通过'}。", '',
        '峰时优先仍沿用原A误差与漏报/误报保护，合格轮次再按含漏报峰时排序。没有合格轮次时保留缺失，不回退、不只对幸存seed求均值。同期池化是同值主对照；不能因为其中某个seed或方案较好，事后把它改称主方案。', '',
        '## 最高真实过程与全年最大日期', '',
        '真实最高峰：2021-12-08，168.10。局部事件峰日与全年最大预测日期分别报告；真实峰日预测取固定日期，不在相邻日取高值替代。', '',
        '|seed|方案|事件预测峰日|偏差/天|事件峰值|真实峰日预测|全年最大预测日期|全年最大预测值|',
        '|---:|---|---|---:|---:|---:|---|---:|']
    for seed in SEEDS:
        for arm in ARMS:
            row=t[t.seed.eq(seed)&t.arm.eq(arm)&t.policy.eq('rmse_selected')].iloc[0]
            lines.append(f'|{seed}|{LABEL[arm]}|{row.highest_event_predicted_peak_date or "漏报"}|{off(row.highest_event_offset_days)}|{fmt(row.highest_event_predicted_peak)}|{fmt(row.peak_prediction)}|{row.maximum_prediction_date}|{fmt(row.maximum_prediction)}|')
    lines+=['', '## 阶段误差', '',
        '阶段只在评价时由真实当天值及真实昨日值分组，不作为推理路由。普通日、上涨、回落、转低的误差都保留。', '',
        '|方案|高值偏差|高值上涨RMSE|高值回落RMSE|转低RMSE|', '|---|---:|---:|---:|---:|']
    for arm in ARMS:lines.append('|'+LABEL[arm]+'|'+'|'.join(fmt(mean(arm,k)) for k in ['bias_high','rmse_high_rise','rmse_high_fall','rmse_transition_down'])+'|')
    lines+=['','## 结论范围与交付','',
        '这轮只检验历史状态的组装与顺序，不增加真实排放、上风向监测、气溶胶或小时垂直资料。即使某一指标改善，也不能据此证明缺失的快速过程已经被识别。', '',
        '训练截止2021-02-21，保留7天空档，内部验证2021-03-01至2022-02-28，模型数值输入不超过2022-02-28，未评价外层测试。该验证年已反复使用，本轮是探索性检验，不是盲预注册。当前环境已知，任务仍是同日估计，不能称提前预报；未使用未来真实值/环境或事后平移曲线。', '',
        '原始时间聚合与CTGAN插补独立性仍缺处理记录；本轮没有把现有日期审计扩大解释为已验证上游独立性。独立数值审计检查两次完整Adam更新、200轮指标与选轮次、所有已保存checkpoint前向，以及全部12事件和逐日检测，0次拟合、0次参数更新。815份既有文件保持不变。', '',
        '训练进程在全部6次拟合、筛选决定和run_complete.json保存后，因结束日志time字段重名而以1退出。单独的零拟合恢复脚本只补齐结束记录，没有修改模型、预测或冻结训练源文件；见completion_log_recovery.json。', '',
        'Fig01为两个最高真实过程、全部三个seed；Fig02为完整365天；Fig03为三个seed全部指标；Fig04保留全部12事件与漏报。600dpi PNG和SVG配套。全部政策及缺失轮次见qualification.csv，详细日期与幅度见highest_peak_all_seeds_and_policies.csv。']
    (REPORT/'本轮结论.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    # Freeze after rendering; the source itself must remain unchanged throughout.
    for path,h in HASHES.items():assert sha(path)==h,path
    dump(REPORT/'report_input_hashes.json',HASHES)
    outputs={str(p.resolve()):sha(p) for p in REPORT.rglob('*') if p.is_file()}
    receipt=dict(verified=True,time=datetime.now(timezone(timedelta(hours=8))).isoformat(),new_predictor_fits=6,new_GAN_fits=0,
        report_fits=0,report_optimizer_steps=0,numeric_cap='2022-02-28',no_outer_evaluation=True,
        evaluation_rows=len(t),event_rows=len(ev),complete_seed_count=3,figures=paths,outputs=outputs,
        primary_solved=decision['solved'],adopted=False,reporter_sha256=sha(__file__))
    dump(REPORT/'report_integrity.json',receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k not in ['outputs','figures']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
