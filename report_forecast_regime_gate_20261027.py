"""Report all regime-gate results, including deterioration."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'outputs/forecast_regime_gate_20261027';R=OUT/'report'
ARMS=['ENV_BLOCK6','RATIO_SHAPE','CHEM_REGION','GATE_CONSTANT','GATE_MODEL']
NAMES={'ENV_BLOCK6':'环境分段','RATIO_SHAPE':'保持率基线','CHEM_REGION':'三城历史污染物','GATE_CONSTANT':'训练频率门','GATE_MODEL':'自然概率门'}
C={'ENV_BLOCK6':'#a97648','RATIO_SHAPE':'#11877d','CHEM_REGION':'#386a9f','GATE_CONSTANT':'#9a8b74','GATE_MODEL':'#a04f6e'}

def read(p):return pd.read_csv(OUT/p,dtype={'fold':str},float_precision='round_trip')
def js(p):return json.loads((OUT/p).read_text(encoding='utf-8'))
def table(m):
    out=['|方案|n|整体RMSE|高值RMSE|普通RMSE|日漏检|日误判|过程漏报|过程误报|峰时MAE|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        q=m.loc[arm];out.append(f'|{NAMES[arm]}|{q.n:.0f}|{q.rmse_all:.3f}|{q.rmse_high:.3f}|{q.rmse_clean:.3f}|{q.missed_high_count:.0f}|{q.false_alarm_count:.0f}|{q.n_missed_events:.0f}|{q.n_false_predicted_events:.0f}|{q.matched_peak_time_mae:.3f}|')
    return '\n'.join(out)

def main():
    assert js('completion.json')['completed'] and js('independent_verification.json')['passed']
    R.mkdir(exist_ok=True);met=read('metrics.csv');pred=read('predictions_full_calendar.csv');peaks=read('fixed_five_peaks.csv');probs=read('probability_metrics.csv');rel=read('probability_reliability.csv')
    ledger=js('fit_ledger.json');decision=js('adoption_decision.json');p=met[(met.fold=='pooled')&(met.scope=='all_available')].set_index('arm')
    plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':10,'axes.unicode_minus':False,'pdf.fonttype':42,'svg.fonttype':'path','savefig.dpi':300})
    outputs=[]
    with PdfPages(R/'高低状态门控_结果图册.pdf') as pdf:
        def save(fig,name):
            for ext in ['png','pdf','svg']:fig.savefig(R/f'{name}.{ext}',facecolor='white')
            pdf.savefig(fig);plt.close(fig);outputs.append(name)
        fig,axs=plt.subplots(2,3,figsize=(11.3,6.8),sharey=True)
        keys=['rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events','matched_peak_time_mae']
        titles=['(a) 整体 RMSE','(b) 高值日 RMSE','(c) 普通日 RMSE','(d) 过程漏报','(e) 过程误报','(f) 匹配峰时 MAE']
        for ax,key,title in zip(axs.flat,keys,titles):
            for i,arm in enumerate(ARMS):
                v=p.loc[arm,key];ax.scatter(v,i,color=C[arm],s=34);ax.annotate(f'{v:.0f}' if 'events' in key else f'{v:.2f}',(v,i),xytext=(5,0),textcoords='offset points',va='center',fontsize=9)
            lo,hi=p.loc[ARMS,key].min(),p.loc[ARMS,key].max();span=max(hi-lo,.05);ax.set_xlim(lo-.12*span,hi+.35*span);ax.set_yticks(range(len(ARMS)));ax.set_ylim(4.5,-.6);ax.set_title(title,loc='left');ax.set_xlabel('μg·m⁻³' if 'rmse' in key else ('天' if 'mae' in key else '个'));ax.spines[['top','right']].set_visible(False);ax.tick_params(axis='y',length=0);ax.grid(axis='x',alpha=.13)
        axs[0,0].set_yticklabels([NAMES[a] for a in ARMS]);fig.subplots_adjust(left=.18,right=.98,top=.88,bottom=.12,hspace=.50,wspace=.27);fig.suptitle('相同1036日：门控与现有模型比较',fontsize=14)
        fig.text(.54,.03,'匹配峰时只含已匹配事件；训练频率门与概率门共享状态专家。',ha='center',fontsize=9);save(fig,'01_误差与过程对照')
        fig,axs=plt.subplots(2,2,figsize=(8.8,7.5));show=['CHEM_REGION','GATE_MODEL','GATE_CONSTANT','ENV_BLOCK6']
        for i,arm in enumerate(show):
            ax=axs.flat[i];g=pred[(pred.arm==arm)&pred.evaluable];low=g.reference_pm25<=75
            ax.scatter(g.reference_pm25[low],g.predicted_pm25[low],s=4,c='#adb0b4',alpha=.5,rasterized=True);ax.scatter(g.reference_pm25[~low],g.predicted_pm25[~low],s=13,facecolors='none',edgecolors=C[arm],linewidths=.7)
            ax.plot([0,300],[0,300],ls='--',c='#666',lw=.8);ax.set(xlim=(0,300),ylim=(0,300),aspect='equal',xlabel='档案参考 / (μg·m⁻³)',ylabel='预测 / (μg·m⁻³)');ax.set_xticks([0,75,150,225,300]);ax.set_yticks([0,75,150,225,300]);ax.spines[['top','right']].set_visible(False)
            ax.set_title(f'({chr(97+i)}) {NAMES[arm]}',loc='left');ax.text(.05,.95,f'RMSE = {p.loc[arm,"rmse_all"]:.2f}\n高值RMSE = {p.loc[arm,"rmse_high"]:.2f}',transform=ax.transAxes,va='top',fontsize=9)
        fig.subplots_adjust(left=.09,right=.98,top=.94,bottom=.09,hspace=.35,wspace=.25);fig.text(.5,.025,'同1036日期；空心点为参考>75 μg·m⁻³。',ha='center',fontsize=9);save(fig,'02_真实与预测散点')
        fig,axs=plt.subplots(1,2,figsize=(8.4,3.8));q=rel[(rel.fold=='pooled')&(rel.kind=='natural_probability')&(rel.n>0)]
        axs[0].plot([0,1],[0,1],ls='--',c='#999');axs[0].plot(q.mean_probability,q.observed_frequency,'o-',color=C['GATE_MODEL'],ms=4);axs[0].set(xlim=(0,1),ylim=(0,1),xlabel='预测概率',ylabel='实际高值比例',title='(a) 概率可靠度')
        axs[1].bar(np.arange(len(q)),q.n,color=C['GATE_MODEL']);axs[1].set_xticks(np.arange(len(q)),[str(z) for z in q['bin']],fontsize=8);axs[1].set(xlabel='等宽概率分箱编号（0.1）',ylabel='样本日数',title='(b) 分箱样本量')
        for ax in axs:ax.spines[['top','right']].set_visible(False)
        fig.subplots_adjust(left=.1,right=.97,bottom=.23,top=.82,wspace=.28);fig.suptitle('高值概率：分箱与样本量',fontsize=14)
        fig.text(.52,.06,'Brier为概率评分，不是浓度RMSE；高概率箱样本少，反复开发年份非独立验证。',ha='center',fontsize=9);save(fig,'03_概率可靠度')
        fig,axs=plt.subplots(3,2,figsize=(10.6,8.8));base=pred[pred.arm=='CHEM_REGION'].sort_values('date');anchors=['2018-12-01','2019-09-21','2021-01-05','2020-12-28','2021-01-28']
        for i,date in enumerate(anchors):
            ax=axs.flat[i];day=pd.Timestamp(date);lo=str((day-pd.Timedelta(days=5)).date());hi=str((day+pd.Timedelta(days=5)).date());g=base[base.date.between(lo,hi)]
            ax.plot(pd.to_datetime(g.date),g.reference_pm25,color='#222',lw=1.4)
            for arm in ['CHEM_REGION','GATE_MODEL','GATE_CONSTANT']:
                q=pred[(pred.arm==arm)&pred.date.between(lo,hi)].sort_values('date');ax.plot(pd.to_datetime(q.date),q.predicted_pm25,color=C[arm],lw=1.2,ls='--' if arm=='GATE_CONSTANT' else '-')
            ax.axvline(day,color='#aaa',ls=':',lw=.7);ax.set_ylim(bottom=0);ax.set_title(f'({chr(97+i)}) {date}',loc='left');ax.set_ylabel('PM₂.₅ / (μg·m⁻³)');ax.xaxis.set_major_locator(mdates.DayLocator(interval=3));ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'));ax.spines[['top','right']].set_visible(False)
            if date=='2019-09-21':ax.text(.03,.9,'参考缺失，不评价该峰',transform=ax.transAxes,fontsize=9)
        axs.flat[-1].axis('off');handles=[Line2D([],[],color='#222',label='档案参考')]+[Line2D([],[],color=C[a],label=NAMES[a],ls='--' if a=='GATE_CONSTANT' else '-') for a in ['CHEM_REGION','GATE_MODEL','GATE_CONSTANT']]
        axs.flat[-1].legend(handles=handles,loc='upper left',frameon=False);axs.flat[-1].text(.02,.40,'五个固定日期全部保留。\n2018峰日的概率门晚一天。\n2021峰日仍晚一天。\n没有平移或补造参考。',transform=axs.flat[-1].transAxes,va='top',linespacing=1.7,fontsize=10)
        fig.subplots_adjust(left=.09,right=.98,top=.92,bottom=.08,hspace=.44,wspace=.24);fig.suptitle('固定过程：预测与参考',fontsize=14);fig.text(.52,.02,'目标日00时预测未来24小时；3小时污染物发布缓冲尚未核实。',ha='center',fontsize=9);save(fig,'04_固定五过程')
    lines=['# 未来高低浓度概率门控：本轮结果','',
      '完成3个HGB分类器、24个状态专家头和独立复核；单seed 42，没有新GAN。**该候选未通过预设采用条件，不能替换原方案。**','',
      '## 同1036天的全部方案','',table(p),'',
      '自然概率门对比三城历史污染物基线：整体RMSE 17.671→18.512，高值RMSE 30.851→34.614，普通日15.194→15.290；过程漏报15→17、误报16→10、匹配峰时MAE0.788→1.000天。误报减少，但整体、高值和匹配峰时均退步。匹配峰时只含成功匹配过程，应与漏报一起看。','',
      '## 全部折与样本范围','']
    for scope in ['all_available','complete24','common834']:
        for fold in ['pooled','2018','2019','2020']:
            subset=met[(met.fold==fold)&(met.scope==scope)].set_index('arm')
            lines+=[f'### {scope}：{fold}','',table(subset),'']
    lines+=['## 五个固定日期','', '|日期|档案参考|三城历史污染物|自然概率门|自然门窗口最高日偏移|','|---|---:|---:|---:|---:|']
    fmt=lambda v:'—' if pd.isna(v) else f'{v:.2f}'
    for date in ['2018-12-01','2019-09-21','2021-01-05','2020-12-28','2021-01-28']:
        a=peaks[(peaks.arm=='GATE_MODEL')&(peaks.anchor_date==date)].iloc[0];b=peaks[(peaks.arm=='CHEM_REGION')&(peaks.anchor_date==date)].iloc[0]
        lines.append('|'+date+'|'+'|'.join(fmt(v) for v in [a.reference_at_anchor,b.prediction_at_anchor,a.prediction_at_anchor,a.window_max_offset_from_anchor_days])+'|')
    lines+=['','偏移为固定±5天窗口最高预测日相对日期差，不等于事件匹配峰时。2018参考270.29，自然门预测170.06，窗口预测峰晚一天；此前三城模型预测182.50且峰日对齐。2021参考185.33，自然门预测97.47，仍晚一天。2019-09-21缺参考，不评分。','',
      '## 概率门是否有用','',
      '|折|样本数|高值日|自然概率门Brier|训练频率Brier|','|---|---:|---:|---:|---:|']
    for fold in ['pooled','2018','2019','2020']:
        a=probs[(probs.fold==fold)&(probs.kind=='natural_probability')].iloc[0];b=probs[(probs.fold==fold)&(probs.kind=='train_frequency')].iloc[0]
        lines.append(f'|{fold}|{a.n:.0f}|{a.n_high:.0f}|{a.brier:.4f}|{b.brier:.4f}|')
    lines+=['','Brier是未来日均>75事件概率的均方误差（无单位），数值越小表示概率预测的综合分数越低，**不是浓度RMSE**。概率门总体Brier 0.0817优于训练频率0.1079，也比共享状态专家的固定频率门在浓度RMSE上更好；但并没有超越单一CHEM_REGION浓度模型。个别高概率箱样本很少，可靠度图只能作描述，不可据此宣称概率已校准。','',
      '## 方法与边界','',
      '预测发布为目标日00:00。分类器只用截至发布前的126个历史特征，以训练未来24小时真实均值>75为二分类监督；推理时只用预测概率。高/低状态专家各预测4个6小时保持率，混合后固定平均24小时；专家训练使用A²权重对应原浓度均方误差。训练频率门使用同一组专家，只将概率改为对应折的训练高值频率。没有用训练内预测再训练二层门，也没有使用目标日真实类别在推理中选择专家。','',
      '|折|低值专家训练数|高值专家训练数|训练高值频率|','|---|---:|---:|---:|']
    for a in ledger:lines.append(f"|{a['fold']}|{a['low_n']}|{a['high_n']}|{a['train_frequency']:.3f}|")
    lines+=['','10月18日已试过5类相位和专家耦合，效果未达到峰时要求，且当时含目标日环境，属于同日估计。本轮为真正采用历史信息条件的预测任务，对照为二类别条件均值；概率门或专家机制本身并非发明。','',
      '[Ni等2024](https://proceedings.mlr.press/v238/ni24a.html)研究多个专家与概率路由；其端到端线性专家与本轮固定分类器及保持率专家不同，本实验不声称复现其实现。','',
      '既有GAN和物化约束保留于原有实验，本轮没有新GAN或软约束，不将任何效果归因于GAN。NO₂/O₃_8h的3小时实际发布时间、时区与统计窗口未核实，历史天气CTGAN范围未知；RI混合统计代理并非守恒量。历史开发年份反复使用，不是独立泛化检验。没有读取2021-02-21之后数值，2019-09-21参考缺失未补造。','',
      '独立审计已复现27模型、60组日指标、288组小时指标、1400事件和25固定峰；概率Brier和80个可靠度分箱亦复核。详细见上级independent_verification.json，完整逐日与全部失败项见上级CSV及adoption_decision.json。']
    (R/'本轮结论.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');(R/'report_receipt.json').write_text(json.dumps(dict(completed=True,independent_audit_passed=True,figures=outputs,accepted_candidates=decision['accepted_candidates'],HGB_fits=27,new_GAN_fits=0),ensure_ascii=False,indent=2),encoding='utf-8')
    print(table(p))
if __name__=='__main__':main()
