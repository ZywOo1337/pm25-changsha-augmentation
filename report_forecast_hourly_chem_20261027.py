"""Render all fixed hourly copollutant arms on identical forecast dates."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/forecast_hourly_chem_20261027'
REPORT=OUT/'report'
ORDER=['ENV_BLOCK6','RATIO_SHAPE','CHEM_LOCAL','CHEM_REGION']
NAMES={'ENV_BLOCK6':'前轮环境分段','RATIO_SHAPE':'保持率基线','CHEM_LOCAL':'加入长沙NO₂/O₃_8h','CHEM_REGION':'加入三城NO₂/O₃_8h'}
COLORS={'ENV_BLOCK6':'#9c7652','RATIO_SHAPE':'#167f8b','CHEM_LOCAL':'#9a698c','CHEM_REGION':'#3168a4'}
ANCHORS=['2018-12-01','2019-09-21','2021-01-05','2020-12-28','2021-01-28']

def read(p):return pd.read_csv(OUT/p,dtype={'fold':str},float_precision='round_trip')
def js(p):return json.loads((OUT/p).read_text(encoding='utf-8'))
def fmt(x):return '—' if pd.isna(x) else f'{x:.3f}'
def table(rows):
    keys=['n','rmse_all','rmse_high','rmse_clean','missed_high_count','false_alarm_count','n_missed_events','n_false_predicted_events','matched_peak_time_mae']
    t=['|方案|样本日|整体RMSE|高值RMSE|普通日RMSE|高值日漏检|普通日误判|过程漏报|过程误报|匹配峰时MAE/天|',
       '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm in ORDER:
        x=rows.loc[arm];values=[f'{int(x[k])}' if k in ['n','missed_high_count','false_alarm_count','n_missed_events','n_false_predicted_events'] else fmt(x[k]) for k in keys]
        t.append('|'+NAMES[arm]+'|'+'|'.join(values)+'|')
    return '\n'.join(t)

def run():
    assert js('completion.json')['completed'] and js('completion.json')['HGB_fits']==24
    REPORT.mkdir(exist_ok=True)
    metrics=read('metrics.csv');pred=read('predictions_full_calendar.csv');peaks=read('fixed_five_peaks.csv')
    pool=metrics[(metrics.fold=='pooled')&(metrics.scope=='all_available')].set_index('arm')
    # Verify identical date keys, target, sample eligibility and membership before plotting.
    base=pred[pred.arm=='RATIO_SHAPE'].sort_values('date')
    for arm in ORDER:
        g=pred[pred.arm==arm].sort_values('date')
        assert g.date.tolist()==base.date.tolist()
        np.testing.assert_allclose(g.reference_pm25,base.reference_pm25,equal_nan=True,rtol=0,atol=0)
        for col in ['evaluable','complete24','common834']:
            np.testing.assert_array_equal(g[col],base[col])
    assert int(base.evaluable.sum())==1036 and int(base.complete24.sum())==904 and int(base.common834.sum())==834
    metrics.to_csv(REPORT/'全部折及样本范围_指标.csv',index=False,encoding='utf-8-sig')
    peaks.to_csv(REPORT/'固定五日期_全部方案.csv',index=False,encoding='utf-8-sig')
    plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':10,'axes.unicode_minus':False,'pdf.fonttype':42,'svg.fonttype':'path','savefig.dpi':300})
    names=[]
    with PdfPages(REPORT/'历史共污染物预测_结果图册.pdf') as book:
        def save(fig,name):
            for ext in ['png','pdf','svg']:fig.savefig(REPORT/f'{name}.{ext}',facecolor='white')
            book.savefig(fig);names.append(name);plt.close(fig)
        fig,ax=plt.subplots(2,3,figsize=(11.3,6.7))
        specs=[('rmse_all','(a) 整体RMSE','μg·m⁻³'),('rmse_high','(b) 高值日RMSE','μg·m⁻³'),('rmse_clean','(c) 普通日RMSE','μg·m⁻³'),
               ('n_missed_events','(d) 过程漏报','个'),('n_false_predicted_events','(e) 过程误报','个'),('matched_peak_time_mae','(f) 匹配峰时MAE','天')]
        for panel,(key,title,unit) in zip(ax.flat,specs):
            vals=pool.loc[ORDER,key].to_numpy(float)
            for i,arm in enumerate(ORDER):
                v=vals[i];panel.scatter(v,i,c=COLORS[arm],s=36)
                panel.annotate(f'{v:.0f}' if key.startswith('n_') else f'{v:.2f}',(v,i),xytext=(6,0),textcoords='offset points',va='center',fontsize=9)
            lo,hi=vals.min(),vals.max();span=max(hi-lo,.2 if not key.startswith('n_') else 2.)
            panel.set_xlim(max(0,lo-.2*span),hi+.6*span);panel.set_yticks(range(4));panel.set_ylim(3.5,-.6)
            panel.set_yticklabels([NAMES[a] for a in ORDER] if panel in [ax[0,0],ax[1,0]] else [])
            panel.set_title(title,loc='left',fontsize=10);panel.set_xlabel(unit);panel.grid(axis='x',alpha=.13)
            panel.spines[['top','right']].set_visible(False);panel.tick_params(axis='y',length=0)
        fig.subplots_adjust(left=.19,right=.98,top=.88,bottom=.12,hspace=.55,wspace=.35)
        fig.suptitle('相同1036个日期：误差与污染过程识别',fontsize=14)
        fig.text(.54,.045,'过程峰时MAE只针对匹配过程；漏报与误报须同时查看。单seed 42，历史年份反复用于开发。',ha='center',fontsize=9)
        save(fig,'01_同日误差及过程识别')
        fig,axs=plt.subplots(2,2,figsize=(8.7,8.3),sharex=True,sharey=True)
        for ax,arm,label in zip(axs.flat,ORDER,'abcd'):
            g=pred[(pred.arm==arm)&pred.evaluable];lo=g.reference_pm25<=75
            ax.scatter(g.reference_pm25[lo],g.predicted_pm25[lo],s=5,color='#b2b6b8',alpha=.5,rasterized=True)
            ax.scatter(g.reference_pm25[~lo],g.predicted_pm25[~lo],s=14,facecolors='none',edgecolors=COLORS[arm],linewidths=.8)
            ax.plot([0,300],[0,300],'--',color='#555',lw=.8);ax.set(xlim=(0,300),ylim=(0,300),aspect='equal')
            ax.set_xticks([0,75,150,225,300]);ax.set_yticks([0,75,150,225,300]);ax.spines[['top','right']].set_visible(False)
            ax.set_title(f'({label}) {NAMES[arm]}',loc='left');ax.text(.05,.95,f'RMSE = {pool.loc[arm,"rmse_all"]:.2f}\n高值RMSE = {pool.loc[arm,"rmse_high"]:.2f}',transform=ax.transAxes,va='top',fontsize=9)
        for a in axs[1]:a.set_xlabel('档案参考 / (μg·m⁻³)')
        for a in axs[:,0]:a.set_ylabel('预测 / (μg·m⁻³)')
        fig.subplots_adjust(left=.10,right=.98,top=.92,bottom=.11,wspace=.21,hspace=.29)
        fig.suptitle('相同1036日：日均参考值与预测值',fontsize=14)
        fig.text(.52,.04,'空心点为参考浓度 >75 μg·m⁻³；灰点为其余日期。保持所有可评价点。',ha='center',fontsize=9)
        save(fig,'02_同日参考与预测散点')
        fig,axs=plt.subplots(3,2,figsize=(10.8,9.1));ref=base.sort_values('date')
        for i,anchor in enumerate(ANCHORS):
            a=axs.flat[i];q=pd.Timestamp(anchor);lo=str((q-pd.Timedelta(days=5)).date());hi=str((q+pd.Timedelta(days=5)).date())
            g=ref[ref.date.between(lo,hi)]
            a.plot(pd.to_datetime(g.date),g.reference_pm25,c='#202020',lw=1.6,zorder=3)
            for arm in ORDER:
                z=pred[(pred.arm==arm)&pred.date.between(lo,hi)].sort_values('date')
                a.plot(pd.to_datetime(z.date),z.predicted_pm25,c=COLORS[arm],lw=1.1,ls='--' if arm=='CHEM_LOCAL' else '-')
            a.axvline(q,color='#aaa',ls=':',lw=.7);a.set_title(f'({chr(97+i)}) {anchor}',loc='left');a.set_ylim(bottom=0)
            a.set_ylabel('PM₂.₅ / (μg·m⁻³)');a.xaxis.set_major_locator(mdates.DayLocator(interval=3));a.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
            a.spines[['top','right']].set_visible(False)
            if anchor=='2019-09-21':a.text(.03,.9,'参考缺失，不评价该峰',transform=a.transAxes,fontsize=9)
        axs.flat[-1].axis('off')
        handles=[Line2D([],[],color='#202020',lw=1.5,label='档案参考')]+[Line2D([],[],color=COLORS[a],lw=1.2,ls='--' if a=='CHEM_LOCAL' else '-',label=NAMES[a]) for a in ORDER]
        axs.flat[-1].legend(handles=handles,loc='upper left',frameon=False,fontsize=9)
        axs.flat[-1].text(.02,.40,'五个日期全部展示。\n2018峰日仍严重低估。\n2021年1月5日峰仍晚一天。\n没有平移或补造参考值。',transform=axs.flat[-1].transAxes,va='top',linespacing=1.65,fontsize=9)
        fig.subplots_adjust(left=.09,right=.98,bottom=.08,top=.92,hspace=.45,wspace=.25)
        fig.suptitle('固定污染过程：参考与预测',fontsize=14)
        fig.text(.51,.02,'D00发布预测；历史共污染物的3小时发布缓冲与归档时标尚未核实。',ha='center',fontsize=9)
        save(fig,'03_固定五过程对照')
    b=pool.loc['RATIO_SHAPE'];r=pool.loc['CHEM_REGION'];old=pool.loc['ENV_BLOCK6']
    auditfile=OUT/'independent_verification.json'
    audit='已通过' if auditfile.exists() and js('independent_verification.json').get('passed') else '待独立核验'
    text=['# 历史共污染物与预测峰值：2026-10-27','',f'训练已完成：24个HGB、seed 42。独立核验状态：**{audit}**。模型尚未通过预定采用标准；无运营部署认证。','',
      '## 核心结果：相同1036日','',
      f'主对照为加入三城历史共污染物的CHEM_REGION，相对于同一保持率基线RATIO_SHAPE：整体RMSE {b.rmse_all:.3f}→{r.rmse_all:.3f}，高值RMSE {b.rmse_high:.3f}→{r.rmse_high:.3f}，分别下降{100*(1-r.rmse_all/b.rmse_all):.2f}%和{100*(1-r.rmse_high/b.rmse_high):.2f}%；普通日{b.rmse_clean:.3f}→{r.rmse_clean:.3f}。过程漏报{int(b.n_missed_events)}→{int(r.n_missed_events)}，误报{int(b.n_false_predicted_events)}→{int(r.n_false_predicted_events)}，匹配峰时MAE {b.matched_peak_time_mae:.3f}→{r.matched_peak_time_mae:.3f}天。改善未达预定整体≥2%、高值≥5%的门槛，未采用。','',table(pool),'',
      '每个过程按超过75 μg/m³的一对一事件匹配计算；匹配峰时MAE只覆盖成功匹配的过程，必须同时看漏报和误报。高值日漏检、普通日误判是逐日指标，与过程指标不同。','',
      '## 三种日期范围与逐折结果','',
      '主评价为有至少20小时档案参考的1036日；完整24小时参考904日、历史共同日期834日为敏感性分析。四种方案的日期键、参考值和范围掩码在绘图时逐项相同；完整预测对全部24小时固定平均，不按参考缺失位置选取。历史年份已多次用于开发，以下并非独立泛化测试。']
    for scope,label in [('complete24','完整24小时参考904日'),('common834','历史共同834日')]:
        text+=['',f'### {label}','',table(metrics[(metrics.fold=='pooled')&(metrics.scope==scope)].set_index('arm'))]
    for fold in ['2018','2019','2020']:
        text+=['',f'### {fold}折：全可评价日期','',table(metrics[(metrics.fold==fold)&(metrics.scope=='all_available')].set_index('arm'))]
    text+=['','## 固定五日期','',
      '|日期|档案参考|前轮环境分段|保持率基线|本地共污染物|三城共污染物|三城窗口最高日偏移/天|','|---|---:|---:|---:|---:|---:|---:|']
    for date in ANCHORS:
        z=peaks[peaks.anchor_date==date].set_index('arm')
        text.append('|'+date+'|'+'|'.join(fmt(v) for v in [z.loc['CHEM_REGION','reference_at_anchor']]+[z.loc[a,'prediction_at_anchor'] for a in ORDER]+[z.loc['CHEM_REGION','window_max_offset_from_anchor_days']])+'|')
    text+=['','偏移是固定±5天窗口最高预测日相对所列日期的差值，不等同事件匹配峰时MAE。2019-09-21参考缺失，因此不评价偏移；保留预测及相邻日期的已知参考。2018-12-01档案参考270.292，三城方案预测182.503且窗口日期对齐，仍低估约32.5%；2021-01-05参考185.333、预测103.737，窗口最高日仍晚一天。','',
      '## 方法、假设与限制','',
      '保留10月26日归一化保持率及4个未来6小时头；分别增加长沙或三城历史NO₂与档案O₃_8h特征。每地每变量使用过去24小时内的近6小时均值、24小时均值、近6小时与前6小时差、有效数和最新值年龄。训练日为同一三折772/1058/1352天，使用真实未来小时作监督；预测时只使用历史观测。缺失小时按时间保留，不用目标是否缺失控制推理。','',
      '这些输入最晚截至目标日前21:00，PM、NO₂和O₃_8h的3小时可用性、档案时区和O₃_8h窗口/来源均未核实。历史天气的上游CTGAN拟合范围未知，档案日均参考并非认证官方值。仅历史环境输入，本轮没有未来气象预报，也没有重新训练GAN或施加物化生成器软约束，不能将收益归因于GAN或声称完成完整专利验证。RI=日NO₂+MDA8为混合统计代理，不是守恒量。','',
      '训练前引用的ACP链接已由上级 reference_correction.json撤回，不作为证据。[Fan等2023](https://www.frontiersin.org/journals/big-data/articles/10.3389/fdata.2023.1124148/full)结合历史污染物和事前WRF气象预报进行美国站点预测，研究场景与本轮不同；仅作为预报输入的参考，不证明本轮可用性或效果。','',
      '未读取2021-02-21之后的数值，未对目标日实测环境作推理输入，未平移曲线或选取有利随机种子。冻结判断与所有失败项见上级 adoption_decision.json，全部逐日预测见上级 predictions_full_calendar.csv。']
    (REPORT/'本轮结论.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    (REPORT/'report_receipt.json').write_text(json.dumps(dict(report_complete=True,figures=names,primary_n=1036,independent_audit_status=audit,accepted_candidates=js('adoption_decision.json')['accepted_candidates'],HGB_fits=24,new_GAN_fits=0),ensure_ascii=False,indent=2),encoding='utf-8')
    print(table(pool),flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');run()
