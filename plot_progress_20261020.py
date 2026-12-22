"""Read-only figures for current completed historical-fold experiments."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MaxNLocator

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'outputs/context_pair_correction_20261019_repaired'
OUT=ROOT/'outputs/progress_visuals_20261020'
assert json.loads((SRC/'report/交付核验.json').read_text(encoding='utf-8'))['verified']
OUT.mkdir(exist_ok=True)
files=[SRC/name for name in ['all_daily_predictions.csv','pooled_metrics.csv','B0_all1089days.csv','B0_pooled_one_predictor.csv']]
hashes={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
d,p,b,bp=[pd.read_csv(f,float_precision='round_trip') for f in files]
assert len(d)==29403 and d.date.max()=='2021-02-21'
assert set(d.seed)=={42,2026,3407} and len(b)==1089
plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':10,
    'axes.linewidth':.85,'axes.unicode_minus':False,'xtick.direction':'in','ytick.direction':'in',
    'pdf.fonttype':42,'svg.fonttype':'path','savefig.facecolor':'white'})
colors={'B0':'#8c8c8c','C_oof_simplex':'#2473a6','KP_pair_context_soft':'#c64e41'}
labels={'B0':'邻城均值','C_oof_simplex':'现有组合 C','KP_pair_context_soft':'本轮方案 KP'}
means=p.groupby('arm',sort=False).mean(numeric_only=True)
daily={}
for arm in ['C_oof_simplex','KP_pair_context_soft']:
    x=d[d.arm.eq(arm)].groupby('date',sort=True)
    daily[arm]=x.agg(observed=('observed_pm25','first'),mean=('predicted_pm25','mean'),
                    low=('predicted_pm25','min'),high=('predicted_pm25','max'),b0=('b0','first'))
    assert len(daily[arm])==1089
    assert x.size().eq(3).all()
b=b.set_index('date')
fig,axes=plt.subplots(2,3,figsize=(11.2,6.6))
fig.subplots_adjust(left=.075,right=.985,top=.86,bottom=.12,hspace=.64,wspace=.30)
windows=[('2018-11-25','2018-12-07','2018-12-01'),('2019-09-16','2019-09-26','2019-09-21'),
         ('2020-12-29','2021-01-11','2021-01-05')]
handles=[]
for j,(start,end,peak) in enumerate(windows):
    ax=axes[0,j];x=daily['C_oof_simplex'].loc[start:end];time=pd.to_datetime(x.index)
    line,=ax.plot(time,x.observed,color='#222222',lw=1.65,label='参考值',zorder=5)
    if j==0:handles.append(line)
    line,=ax.plot(time,b.loc[x.index,'predicted_pm25'],color=colors['B0'],lw=1.2,ls=':',label=labels['B0'])
    if j==0:handles.append(line)
    for arm in daily:
        y=daily[arm].loc[x.index]
        ax.fill_between(time,y.low.to_numpy(),y.high.to_numpy(),color=colors[arm],alpha=.14,lw=0)
        line,=ax.plot(time,y['mean'],color=colors[arm],lw=1.35,ls='-' if arm.startswith('C_') else '--',label=labels[arm])
        if j==0:handles.append(line)
    ax.axvline(pd.Timestamp(peak),color='#aaaaaa',ls=':',lw=.85)
    ax.set_title(f'({chr(97+j)}) {peak}',loc='left',fontsize=11,pad=9)
    ymax=max(float(x.observed.max()),max(float(daily[a].loc[x.index,'high'].max()) for a in daily))
    ax.set_ylim(0,ymax*1.22)
    peakrow=x.loc[peak]
    ax.text(.03,.94,f'参考值 {peakrow.observed:.1f}',transform=ax.transAxes,ha='left',va='top',fontsize=9)
    ticks=np.arange(0,len(x),3);ax.set_xticks(time[ticks]);ax.set_xticklabels(time[ticks].strftime('%m-%d'))
    ax.set_xlabel('日期（月-日）',labelpad=5)
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.spines[['top','right']].set_visible(False)
axes[0,0].set_ylabel('PM₂.₅ / (μg·m⁻³)')
metric_rows=[]
for j,(key,title) in enumerate([('rmse_all','整体'),('rmse_high','高值日（>75）'),('rmse_clean','普通日（≤75）')]):
    ax=axes[1,j];names=['B0','C_oof_simplex','KP_pair_context_soft']
    values=[float(bp.iloc[0][key])]+[float(means.loc[a,key]) for a in names[1:]]
    ax.bar(np.arange(3),values,color=[colors[a] for a in names],width=.50,zorder=2)
    for k,a in enumerate(names):
        ax.text(k,values[k]+max(values)*.035,f'{values[k]:.2f}',ha='center',va='bottom',fontsize=10)
        metric_rows.append(dict(metric=key,arm=a,value=values[k]))
        if a!='B0':
            vals=p[p.arm.eq(a)].sort_values('seed')[key].to_numpy()
            ax.scatter(k+np.array([-.09,0,.09]),vals,s=13,facecolors='white',edgecolors='#333333',lw=.55,zorder=4)
    ax.set_xticks(range(3));ax.set_xticklabels(['邻城均值','现有组合 C','本轮方案 KP'],fontsize=9)
    ax.set_ylim(0,max(values)*1.25);ax.set_title(f'({chr(100+j)}) {title}',loc='left',fontsize=11,pad=9)
    ax.spines[['top','right']].set_visible(False);ax.yaxis.set_major_locator(MaxNLocator(4))
axes[1,0].set_ylabel('RMSE / (μg·m⁻³)')
fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.53,.985),ncol=4,frameon=False,handlelength=2.4,columnspacing=1.8)
fig.text(.52,.027,'时序：三seed均值及最小—最大范围；柱：三seed池化指标均值，空心点为各seed。邻城均值仅一组。',
         ha='center',fontsize=8.7)
for ext in ['png','pdf','svg']:fig.savefig(OUT/f'实验进度总览.{ext}',dpi=400)
plt.close(fig)
pd.DataFrame(metric_rows).to_csv(OUT/'总览指标.csv',index=False,encoding='utf-8-sig')

fig,axs=plt.subplots(1,2,figsize=(8.2,4.4))
fig.subplots_adjust(left=.09,right=.985,top=.91,bottom=.24,wspace=.24)
for j,(ax,arm) in enumerate(zip(axs,daily)):
    x=daily[arm];special=(x.observed-x.b0)>25
    assert int(special.sum())==8
    ax.scatter(x.loc[~special,'observed'],x.loc[~special,'mean'],s=10,c='#b3b8bd',alpha=.48,edgecolors='none',rasterized=True)
    ax.scatter(x.loc[special,'observed'],x.loc[special,'mean'],s=36,facecolors='none',edgecolors='#c84c42',lw=1.1,zorder=4)
    ax.plot([0,300],[0,300],color='#333333',ls='--',lw=1)
    ax.set(xlim=(-5,285),ylim=(-5,285),xticks=[0,75,150,225],yticks=[0,75,150,225])
    ax.set_aspect('equal',adjustable='box');ax.spines[['top','right']].set_visible(False)
    ax.set_title(f'({chr(97+j)}) {labels[arm]}',loc='left',fontsize=11,pad=8)
    ax.set_xlabel('参考浓度 / (μg·m⁻³)')
    ax.text(.045,.95,'局地正偏离日：8天',transform=ax.transAxes,ha='left',va='top',fontsize=9)
axs[0].set_ylabel('估计浓度 / (μg·m⁻³)')
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([],[],marker='o',color='none',markerfacecolor='#b3b8bd',markeredgecolor='none',markersize=5,label='其他日期'),
                    Line2D([],[],marker='o',color='none',markeredgecolor='#c84c42',markerfacecolor='none',markersize=6,label='长沙参考值−邻城均值 >25 μg/m³'),
                    Line2D([],[],color='#333333',ls='--',lw=1,label='1∶1线')],
           loc='lower center',bbox_to_anchor=(.53,.075),ncol=3,frameon=False,fontsize=8.7,handlelength=1.8)
fig.text(.53,.025,'1089个历史评价日；点为三seed均值；参考值来自最终数据表。',ha='center',fontsize=8.5)
for ext in ['png','pdf','svg']:fig.savefig(OUT/f'参考值与估计值_局地突增.{ext}',dpi=400)
plt.close(fig)
for path,h in hashes.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h
(OUT/'绘图记录.json').write_text(json.dumps(dict(new_fits=0,new_model_loads=0,days=1089,seeds=[42,2026,3407],
    dates_shifted=False,maximum_numeric_date='2021-02-21',historical_folds_reused=True,
    curve_summary='All3seed mean/minmax; not confidence interval',bar_summary='Mean of per-seed pooled metrics; B0 once',
    scatter_summary='One mean-prediction point per date; no displayed scatter RMSE substituted for pooled mean metrics',
    source_hashes=hashes),ensure_ascii=False,indent=2),encoding='utf-8')
print(str(OUT.resolve()))
