"""Publication-size figures for the verified Word report; no training or source mutation."""
from pathlib import Path
import hashlib, json, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.backends.backend_pdf import PdfPages

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'outputs/patent_oof_residual_shrink_20261021'
OUT=ROOT/'reports/latest_visual_report_20261021/figures'
SEEDS=[42,2026,3407]
ARMS=['Nmean','R22_raw','R22_oof','G_phys_raw','G_phys_oof','G_no_cov_raw','G_no_cov_oof','D_phys_raw','D_phys_oof']
LABELS=['邻城均值','未扩充 · 原修正','未扩充 · OOF收缩','物化GAN · 原修正','物化GAN · OOF收缩','关闭DI/RI损失GAN · 原修正','关闭DI/RI损失GAN · OOF收缩','真实重复 · 原修正','真实重复 · OOF收缩']
BLACK,GREY,ORANGE,BLUE,RED='#252525','#9fa5aa','#b27841','#246b90','#a23f38'
SEED_COLORS=['#174d70','#287fa4','#6b9ab4']; SEED_STYLES=['-','--',':']
UNIT='μg·m⁻³'; WIDTH=6.6929133858

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def clean(ax):ax.spines[['top','right']].set_visible(False)
def foot(fig,text,y=.018):fig.text(.5,y,text,ha='center',va='bottom',fontsize=8.5,color='#424242',linespacing=1.4)
def main():
    assert json.loads((SRC/'independent_verification.json').read_text(encoding='utf-8'))['passed']
    inputs=['predictions_full_calendar.csv','pooled_metrics.csv','mean_seed_metrics.csv','fold_metrics.csv','event_metrics.csv','independent_verification.json']
    hashes={str(SRC/n):sha(SRC/n) for n in inputs}
    pred=pd.read_csv(SRC/'predictions_full_calendar.csv',dtype={'fold':str},float_precision='round_trip')
    pred['date']=pd.to_datetime(pred.date)
    if pred.evaluable.dtype!=bool:pred['evaluable']=pred.evaluable.astype(str).str.lower().map({'true':True,'false':False})
    assert not pred.evaluable.isna().any()
    assert pred.date.max()<=pd.Timestamp('2021-02-21')
    assert set(pred.arm)==set(ARMS) and set(pred.seed)==set(SEEDS)
    assert not pred.duplicated(['fold','seed','arm','date']).any()
    ref=pred[(pred.arm=='Nmean')&(pred.seed==42)].sort_values('date').reset_index(drop=True)
    assert len(ref)==1089 and ref.evaluable.sum()==1020
    assert (ref.loc[ref.evaluable,'reference_pm25']>75).sum()==117
    saved=pd.read_csv(SRC/'pooled_metrics.csv',float_precision='round_trip')
    checked=[]
    for (arm,seed),g in pred.groupby(['arm','seed']):
        g=g.sort_values('date').reset_index(drop=True)
        assert g.date.equals(ref.date) and g.fold.equals(ref.fold) and g.evaluable.equals(ref.evaluable)
        np.testing.assert_allclose(g.reference_pm25,ref.reference_pm25,equal_nan=True)
        a=g[g.evaluable]; y=a.reference_pm25.to_numpy(); yh=a.predicted_pm25.to_numpy(); e=yh-y; high=y>75
        assert np.isfinite(y).all() and np.isfinite(yh).all()
        d={'arm':arm,'seed':int(seed),'rmse_all':np.sqrt(np.mean(e**2)),'rmse_high':np.sqrt(np.mean(e[high]**2)),'rmse_clean':np.sqrt(np.mean(e[~high]**2)),'r2':1-sum(e**2)/sum((y-y.mean())**2)}
        s=saved[(saved.arm==arm)&(saved.seed==seed)].iloc[0]
        for k in ['rmse_all','rmse_high','rmse_clean']:assert abs(d[k]-s[k])<1e-9
        checked.append(d)
    checked=pd.DataFrame(checked); means=checked.groupby('arm').mean(numeric_only=True)
    plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':9,'axes.titlesize':9.5,'axes.labelsize':9,'xtick.labelsize':8.5,'ytick.labelsize':8.5,'axes.unicode_minus':False,'axes.linewidth':.65,'xtick.direction':'in','ytick.direction':'in','xtick.major.size':3,'ytick.major.size':3,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'path','savefig.dpi':350,'figure.facecolor':'white','axes.facecolor':'white'})
    OUT.mkdir(parents=True,exist_ok=True)
    checked.to_csv(OUT/'核验_逐seed指标.csv',index=False,encoding='utf-8-sig')
    manifest=[]
    with PdfPages(OUT/'本轮结果_17cm图册.pdf') as combined:
        def save(fig,stem):
            fig.canvas.draw()
            for ext in ['png','pdf','svg']:fig.savefig(OUT/f'{stem}.{ext}',dpi=350)
            combined.savefig(fig)
            manifest.append({'stem':stem,'width_cm':float(fig.get_figwidth()*2.54),'height_cm':float(fig.get_figheight()*2.54),'files':{ext:sha(OUT/f'{stem}.{ext}') for ext in ['png','pdf','svg']}})
            plt.close(fig)

        # Numerals are absolute RMSE. Background color is only a relative comparison.
        keys=['rmse_all','rmse_high','rmse_clean']
        values=means.loc[ARMS,keys].to_numpy()
        rel=(values/means.loc['Nmean',keys].to_numpy()-1)*100
        fig,ax=plt.subplots(figsize=(WIDTH,5.85))
        im=ax.imshow(rel,cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-8,vcenter=0,vmax=8),aspect='auto',alpha=.55)
        for i,arm in enumerate(ARMS):
            for j,key in enumerate(keys):
                vals=checked[checked.arm==arm][key]
                ax.text(j,i-.12,f'{vals.mean():.3f}',ha='center',va='center',fontsize=9.5,fontweight='bold' if arm=='G_phys_oof' else 'normal')
                ax.text(j,i+.22,f'[{vals.min():.3f}, {vals.max():.3f}]',ha='center',va='center',fontsize=8.0)
        ax.set_xticks(range(3),['整体\n1020日','高值日\n117日','普通日\n903日'])
        ax.xaxis.tick_top();ax.tick_params(axis='both',length=0,pad=8)
        ax.set_yticks(range(9),LABELS,fontsize=8.5)
        ax.set_xticks(np.arange(-.5,3,1),minor=True);ax.set_yticks(np.arange(-.5,9,1),minor=True)
        ax.grid(which='minor',color='white',linewidth=1);ax.tick_params(which='minor',length=0)
        for sp in ax.spines.values():sp.set_visible(False)
        fig.suptitle('各方案浓度误差：RMSE / (μg·m⁻³)',y=.98,fontsize=10.5)
        cax=fig.add_axes([.43,.135,.50,.023]);cb=fig.colorbar(im,cax=cax,orientation='horizontal',ticks=[-8,-4,0,4,8]);cb.ax.tick_params(labelsize=8);cb.outline.set_visible(False)
        cb.set_label('底色：相对邻城均值的RMSE变化 / %',fontsize=8.5,labelpad=3)
        foot(fig,'每格：三seed均值；方括号：最小–最大值，不是置信区间。\n高值日：档案参考 >75 μg·m⁻³；负变化表示误差下降。',y=.015)
        fig.subplots_adjust(left=.365,right=.985,top=.86,bottom=.19)
        save(fig,'01_九组方案误差')

        def matrix(arm,dates):return pred[pred.arm==arm].pivot(index='date',columns='seed',values='predicted_pm25').reindex(dates)[SEEDS]
        def draw_series(ax,r,individual=False):
            dates=r.date.to_numpy();valid=r.evaluable.to_numpy()
            for day in r.loc[~r.evaluable,'date']:ax.axvspan(day-pd.Timedelta(hours=12),day+pd.Timedelta(hours=12),color='#ededed',lw=0,zorder=0)
            y=r.reference_pm25.to_numpy(copy=True);y[~valid]=np.nan
            ax.plot(dates,y,color=BLACK,lw=1.0,marker='o' if individual else None,ms=2.2,label='档案日均参考',zorder=6)
            for arm,color,label,ls in [('Nmean',GREY,'邻城均值','--'),('G_phys_raw',ORANGE,'原物化GAN · 均值','-')]:
                a=matrix(arm,r.date).mean(axis=1,skipna=False).to_numpy(copy=True);a[~valid]=np.nan
                ax.plot(dates,a,color=color,ls=ls,lw=.95,label=label,zorder=3)
            a=matrix('G_phys_oof',r.date)
            if individual:
                for seed,color,ls in zip(SEEDS,SEED_COLORS,SEED_STYLES):
                    y=a[seed].to_numpy(copy=True);y[~valid]=np.nan
                    ax.plot(dates,y,color=color,ls=ls,lw=.95,label=f'OOF物化GAN · {seed}',zorder=4)
            else:
                avg=a.mean(axis=1,skipna=False).to_numpy(copy=True);lo=a.min(axis=1).to_numpy(copy=True);hi=a.max(axis=1).to_numpy(copy=True)
                for x in [avg,lo,hi]:x[~valid]=np.nan
                ax.plot(dates,avg,color=BLUE,lw=1,label='OOF物化GAN · 均值',zorder=4)
                ax.fill_between(dates,lo,hi,color=BLUE,alpha=.16,lw=0,zorder=2)
            ax.set_ylabel(f'PM₂.₅ / ({UNIT})',labelpad=3);clean(ax)

        fig,axes=plt.subplots(3,1,figsize=(WIDTH,6.05))
        for i,fold in enumerate(['2018','2019','2020']):
            ax=axes[i];r=ref[ref.fold==fold];draw_series(ax,r)
            ax.set_title(f'({chr(97+i)}) {r.date.min():%Y-%m-%d}—{r.date.max():%Y-%m-%d}  可评价{r.evaluable.sum()}/{len(r)}日',loc='left',pad=5,fontsize=9)
            ax.set_xlim(r.date.min(),r.date.max());ax.set_ylim(0,305);ax.set_yticks([0,100,200,300])
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3));ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        handles,labels=axes[0].get_legend_handles_labels();handles += [Patch(facecolor=BLUE,alpha=.16),Patch(facecolor='#ededed')];labels += ['OOF三seed范围','不可评价日期']
        fig.legend(handles,labels,ncol=3,loc='upper center',bbox_to_anchor=(.54,.99),frameon=False,fontsize=8.5,columnspacing=1.4,handlelength=2)
        foot(fig,'完整日历，缺档断线；均值曲线与逐seed平均RMSE是不同统计量。\n蓝色带为三个seed的范围，不是置信区间。',y=.012)
        fig.subplots_adjust(left=.11,right=.985,top=.86,bottom=.105,hspace=.61)
        save(fig,'02_三个历史时段完整曲线')

        cases=['2018-12-01','2019-09-21','2021-01-05','2020-12-28','2021-01-28']
        fig,axes=plt.subplots(3,2,figsize=(WIDTH,6.3))
        for i,date in enumerate(cases):
            ax=axes.flat[i];centre=pd.Timestamp(date);r=ref[ref.date.between(centre-pd.Timedelta(days=5),centre+pd.Timedelta(days=5))]
            draw_series(ax,r,True);ax.axvline(centre,color='#aaa',ls=':',lw=.65,zorder=1)
            ax.set_title(f'({chr(97+i)}) {date}',loc='left',pad=5,fontsize=9.5)
            ax.set_xlim(r.date.min()-pd.Timedelta(hours=7),r.date.max()+pd.Timedelta(hours=7));ax.set_ylim(0,305 if i<3 else 180)
            ax.set_yticks([0,100,200,300] if i<3 else [0,60,120,180]);ax.xaxis.set_major_locator(mdates.DayLocator(interval=4));ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
            ax.set_xlabel('日期（月—日）',labelpad=2)
            if date=='2019-09-21':
                rr=r[r.date==centre].iloc[0];assert not rr.evaluable and pd.isna(rr.reference_pm25)
                ax.plot([centre],[196.0421584685],'x',color=RED,ms=6,mew=1.2,zorder=7)
                ax.annotate('原表196.04\n来源未明；缺档',xy=(centre,196.0421584685),xytext=(.04,.96),textcoords='axes fraction',ha='left',va='top',fontsize=8.5,color=RED,arrowprops={'arrowstyle':'-','color':RED,'lw':.55})
        axes.flat[5].axis('off');handles,labels=axes.flat[0].get_legend_handles_labels();handles += [Patch(facecolor='#ededed')];labels += ['不可评价日期']
        axes.flat[5].legend(handles,labels,loc='upper left',bbox_to_anchor=(0,1.08),frameon=False,fontsize=8.5,handlelength=2.8,labelspacing=.45)
        foot(fig,'五个预先固定案例；前三图与后两图纵轴范围不同。\n2019-09-21档案不足，不能据原表孤立高值认定问题已解决。',y=.008)
        fig.subplots_adjust(left=.11,right=.985,top=.955,bottom=.11,hspace=.57,wspace=.28)
        save(fig,'03_固定五个峰值案例')

        fig,axes=plt.subplots(2,2,figsize=(WIDTH,6.15),sharex=True,sharey=True)
        panels=[('Nmean',42,'邻城均值')]+[('G_phys_oof',s,f'OOF物化GAN · seed {s}') for s in SEEDS]
        for i,(ax,(arm,seed,name)) in enumerate(zip(axes.flat,panels)):
            a=pred[(pred.arm==arm)&(pred.seed==seed)&pred.evaluable];high=a.reference_pm25>75
            ax.plot([0,300],[0,300],color=BLACK,ls='--',lw=.8,zorder=1)
            ax.scatter(a.loc[~high,'reference_pm25'],a.loc[~high,'predicted_pm25'],color=GREY,alpha=.38,s=7,lw=0,zorder=2)
            ax.scatter(a.loc[high,'reference_pm25'],a.loc[high,'predicted_pm25'],facecolors='none',edgecolors=BLACK if arm=='Nmean' else BLUE,s=19,lw=.65,zorder=3)
            row=checked[(checked.arm==arm)&(checked.seed==seed)].iloc[0]
            ax.text(.05,.96,f'$R^2$ = {row.r2:.3f}\nRMSE = {row.rmse_all:.3f}\n高值RMSE = {row.rmse_high:.3f}',transform=ax.transAxes,va='top',fontsize=8.8,linespacing=1.35)
            ax.set_xlim(0,300);ax.set_ylim(0,300);ax.set_xticks([0,75,150,225,300]);ax.set_yticks([0,75,150,225,300]);ax.set_aspect('equal',adjustable='box')
            ax.set_title(f'({chr(97+i)}) {name}',loc='left',fontsize=9.3,pad=6)
            ax.set_xlabel(f'档案日均参考 / ({UNIT})',labelpad=3);ax.set_ylabel(f'估计浓度 / ({UNIT})',labelpad=3)
            ax.tick_params(labelbottom=True,labelleft=True);clean(ax)
        foot(fig,'1020个共同日期；空心点：117个高值日（参考 >75 μg·m⁻³）。\n同轴、1:1虚线；邻城均值只展示一次；指标逐面板计算。',y=.012)
        fig.subplots_adjust(left=.10,right=.985,top=.95,bottom=.12,wspace=.24,hspace=.35)
        save(fig,'04_共同基线与新GAN散点')

        fig,axes=plt.subplots(2,2,figsize=(WIDTH,5.7));ax=axes[0,0]
        changes=[100*(means.loc['G_phys_oof',k]/means.loc['G_phys_raw',k]-1) for k in keys]
        colors=[BLUE if v<0 else ORANGE for v in changes]
        ax.bar(range(3),changes,color=colors,width=.52);ax.axhline(0,color='#999',lw=.65)
        for x,v,c in zip(range(3),changes,colors):ax.text(x,v+(.2 if v>=0 else -.2),f'{v:+.2f}%',ha='center',va='bottom' if v>=0 else 'top',fontsize=9,color=c)
        ax.set_xticks(range(3),['整体','高值日','普通日']);ax.set_ylabel('RMSE变化 / %');ax.set_ylim(min(changes)-1.6,1.5);ax.set_title('(a) 幅度误差变化',loc='left',pad=8);clean(ax)
        ax=axes[0,1];series=saved[saved.arm.isin(['G_phys_raw','G_phys_oof'])]
        for i,(key,label) in enumerate([('n_missed_events','漏报'),('n_false_predicted_events','误报')]):
            for dx,arm,color in [(-.16,'G_phys_raw',ORANGE),(.16,'G_phys_oof',BLUE)]:
                vals=series[series.arm==arm].set_index('seed').loc[SEEDS,key].to_numpy(float)
                ax.vlines(i+dx,vals.min(),vals.max(),color=color,lw=1.3);ax.scatter(i+dx+np.array([-.025,0,.025]),vals,s=15,color=color,alpha=.5);ax.scatter(i+dx,vals.mean(),s=27,color=color,zorder=4)
                ax.text(i+dx,vals.max()+.4,f'{vals.mean():.2f}',ha='center',color=color,fontsize=9)
        ax.set_xticks([0,1],['漏报','误报']);ax.set_xlim(-.5,1.5);ax.set_ylim(0,12);ax.set_ylabel('污染片段数');ax.set_title('(b) 过程识别',loc='left',pad=8);clean(ax)
        ax=axes[1,0]
        for i,seed in enumerate(SEEDS):
            old=float(series[(series.arm=='G_phys_raw')&(series.seed==seed)].iloc[0].matched_peak_time_mae);new=float(series[(series.arm=='G_phys_oof')&(series.seed==seed)].iloc[0].matched_peak_time_mae)
            ax.plot([i-.15,i+.15],[old,new],color='#bbb',lw=.8);ax.scatter(i-.15,old,color=ORANGE,s=26,zorder=3);ax.scatter(i+.15,new,color=BLUE,s=28,zorder=3)
            ax.text(i-.15,old-.013,f'{old:.3f}',color=ORANGE,ha='center',va='top',fontsize=8.5);ax.text(i+.15,new+.011,f'{new:.3f}',color=BLUE,ha='center',va='bottom',fontsize=8.5)
        ax.set_xticks(range(3),[str(s) for s in SEEDS]);ax.set_xlabel('随机种子');ax.set_ylabel('匹配峰时MAE / 天');ax.set_ylim(0,.29);ax.set_xlim(-.5,2.5);ax.set_title('(c) 峰值时间误差',loc='left',pad=8);clean(ax)
        ax=axes[1,1];ax.axis('off')
        handles=[Line2D([],[],color=c,marker='o',ls='',label=l) for c,l in [(ORANGE,'原物化GAN'),(BLUE,'OOF收缩物化GAN')]]
        ax.legend(handles=handles,loc='upper left',frameon=False,fontsize=9,labelspacing=.8)
        ax.text(.02,.60,'整体与普通日误差下降，\n高值误差基本持平。\n\n漏报与匹配峰时误差增加，\n本轮未通过采用判据。',transform=ax.transAxes,fontsize=9.5,linespacing=1.5,va='top')
        foot(fig,'左上：逐seed平均RMSE的相对变化；右上：三seed均值与范围。\n峰时只统计各自已匹配片段，须结合漏报解读；seed范围不是置信区间。',y=.012)
        fig.subplots_adjust(left=.11,right=.975,top=.94,bottom=.14,hspace=.56,wspace=.36)
        save(fig,'05_误差收益与过程代价')
    assert all(sha(p)==h for p,h in hashes.items())
    (OUT/'图示数值核验.json').write_text(json.dumps({'passed_numeric':True,'visual_review_pending':True,'source_hashes':hashes,'figures':manifest,'date_cap':'2021-02-21','calendar_days':1089,'evaluable_days':1020,'high_days':117,'seeds':SEEDS,'arms':ARMS,'no_new_training':True,'no_curve_shift':True,'no_target_imputation':True,'metric_mean_is_average_of_per_seed_metrics':True,'source_files_unchanged':True},ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'output':str(OUT),'figures':manifest},ensure_ascii=False,indent=2))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
