"""Paired before/after figures and Word supplement; no new model fitting."""
from pathlib import Path
import json, hashlib, shutil, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.backends.backend_pdf import PdfPages
from docx import Document
from docx.shared import Inches, Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from build_method_results_report_20261021 import font

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'outputs/patent_oof_residual_shrink_20261021'
OUT=ROOT/'reports/before_after_comparison_20261022'
ARMS=['G_phys_raw','G_phys_oof'];SEEDS=[42,2026,3407]
COLORS=['#b27841','#246b90'];LABELS=['优化前 · 原修正','优化后 · 训练内校准']
UNIT='μg·m⁻³';W=17/2.54
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return pd.read_csv(p,dtype={'fold':str},float_precision='round_trip')
def clean(ax):ax.spines[['top','right']].set_visible(False)
def foot(fig,s,y=.012):fig.text(.5,y,s,ha='center',va='bottom',fontsize=8,linespacing=1.3,color='#555')

def main():
    for p in [OUT,OUT/'figures',OUT/'data',OUT/'qa']:p.mkdir(exist_ok=True,parents=True)
    files=[SRC/n for n in ['predictions_full_calendar.csv','pooled_metrics.csv','fold_metrics.csv','adoption_decision.json','independent_verification.json','protocol_before_training.json','alphas.json']]
    hashes={str(p):sha(p) for p in files}
    pred=read(files[0]);pred=pred[pred.arm.isin(ARMS)].copy();pred.date=pd.to_datetime(pred.date)
    assert pred.date.max()<=pd.Timestamp('2021-02-21')
    pool=read(files[1]);pool=pool[pool.arm.isin(ARMS)].copy()
    ref=pred[(pred.arm==ARMS[0])&(pred.seed==42)].sort_values('date').reset_index(drop=True)
    assert len(ref)==1089 and ref.evaluable.sum()==1020 and (ref.loc[ref.evaluable,'reference_pm25']>75).sum()==117
    diffs=[]
    for (arm,seed),g in pred.groupby(['arm','seed']):
        g=g.sort_values('date').reset_index(drop=True)
        assert g.date.equals(ref.date) and g.evaluable.equals(ref.evaluable)
        np.testing.assert_allclose(g.reference_pm25,ref.reference_pm25,equal_nan=True)
        a=g[g.evaluable];e=a.predicted_pm25.to_numpy()-a.reference_pm25.to_numpy();high=a.reference_pm25.to_numpy()>75
        row=pool[(pool.arm==arm)&(pool.seed==seed)].iloc[0]
        for k,m in [('rmse_all',np.ones(len(a),bool)),('rmse_high',high),('rmse_clean',~high)]:
            diffs.append(abs(float(np.sqrt(np.mean(e[m]**2)))-row[k]))
    assert max(diffs)<1e-10
    mean=pool.groupby('arm').mean(numeric_only=True)
    metrics=[('rmse_all','整体RMSE',UNIT),('rmse_high','高值日RMSE',UNIT),('rmse_clean','普通日RMSE',UNIT),('n_missed_events','漏报片段','个'),('n_false_predicted_events','误报片段','个'),('matched_peak_time_mae','匹配峰时MAE','天')]
    comparison=[]
    for key,label,unit in metrics:
        before=float(mean.loc[ARMS[0],key]);after=float(mean.loc[ARMS[1],key])
        comparison.append({'指标':label,'单位':unit,'优化前':before,'优化后':after,'相对变化_pct':(after/before-1)*100,'差值':after-before})
    pd.DataFrame(comparison).to_csv(OUT/'data/优化前后指标.csv',index=False,encoding='utf-8-sig')
    pool.to_csv(OUT/'data/优化前后逐seed.csv',index=False,encoding='utf-8-sig')
    pred.to_csv(OUT/'data/优化前后逐日预测_含缺档.csv',index=False,encoding='utf-8-sig')
    for p in files[2:]:shutil.copy2(p,OUT/'data'/p.name)
    plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':9,'axes.titlesize':9.5,'axes.labelsize':9,'xtick.labelsize':8.5,'ytick.labelsize':8.5,'axes.unicode_minus':False,'axes.linewidth':.7,'xtick.direction':'in','ytick.direction':'in','pdf.fonttype':42,'svg.fonttype':'path','savefig.dpi':350})
    stems=[]
    with PdfPages(OUT/'优化前后对比图册.pdf') as atlas:
        def save(fig,name):
            for ext in ['png','pdf','svg']:fig.savefig(OUT/'figures'/f'{name}.{ext}',dpi=350)
            atlas.savefig(fig);stems.append(name);plt.close(fig)
        fig,axes=plt.subplots(2,3,figsize=(W,4.6))
        for i,(ax,(key,label,unit)) in enumerate(zip(axes.flat,metrics)):
            vmax=0
            for j,arm in enumerate(ARMS):
                vals=pool[pool.arm==arm].set_index('seed').loc[SEEDS,key].to_numpy(float)
                ax.bar(j,vals.mean(),color=COLORS[j],alpha=.8,width=.52)
                ax.vlines(j,vals.min(),vals.max(),color='#333',lw=.75)
                ax.scatter(j+np.array([-.06,0,.06]),vals,s=10,edgecolor='#333',facecolor='white',lw=.4,zorder=3)
                vmax=max(vmax,vals.max());ax.text(j,vals.max(),f'{vals.mean():.3f}' if i in [0,1,2,5] else f'{vals.mean():.2f}',ha='center',va='bottom',fontsize=9,color=COLORS[j],transform=ax.transData)
            ax.set_ylim(0,vmax*1.3);ax.set_xlim(-.6,1.6);ax.set_xticks([0,1],['优化前','优化后']);ax.set_ylabel(unit,labelpad=3)
            ax.set_title(f'({chr(97+i)}) {label}',loc='left',pad=8);clean(ax)
        foot(fig,'柱为三seed均值；圆点及竖线为三个seed及其范围，非置信区间。\n峰时只统计各自匹配成功片段，需结合漏报一起解读。')
        fig.subplots_adjust(left=.095,right=.985,top=.92,bottom=.16,wspace=.48,hspace=.48)
        save(fig,'01_优化前后六项指标')

        fig,axes=plt.subplots(3,2,figsize=(W,8.25),sharex=True,sharey=True)
        for i,seed in enumerate(SEEDS):
            for j,arm in enumerate(ARMS):
                ax=axes[i,j];a=pred[(pred.arm==arm)&(pred.seed==seed)&pred.evaluable];high=a.reference_pm25>75
                ax.plot([0,300],[0,300],'--',color='#333',lw=.7)
                ax.scatter(a.loc[~high,'reference_pm25'],a.loc[~high,'predicted_pm25'],s=5,color='#a5a9ad',alpha=.4,lw=0)
                ax.scatter(a.loc[high,'reference_pm25'],a.loc[high,'predicted_pm25'],s=18,facecolors='none',edgecolors=COLORS[j],lw=.7)
                r=pool[(pool.arm==arm)&(pool.seed==seed)].iloc[0]
                ax.text(.05,.96,f'$R^2$ = {r.r2:.3f}\nRMSE = {r.rmse_all:.3f}\n高值RMSE = {r.rmse_high:.3f}',transform=ax.transAxes,va='top',fontsize=8.5,linespacing=1.25)
                ax.set_title(f'({chr(97+2*i+j)}) {"优化前" if j==0 else "优化后"} · seed {seed}',loc='left',fontsize=9.5,pad=5)
                ax.set_xlim(0,300);ax.set_ylim(0,300);ax.set_xticks([0,75,150,225,300]);ax.set_yticks([0,75,150,225,300]);ax.set_aspect('equal',adjustable='box')
                ax.set_xlabel(f'档案日均参考 / ({UNIT})',labelpad=2);ax.set_ylabel(f'估计浓度 / ({UNIT})',labelpad=2)
                ax.tick_params(labelbottom=True,labelleft=True);clean(ax)
        foot(fig,'同一行是相同seed；同一批1020日、相同坐标范围。\n空心点为117个高值日（参考 >75 μg·m⁻³），虚线为1∶1线。',y=.005)
        fig.subplots_adjust(left=.11,right=.985,top=.97,bottom=.08,hspace=.35,wspace=.24)
        save(fig,'02_同seed优化前后散点')

        def matrix(arm,r):
            a=pred[pred.arm==arm].pivot(index='date',columns='seed',values='predicted_pm25').reindex(r.date)[SEEDS].to_numpy(copy=True)
            a[~r.evaluable.to_numpy(),:]=np.nan;return a
        def series(ax,r,marks=False):
            for date in r.loc[~r.evaluable,'date']:ax.axvspan(date-pd.Timedelta(hours=12),date+pd.Timedelta(hours=12),facecolor='#ededed',lw=0,zorder=0)
            for arm,c in zip(ARMS,COLORS):
                a=matrix(arm,r);valid=r.evaluable.to_numpy();avg=np.full(len(r),np.nan);lo=avg.copy();hi=avg.copy()
                avg[valid]=a[valid].mean(axis=1);lo[valid]=a[valid].min(axis=1);hi[valid]=a[valid].max(axis=1)
                ax.fill_between(r.date,lo,hi,color=c,alpha=.15,lw=0)
                ax.plot(r.date,avg,color=c,lw=1.15,ls='--' if arm==ARMS[0] else '-',zorder=4)
            y=r.reference_pm25.to_numpy(copy=True);y[~r.evaluable.to_numpy()]=np.nan
            ax.plot(r.date,y,color='#282828',lw=.85,marker='o' if marks else None,ms=2.4,zorder=5)
            ax.set_ylabel(f'PM₂.₅ / ({UNIT})',labelpad=3);clean(ax)
        legend=[Line2D([],[],color='#282828',lw=.9,label='档案日均参考'),Line2D([],[],color=COLORS[0],ls='--',lw=1,label='优化前 · 均值'),Line2D([],[],color=COLORS[1],lw=1,label='优化后 · 均值'),Patch(facecolor='#ededed',label='不可评价日')]
        fig,axes=plt.subplots(3,1,figsize=(W,6.1))
        for i,fold in enumerate(['2018','2019','2020']):
            r=ref[ref.fold==fold];ax=axes[i];series(ax,r)
            ax.set_title(f'({chr(97+i)}) {r.date.min():%Y-%m-%d}—{r.date.max():%Y-%m-%d}',loc='left',pad=6)
            ax.set_ylim(0,305);ax.set_yticks([0,100,200,300]);ax.set_xlim(r.date.min(),r.date.max())
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3));ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        fig.legend(handles=legend,loc='upper center',bbox_to_anchor=(.54,.99),ncol=2,fontsize=9,frameon=False)
        foot(fig,'均值线：三个seed逐日预测均值；同色浅带：seed最小–最大范围。\n完整日历保留缺档并断线；不平移、不平滑。')
        fig.subplots_adjust(left=.11,right=.985,top=.86,bottom=.11,hspace=.55)
        save(fig,'03_优化前后完整曲线')

        cases=['2018-12-01','2019-09-21','2021-01-05','2020-12-28','2021-01-28']
        fig,axes=plt.subplots(3,2,figsize=(W,6.3))
        for i,day in enumerate(cases):
            center=pd.Timestamp(day);r=ref[ref.date.between(center-pd.Timedelta(days=5),center+pd.Timedelta(days=5))];ax=axes.flat[i];series(ax,r,True)
            ax.axvline(center,color='#aaa',ls=':',lw=.6);ax.set_title(f'({chr(97+i)}) {day}',loc='left',pad=5)
            ax.set_ylim(0,305 if i<3 else 180);ax.set_yticks([0,100,200,300] if i<3 else [0,60,120,180]);ax.set_xlim(r.date.min()-pd.Timedelta(hours=7),r.date.max()+pd.Timedelta(hours=7))
            ax.xaxis.set_major_locator(mdates.DayLocator(interval=4));ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'));ax.set_xlabel('日期（月—日）',labelpad=2)
            if i==1:
                assert not r.loc[r.date==center,'evaluable'].iloc[0]
                ax.plot(center,196.0421584685,'x',color='#a23f38',ms=6)
                ax.annotate('原表196.04\n来源未明；缺档',xy=(center,196.0421584685),xytext=(.04,.96),textcoords='axes fraction',va='top',fontsize=8.5,color='#a23f38',arrowprops={'arrowstyle':'-','lw':.6,'color':'#a23f38'})
        axes.flat[-1].axis('off');axes.flat[-1].legend(handles=legend,loc='upper left',frameon=False,fontsize=9)
        axes.flat[-1].text(.03,.25,'线为三个seed的均值\n浅带为范围，非置信区间',transform=axes.flat[-1].transAxes,fontsize=8.5,va='top',linespacing=1.4)
        foot(fig,'五个固定案例全部保留；前三图与后两图纵轴范围不同。\n第二个争议峰缺少合格日参考，不能认定问题已解决。',y=.008)
        fig.subplots_adjust(left=.11,right=.985,top=.955,bottom=.11,hspace=.57,wspace=.28)
        save(fig,'04_固定峰值优化前后')

    d=Document();s=d.sections[0];s.page_width=Inches(8.5);s.page_height=Inches(11)
    s.top_margin=Cm(1.6);s.bottom_margin=Cm(1.6);s.left_margin=Cm(2);s.right_margin=Cm(2);s.footer_distance=Cm(.7)
    for name in ['Normal','Title','Heading 1','Caption']:
        st=d.styles[name];st.font.name='Times New Roman';st.font.color.rgb=RGBColor(0,0,0);st.font.size=Pt(11 if name=='Normal' else 9 if name=='Caption' else 18 if name=='Title' else 14)
        st.font.bold=name in ['Title','Heading 1'];rf=OxmlElement('w:rFonts');rf.set(qn('w:eastAsia'),'黑体' if name in ['Title','Heading 1'] else '宋体');st.element.get_or_add_rPr().append(rf)
        st.paragraph_format.line_spacing=Pt(17 if name=='Normal' else 13 if name=='Caption' else 23);st.paragraph_format.space_after=Pt(6)
    for z in list(d.styles.element.xpath('.//w:pBdr')):z.getparent().remove(z)
    footer=s.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER;fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');footer._p.append(fld)
    def p(t,small=False):
        a=d.add_paragraph();font(a.add_run(t),9 if small else 11)
        if small:a.paragraph_format.line_spacing=Pt(13)
    def h(t):
        a=d.add_paragraph(t,'Heading 1');a.paragraph_format.page_break_before=True
    def image(stem,caption,width=17):
        a=d.add_paragraph();a.alignment=WD_ALIGN_PARAGRAPH.CENTER;a.paragraph_format.line_spacing=1.;a.paragraph_format.keep_with_next=True
        a.add_run().add_picture(str(OUT/'figures'/f'{stem}.png'),width=Cm(width));d.add_paragraph(caption,'Caption')
    def table(headers,rows,widths):
        t=d.add_table(rows=1,cols=len(headers));t.autofit=False;t.alignment=WD_TABLE_ALIGNMENT.CENTER
        bd=OxmlElement('w:tblBorders')
        for edge in ['top','bottom','left','right','insideH','insideV']:
            z=OxmlElement('w:'+edge);z.set(qn('w:val'),'single');z.set(qn('w:sz'),'5');z.set(qn('w:color'),'D9D9D9');bd.append(z)
        t._tbl.tblPr.append(bd)
        mar=OxmlElement('w:tblCellMar')
        for edge in ['top','bottom','left','right']:
            z=OxmlElement('w:'+edge);z.set(qn('w:w'),'90');z.set(qn('w:type'),'dxa');mar.append(z)
        t._tbl.tblPr.append(mar)
        for c,w in zip(t.columns,widths):c.width=Cm(w)
        for i,values in enumerate([headers]+rows):
            row=t.rows[0] if i==0 else t.add_row();row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
            for j,v in enumerate(values):
                cell=row.cells[j];cell.width=Cm(widths[j]);cell.text=str(v);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
                if i==0:
                    z=OxmlElement('w:shd');z.set(qn('w:fill'),'E8EEF3');cell._tc.get_or_add_tcPr().append(z)
                for a in cell.paragraphs:
                    a.alignment=WD_ALIGN_PARAGRAPH.LEFT if j==0 else WD_ALIGN_PARAGRAPH.CENTER;a.paragraph_format.space_after=Pt(0);a.paragraph_format.line_spacing=Pt(13)
                    for r in a.runs:font(r,9.5,i==0)
    d.add_paragraph('长沙PM25优化前后对照','Title')
    p('2026年10月22日  同一数据版本  相同日期与随机种子',True)
    p('优化前为物化GAN原修正，优化后为同一模型的训练内残差校准。两者复用相同合成库与外层估计器，仅改变修正强度。本轮整体误差下降，但高值误差基本持平，漏报和峰时退步，未通过采用判据。')
    image(stems[0],'图1 优化前后六项指标。均包含不合格生成库回退；数值越低越好。')
    table(['指标','优化前','优化后','变化'],[[r['指标'],f'{r["优化前"]:.3f}',f'{r["优化后"]:.3f}',f'{r["相对变化_pct"]:+.2f}%'] for r in comparison],[6.5,3.5,3.5,3.5])
    p('评价1020日：高值117日、普通日903日，阈值为参考PM₂.₅＞75 μg/m³。RMSE单位μg/m³；峰时单位天。事件统计为48个可观察片段，含4个边界删失片段。指标先逐seed合并历史折计算，再取三seed均值。',True)
    h('同一随机种子的散点对照')
    image(stems[1],'图2 左列优化前，右列优化后；每一行对应同一seed。各面板采用完全相同的1020日参考和坐标范围。')
    h('完整历史时段的曲线对照')
    image(stems[2],'图3 同日对照，无事后平移。均值曲线不等于先逐seed评分后平均的RMSE。')
    folds=read(SRC/'fold_metrics.csv');foldmean=folds[folds.arm.isin(ARMS)].groupby(['fold','arm']).mean(numeric_only=True)
    table(['历史折','整体RMSE 前→后','高值RMSE 前→后'],[[f]+[f'{foldmean.loc[(f,ARMS[0]),k]:.3f} → {foldmean.loc[(f,ARMS[1]),k]:.3f}' for k in ['rmse_all','rmse_high']] for f in ['2018','2019','2020']],[3,7,7])
    p('2019折高值误差上升，2020折整体及高值误差均上升，不能概括为各年全面改善。任务为当天浓度回顾估计，使用同日邻城浓度；历史年份反复用于开发，不属于独立泛化确认。',True)
    h('固定峰值窗口的曲线对照')
    image(stems[3],'图4 优化前后在相同窗口内叠加，三seed均保留在均值和范围中；逐seed数值随图包提供。')
    p('第一、第三个原始峰此前已对齐，不计为本轮新解决。2019-09-21原表196.04来源未明，统一日窗口仅4个有效小时，不能构成合格日均参考；缺口保留，未替换成预测值。')
    p('优化后新增7次未匹配（seed×片段），涉及3个日期，恢复检出0次。其中6次是收缩后低于75；另1次是谷值升高导致预测过程合并。因此平均误差改善并不代表峰值识别改善。',True)
    p('来源：patent_oof_residual_shrink_20261021。数值截至2021-02-21；保留1089日日历中的69个缺档。两版均使用统一日窗口档案研究参考，非官方认证日均。无新增训练或数据改写。',True)
    doc=OUT/'长沙PM25优化前后对照汇报.docx';d.save(doc)
    for name,digest in hashes.items():assert sha(name)==digest
    record={'numerical_check_passed':True,'source_hashes':hashes,'rmse_max_difference':max(diffs),'before_arm':ARMS[0],'after_arm':ARMS[1],'same_dates_and_seeds':True,'n':1020,'high_n':117,'calendar_n':1089,'seeds':SEEDS,'no_new_training':True,'no_source_mutation':True,'word_sha256':sha(doc),'visual_review_pending':True,'figures':stems}
    (OUT/'核验记录.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'output':str(OUT),'figures':len(stems),'maxdiff':max(diffs)},ensure_ascii=False))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
