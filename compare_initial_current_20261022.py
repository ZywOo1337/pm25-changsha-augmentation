"""Initial experiment versus current candidate, with explicit reference/version changes."""
from pathlib import Path
import csv,io,json,hashlib,zipfile,shutil,sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
from docx import Document
from docx.shared import Cm,Pt
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
from build_method_results_report_20261021 import font
R=Path(__file__).resolve().parent;O=R/'reports/initial_vs_current_20261022';S=R/'outputs/patent_oof_residual_shrink_20261021'
SEEDS=[42,2026,3407];KEYS=['initial_real','initial_phys','current'];LABELS=['最初未增强','最初物化约束','当前方案'];COLORS=['#858585','#b27841','#246b90'];CAP='2021-02-21'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bounded_csv(p):
    # Inspect the date field before parsing any numerical fields beyond the cap.
    with p.open(encoding='utf-8-sig') as f:
        header=f.readline();lines=[]
        assert header.split(',')[0]=='date'
        for line in f:
            date=line.partition(',')[0]
            if date>CAP:break
            lines.append(line)
    return pd.read_csv(io.StringIO(header+''.join(lines)),float_precision='round_trip')
def score(y,p):
    y=np.asarray(y);p=np.asarray(p);e=p-y;hi=y>75
    return dict(n=len(y),n_high=int(hi.sum()),rmse=float(np.sqrt(np.mean(e**2))),high=float(np.sqrt(np.mean(e[hi]**2))),r2=float(1-sum(e**2)/sum((y-y.mean())**2)))
def main():
    for name in ['', 'figures','data','qa']:(O/name).mkdir(parents=True,exist_ok=True)
    source={};p=S/'predictions_full_calendar.csv';source[str(p)]=sha(p)
    cur=pd.read_csv(p,dtype={'fold':str},float_precision='round_trip');assert cur.date.max()<=CAP
    cur=cur[(cur.fold=='2020')&(cur.arm=='G_phys_oof')].copy()
    ref=cur[cur.seed==42][['date','reference_pm25','evaluable']].sort_values('date').reset_index(drop=True)
    assert len(ref)==358 and ref.evaluable.sum()==349
    frames={};rows=[]
    for seed in SEEDS:
        paths=[R/f'outputs/full_environment_gan_20261013/fold_historical_2020/seed_{seed}/none/no_augmentation/weight_0/predictions_hgb.csv',
               R/f'outputs/class_consistency_20261013/fold_historical_2020/seed_{seed}/class_and_moments/final/predictions_hgb.csv']
        for key,p in zip(KEYS[:2],paths):
            source[str(p)]=sha(p);old=bounded_csv(p)
            a=ref.merge(old,on='date',how='left',validate='one_to_one');assert a.predicted_pm25.notna().all()
            a['key']=key;a['seed']=seed;frames[(key,seed)]=a
        a=ref.merge(cur[cur.seed==seed][['date','predicted_pm25']],on='date',validate='one_to_one');a['observed_pm25']=np.nan;a['key']='current';a['seed']=seed;frames[('current',seed)]=a
    for (key,seed),a in frames.items():
        b=a[a.evaluable];z=score(b.reference_pm25,b.predicted_pm25)
        rows.append(dict(method=key,seed=seed,reference='统一档案参考',**z))
        if key!='current':rows.append(dict(method=key,seed=seed,reference='早期原表参考',**score(b.observed_pm25,b.predicted_pm25)))
    metrics=pd.DataFrame(rows);metrics.to_csv(O/'data/共同349日_两种参考口径.csv',index=False,encoding='utf-8-sig')
    joined=pd.concat(frames.values());joined.to_csv(O/'data/共同日历_逐日逐seed.csv',index=False,encoding='utf-8-sig')
    a=frames[('initial_real',42)];valid=a.evaluable.to_numpy();delta=a.loc[valid,'observed_pm25'].to_numpy()-a.loc[valid,'reference_pm25'].to_numpy()
    refdiag={'common_days':int(valid.sum()),'calendar_days':len(ref),'high_days_current_reference':int((a.loc[valid,'reference_pm25']>75).sum()),'missing_days':int((~valid).sum()),'reference_rmse_difference':float(np.sqrt(np.mean(delta**2))),'changed_reference_days_at_1e_6':int((abs(delta)>1e-6).sum())}
    arrays={key:np.column_stack([frames[(key,s)].predicted_pm25 for s in SEEDS]) for key in KEYS}
    avgs={key:v.mean(axis=1) for key,v in arrays.items()}
    avgmetrics={key:score(ref.loc[valid,'reference_pm25'],v[valid]) for key,v in avgs.items()}
    pd.DataFrame(avgmetrics).T.to_csv(O/'data/均值预测_散点图指标.csv',encoding='utf-8-sig')
    m=metrics[metrics.reference=='统一档案参考'].groupby('method').mean(numeric_only=True)
    plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':9,'axes.titlesize':9.5,'axes.labelsize':9,'axes.unicode_minus':False,'axes.linewidth':.7,'xtick.direction':'in','ytick.direction':'in','pdf.fonttype':42,'svg.fonttype':'path'})
    def clean(ax):ax.spines[['top','right']].set_visible(False)
    with PdfPages(O/'最初与当前_对比图册.pdf') as pdf:
        def save(fig,name):
            for ext in ['png','pdf','svg']:fig.savefig(O/'figures'/f'{name}.{ext}',dpi=350)
            pdf.savefig(fig);plt.close(fig)
        fig,axes=plt.subplots(2,2,figsize=(17/2.54,6.25))
        for i,(key,label,c) in enumerate(zip(KEYS,LABELS,COLORS)):
            ax=axes.flat[i];y=ref.loc[valid,'reference_pm25'].to_numpy();yh=avgs[key][valid];hi=y>75;z=avgmetrics[key]
            ax.plot([0,300],[0,300],'--',color='#333',lw=.7)
            ax.scatter(y[~hi],yh[~hi],s=7,color='#aaa',alpha=.4,lw=0);ax.scatter(y[hi],yh[hi],s=21,facecolors='none',edgecolors=c,lw=.8)
            ax.text(.05,.97,f'$R^2$ = {z["r2"]:.3f}\nRMSE = {z["rmse"]:.3f}\n高值RMSE = {z["high"]:.3f}',transform=ax.transAxes,va='top',fontsize=8.8)
            ax.set_title(f'({chr(97+i)}) {label}',loc='left',pad=6);ax.set_xlim(0,300);ax.set_ylim(0,300);ax.set_xticks([0,75,150,225,300]);ax.set_yticks([0,75,150,225,300]);ax.set_aspect('equal')
            ax.set_xlabel('统一档案参考 / (μg·m⁻³)');ax.set_ylabel('估计浓度 / (μg·m⁻³)');clean(ax)
        ax=axes.flat[3];ax.axis('off')
        ax.text(.04,.93,'最初阶段 → 当前阶段',fontsize=11,va='top')
        ax.text(.04,.78,'共同日期：2020-03-01\n至2021-02-21，共349日\n\n三幅图均使用同一档案参考\n预测取三个seed的均值\n\n空心点：参考浓度 >75\n虚线：1∶1线\n\n当前增加了同日邻城信息\n不能将全部差异归因于GAN',fontsize=9.3,va='top',linespacing=1.45)
        fig.text(.5,.014,'早期预测未经重训；当前参考用于回算，不是最初原图的评分口径。',ha='center',fontsize=8.5,color='#555')
        fig.subplots_adjust(left=.11,right=.985,top=.94,bottom=.115,hspace=.38,wspace=.3)
        save(fig,'01_最初与当前_统一参考散点')
        dates=pd.to_datetime(ref.date)
        def series(ax,mask):
            r=ref[mask];ds=dates[mask];ok=r.evaluable.to_numpy()
            for day in ds[~ok]:ax.axvspan(day-pd.Timedelta(hours=12),day+pd.Timedelta(hours=12),color='#eee',lw=0)
            for key,c in zip(KEYS,COLORS):
                yy=avgs[key][mask].copy();yy[~ok]=np.nan;ax.plot(ds,yy,color=c,lw=1,ls='--' if key=='initial_phys' else '-')
            yy=r.reference_pm25.to_numpy(copy=True);yy[~ok]=np.nan;ax.plot(ds,yy,color='#222',lw=.9)
            ax.set_ylabel('PM₂.₅ / (μg·m⁻³)');clean(ax)
        fig=plt.figure(figsize=(17/2.54,6.9));gs=fig.add_gridspec(3,2);ax=fig.add_subplot(gs[0,:]);series(ax,np.ones(len(ref),bool));ax.set_title('(a) 共同历史时段',loc='left');ax.set_xlim(dates.min(),dates.max());ax.set_ylim(0,305);ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3));ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        for i,day in enumerate(['2021-01-05','2020-12-28','2021-01-28']):
            ax=fig.add_subplot(gs[1+i//2,i%2]);center=pd.Timestamp(day);mask=dates.between(center-pd.Timedelta(days=5),center+pd.Timedelta(days=5)).to_numpy();series(ax,mask)
            ax.axvline(center,color='#bbb',ls=':',lw=.6);ax.set_title(f'({chr(98+i)}) {day}',loc='left');ax.set_ylim(0,305 if i==0 else 180);ax.xaxis.set_major_locator(mdates.DayLocator(interval=4));ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'));ax.set_xlabel('日期（月—日）')
        ax=fig.add_subplot(gs[2,1]);ax.axis('off');handles=[Line2D([],[],color='#222',label='统一档案参考')]+[Line2D([],[],color=c,ls='--' if k=='initial_phys' else '-',label=l) for k,l,c in zip(KEYS,LABELS,COLORS)]
        ax.legend(handles=handles,loc='upper left',frameon=False);ax.text(.03,.28,'预测线为三seed均值\n缺档处断线，未平移',transform=ax.transAxes,fontsize=9,va='top')
        fig.subplots_adjust(left=.12,right=.985,top=.94,bottom=.08,hspace=.63,wspace=.36);save(fig,'02_最初与当前_过程对照')
    # Use the established report typography without overwriting the prior document.
    d=Document(R/'reports/before_after_comparison_20261022/长沙PM25优化前后对照汇报.docx')
    for child in list(d._element.body):
        if child.tag!=qn('w:sectPr'):d._element.body.remove(child)
    for rel in list(d.part.rels.values()):
        if rel.reltype.endswith('/image'):d.part.drop_rel(rel.rId)
    def p(text,small=False):
        a=d.add_paragraph();font(a.add_run(text),9 if small else 11)
        if small:a.paragraph_format.line_spacing=Pt(13)
    def h(text):
        a=d.add_paragraph(text,'Heading 1');a.paragraph_format.page_break_before=True
    def image(name,caption):
        a=d.add_paragraph();a.alignment=WD_ALIGN_PARAGRAPH.CENTER;a.paragraph_format.line_spacing=1.;a.paragraph_format.keep_with_next=True;a.add_run().add_picture(str(O/'figures'/f'{name}.png'),width=Cm(17));d.add_paragraph(caption,'Caption')
    def table(headers,rows):
        t=d.add_table(rows=1,cols=len(headers));t.autofit=False
        widths=[6.5,2,4.25,4.25]
        for col,width in zip(t.columns,widths):col.width=Cm(width)
        bd=OxmlElement('w:tblBorders')
        for edge in ['top','bottom','left','right','insideH','insideV']:
            z=OxmlElement('w:'+edge);z.set(qn('w:val'),'single');z.set(qn('w:sz'),'5');z.set(qn('w:color'),'D9D9D9');bd.append(z)
        t._tbl.tblPr.append(bd)
        mar=OxmlElement('w:tblCellMar')
        for edge in ['top','bottom','left','right']:
            z=OxmlElement('w:'+edge);z.set(qn('w:w'),'100');z.set(qn('w:type'),'dxa');mar.append(z)
        t._tbl.tblPr.append(mar)
        for i,values in enumerate([headers]+rows):
            row=t.rows[0] if i==0 else t.add_row();row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
            for j,v in enumerate(values):
                cell=row.cells[j];cell.width=Cm(widths[j]);cell.text=str(v)
                if i==0:
                    z=OxmlElement('w:shd');z.set(qn('w:fill'),'E8EEF3');cell._tc.get_or_add_tcPr().append(z)
                for a in cell.paragraphs:
                    a.alignment=WD_ALIGN_PARAGRAPH.LEFT if j==0 else WD_ALIGN_PARAGRAPH.CENTER
                    a.paragraph_format.space_after=Pt(0);a.paragraph_format.line_spacing=Pt(14)
                    for run in a.runs:font(run,9.5,i==0)
    d.add_paragraph('长沙PM25最初与当前效果对比','Title')
    p('2026年10月22日  共同历史时段回算',True)
    p('本报告比较最初图对应的未增强及原方向物化约束方案，与当前训练内校准方案。使用早期保存的历史预测，对共同日期按同一档案参考回算，展示从最初实验阶段到当前阶段的变化。')
    image('01_最初与当前_统一参考散点','图1 三个阶段的估计与统一参考。指标由各阶段三seed平均预测计算；不能与逐seed指标均值混用。')
    p('最初截图的主验证期为2022-03-01至2023-08-31，当前汇报数据截至2021-02-21。两者不能直接对比16.91与5.19。此处选择双方唯一共同且在当前访问范围内的2020历史折，未读取限制日期之后的数值。',True)
    h('相同日期的完整曲线和峰值')
    image('02_最初与当前_过程对照','图2 最初两种方案与当前方案同时展示。只展示共同日期，保留该时段内此前固定的三个峰值窗口。')
    p('当前曲线更贴近参考，但数据处理、输入信息和模型结构都发生过变化。特别是当前使用株洲、湘潭同日浓度；这些差异属于整个方案的发展，不能全部归因于GAN或物化约束。',True)
    p('2018-12-01及2019-09-21不在双方共同评价期内，未拼接到这张对比图中。2019-09-21的来源与缺档问题仍未解决。',True)
    h('全部随机种子的数值及比较边界')
    p('下表均按相同349日、同一档案参考计算，单位μg/m³；种子为42、2026、3407。它与前页“平均预测”的散点评分不同。')
    table(['方案','seed','整体RMSE','高值RMSE'],[[label,str(seed),f'{metrics[(metrics.method==k)&(metrics.seed==seed)&(metrics.reference=="统一档案参考")].iloc[0].rmse:.3f}',f'{metrics[(metrics.method==k)&(metrics.seed==seed)&(metrics.reference=="统一档案参考")].iloc[0].high:.3f}'] for k,label in zip(KEYS,LABELS) for seed in SEEDS])
    p(f'共同日历358日，其中349日可评价，{refdiag["missing_days"]}日缺档；按当前参考划分，高值日{refdiag["high_days_current_reference"]}日。早期原表与统一档案参考在共同日期中有{refdiag["changed_reference_days_at_1e_6"]}日数值不同，两参考之间RMSE为{refdiag["reference_rmse_difference"]:.3f} μg/m³。随附数据同时保留两种口径。')
    p('早期模型训练截止2020-02-29，当前折训练来源截止2020-02-22、最后标签2020-02-21，并设7天空档；训练目标、预处理和信息集合也不同。因此这是历史方案对照，不是只改变一个因素的严格消融。没有重新训练早期模型来伪装成同训练协议。')
    p('当前使用同日邻城信息，属于当天回顾估计；高拟合度不等于提前一天预报能力。历史年份已经反复用于开发，本次回算也不是新的独立验证。当前候选相对上一轮仍存在漏报及峰时退步，完整采用判断仍为否。')
    p('来源：早期full_environment_gan_20261013未增强记录、class_consistency_20261013原方向约束记录，以及当前patent_oof_residual_shrink_20261021。无新增训练、曲线平移、目标填补或原始结果改写。',True)
    doc=O/'长沙PM25最初与当前对比汇报.docx';d.save(doc)
    for path,digest in source.items():assert sha(path)==digest
    audit=dict(sources_sha256=source,reference_diagnostic=refdiag,seed_mean_metrics=m[['rmse','high']].to_dict(),scatter_mean_prediction_metrics=avgmetrics,numeric_cap=CAP,no_new_training=True,original_sources_unchanged=True,not_controlled_ablation=True,visual_review_pending=True)
    (O/'核验记录.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps({'reference':refdiag,'means':m[['rmse','high']].to_dict()},ensure_ascii=False))
if __name__=='__main__':sys.stdout.reconfigure(encoding='utf-8');main()
