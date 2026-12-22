"""A corrected, traceable briefing built only from frozen result files."""
from pathlib import Path
import json,hashlib,shutil,sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pymupdf
from docx import Document
from docx.shared import Cm,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from build_method_results_report_20261021 import font,math_nodes,formatted_math
from visualize_current_results_20261021 import style,clean,foot,BLUE,ORANGE,BLACK,GREY,PURPLE,UNIT

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'outputs/patent_aligned_reference_20261021'
SRC=BASE/'allocation_repair'
PREV=ROOT/'reports/current_results_visuals_20261021'
DIAG=ROOT/'diagnostics/result_evidence_20261021'
OUT=ROOT/'reports/verified_results_briefing_20261021'
DOC=OUT/'长沙PM25实验阶段汇报_核实版.docx'
SEEDS=[42,2026,3407]

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return pd.read_csv(p,dtype={'fold':str},float_precision='round_trip')
def js(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def main():
    OUT.mkdir(exist_ok=True)
    for sub in ['figures','data','qa']:(OUT/sub).mkdir(exist_ok=True)
    sources=[SRC/x for x in ['predictions_full_calendar.csv','pooled_metrics.csv','mean_seed_metrics.csv',
        'fold_metrics.csv','event_metrics.csv','all_qualifications.json','adoption_decision.json',
        'independent_verification.json','protocol_before_allocation.json']]
    sources += [BASE/'protocol_before_training.json',BASE/'availability.csv',
        DIAG/'包含简单对照的误差.csv',DIAG/'历史折收益分解.csv',DIAG/'verification.json',
        ROOT.parent/'样本不平衡-专利申请技术交底书0410(2).docx']
    for city in ['长沙','湘潭','株洲']:
        f=ROOT/f'data/archived_day_reference_v1_20261021/{city}.csv'
        assert pd.read_csv(f,usecols=['Date'],dtype=str).Date.max()<='2021-02-21'
        sources.append(f)
    hashes={str(p):sha(p) for p in sources}
    assert js(SRC/'independent_verification.json')['passed']
    assert not js(SRC/'adoption_decision.json')['adopt']
    pred=read(SRC/'predictions_full_calendar.csv');pool=read(SRC/'pooled_metrics.csv')
    means=read(SRC/'mean_seed_metrics.csv').set_index('arm')
    extra=read(DIAG/'包含简单对照的误差.csv').set_index('arm')
    folds=read(DIAG/'历史折收益分解.csv')
    qual=pd.DataFrame(js(SRC/'all_qualifications.json'))
    ref=pred[(pred.arm=='R22')&(pred.seed==42)].sort_values('date')
    assert ref.evaluable.sum()==1020 and len(ref)==1089 and pred.date.max()<='2021-02-21'
    max_diff=0.0
    for (seed,arm),g in pred.groupby(['seed','arm']):
        a=g[g.evaluable].sort_values('date')
        assert a.date.tolist()==ref[ref.evaluable].date.tolist()
        np.testing.assert_array_equal(a.reference_pm25,ref[ref.evaluable].reference_pm25)
        err=a.predicted_pm25.to_numpy()-a.reference_pm25.to_numpy();high=a.reference_pm25.to_numpy()>75
        saved=pool[(pool.seed==seed)&(pool.arm==arm)].iloc[0]
        for key,mask in [('rmse_all',np.ones(len(a),bool)),('rmse_high',high),('rmse_clean',~high)]:
            diff=abs(float(np.sqrt(np.mean(err[mask]**2)))-saved[key]);max_diff=max(max_diff,diff)
            assert diff<1e-10
        if arm=='R22':np.testing.assert_array_equal(g.sort_values('date').predicted_pm25,ref.predicted_pm25)
    counts=qual.groupby('route')[['old_qualified','qualified']].sum()
    assert counts.loc['phys','qualified']==5 and counts.loc['no_cov','qualified']==4
    controls=extra.copy()
    order=[('Nmean','邻城同日直接均值'),('R22','未扩充残差模型'),
        ('G_phys_slot','物化GAN 配额修复前'),('G_no_cov_pool','GAN 关闭DI/RI软损失'),
        ('G_phys_pool','GAN 开启DI/RI软损失'),('D_phys_pool','对应真实重复对照')]
    for arm,_ in order:
        if arm in means.index:
            for k in ['rmse_all','rmse_high','rmse_clean']:controls.loc[arm,k]=means.loc[arm,k]
    table_rows=[[label]+[f'{controls.loc[arm,k]:.3f}' for k in ['rmse_all','rmse_high','rmse_clean']] for arm,label in order]
    pd.DataFrame(table_rows,columns=['方案','整体RMSE','高值RMSE','普通日RMSE']).to_csv(OUT/'data/主要对照.csv',index=False,encoding='utf-8-sig')
    pool.to_csv(OUT/'data/全部逐seed指标.csv',index=False,encoding='utf-8-sig')
    qual[['fold','seed','route','old_qualified','qualified']].to_csv(OUT/'data/扩充资格.csv',index=False,encoding='utf-8-sig')
    pred.to_csv(OUT/'data/全部逐日结果_含缺档.csv',index=False,encoding='utf-8-sig')
    for name in ['历史折收益分解.csv','seed2026峰日变化.csv','零训练邻城均值_完整日历.csv']:
        shutil.copy2(DIAG/name,OUT/'data'/name)
    style()
    fig,axes=plt.subplots(1,3,figsize=(11.8,4.8),sharey=True)
    colors=[GREY,BLACK,'#84a7b7',ORANGE,BLUE,PURPLE]
    for ax,key,title in zip(axes,['rmse_all','rmse_high','rmse_clean'],['(a) 整体 1020日','(b) 高值 117日','(c) 普通日 903日']):
        allvals=[]
        for arm,_ in order:
            v=np.array([controls.loc[arm,key]]) if arm=='Nmean' else pool[pool.arm==arm].set_index('seed').loc[SEEDS,key].to_numpy()
            allvals.extend(v)
        lo,hi=min(allvals),max(allvals);span=hi-lo
        for i,((arm,label),col) in enumerate(zip(order,colors)):
            v=np.array([controls.loc[arm,key]]) if arm=='Nmean' else pool[pool.arm==arm].set_index('seed').loc[SEEDS,key].to_numpy()
            ax.hlines(i,v.min(),v.max(),color=col,lw=1.7)
            if arm not in ['Nmean','R22']:
                ax.scatter(v,i+np.array([-.08,0,.08]),s=14,color=col,alpha=.5,zorder=3)
            ax.scatter(v.mean(),i,s=42,color=col,edgecolors='white',lw=.5,zorder=4)
            ax.text(.99,i,f'{v.mean():.3f}',ha='right',va='center',color=col,transform=ax.get_yaxis_transform(),fontsize=10)
        ax.set_xlim(lo-.13*span,hi+.4*span)
        ax.axvline(controls.loc['R22',key],color='#888888',ls=':',lw=.7)
        ax.axhspan(3.55,4.45,color=BLUE,alpha=.05,lw=0)
        ax.set_ylim(5.5,-.6);ax.set_yticks(range(6));ax.tick_params(axis='y',length=0,pad=9)
        ax.set_title(title,loc='left',pad=12);ax.set_xlabel(f'RMSE / ({UNIT})');clean(ax)
    axes[0].set_yticklabels([label for _,label in order],fontsize=10)
    fig.subplots_adjust(left=.26,right=.98,top=.87,bottom=.20,wspace=.22)
    foot(fig,'基线各显示一次；GAN大点为三seed均值、横线为范围。高值阈值>75；不合格扩充集合已回退。')
    for ext in ['png','pdf','svg']:fig.savefig(OUT/f'figures/01_主要对照误差.{ext}')
    plt.close(fig)
    selected=[('02_一基线三seed',PREV/'scatter_revision_v2/02_参考值与估计值_一基线三seed'),
        ('03_完整历史时段',PREV/'03_三个历史时段逐日对照'),
        ('04_固定三个峰',PREV/'04_三个固定峰值复核'),
        ('05_扩充资格与峰时',PREV/'05_扩充资格与峰时表现'),
        ('06_收益分布',DIAG/'成果重新核查_对照与跨年稳定性'),
        ('07_双峰排序退步',DIAG/'峰时退步定位_双峰排序翻转')]
    for dest,source in selected:
        for ext in ['png','pdf','svg']:
            f=source.with_suffix('.'+ext);shutil.copy2(f,OUT/f'figures/{dest}.{ext}')
            hashes[str(f)]=sha(f)
    # A single plotting reference; no duplicated baseline panel in this bundle.
    combined=pymupdf.open()
    for file in sorted((OUT/'figures').glob('*.pdf')):
        with pymupdf.open(file) as part:combined.insert_pdf(part)
    combined.save(OUT/'当前实验结果_核实图册.pdf');combined.close()

    d=Document();s=d.sections[0]
    s.page_width=Cm(21);s.page_height=Cm(29.7)
    s.top_margin=Cm(1.8);s.bottom_margin=Cm(1.7);s.left_margin=Cm(2);s.right_margin=Cm(2)
    s.footer_distance=Cm(.7)
    for border in list(d.styles.element.xpath('.//w:pBdr')):border.getparent().remove(border)
    for name in ['Normal','Title','Subtitle','Heading 1','Heading 2','Caption']:
        st=d.styles[name];st.font.name='Times New Roman';st.font.color.rgb=RGBColor(0,0,0)
        rf=OxmlElement('w:rFonts');rf.set(qn('w:eastAsia'),'黑体' if name in ['Title','Heading 1','Heading 2'] else '宋体')
        st.element.get_or_add_rPr().append(rf)
    d.styles['Normal'].font.size=Pt(10.5)
    nf=d.styles['Normal'].paragraph_format;nf.line_spacing=Pt(17);nf.space_after=Pt(5)
    for name,size in [('Title',20),('Heading 1',14),('Heading 2',11.5)]:
        st=d.styles[name];st.font.size=Pt(size);st.font.bold=True
        st.paragraph_format.space_before=Pt(7);st.paragraph_format.space_after=Pt(7);st.paragraph_format.keep_with_next=True
    d.styles['Subtitle'].font.size=Pt(10.5);d.styles['Subtitle'].font.italic=False
    d.styles['Caption'].font.size=Pt(9);d.styles['Caption'].paragraph_format.line_spacing=Pt(13)
    footer=s.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
    font(footer.add_run('第 '),9);field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field);font(footer.add_run(' 页'),9)
    d.core_properties.title='长沙PM25实验阶段汇报';d.core_properties.author=''
    transcript=[]
    def para(text,small=False):
        p=d.add_paragraph();font(p.add_run(text),9 if small else 10.5)
        if small:p.paragraph_format.line_spacing=Pt(13)
        transcript.append(text);return p
    def head(text,level=1,new=False):
        p=d.add_paragraph(text,f'Heading {level}');p.paragraph_format.page_break_before=new
        transcript.append(text);return p
    def equation(text):
        p=d.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.line_spacing=1.0
        om=OxmlElement('m:oMath');om.extend(math_nodes(formatted_math(text)));p._p.append(om);transcript.append(text)
    def table(caption,headers,rows,widths):
        p=d.add_paragraph(caption,'Caption');p.paragraph_format.keep_with_next=True
        t=d.add_table(rows=1,cols=len(headers));t.autofit=False;t.alignment=WD_TABLE_ALIGNMENT.CENTER
        borders=OxmlElement('w:tblBorders')
        for edge in ['top','left','bottom','right','insideH','insideV']:
            e=OxmlElement('w:'+edge);e.set(qn('w:val'),'single');e.set(qn('w:sz'),'5');e.set(qn('w:color'),'D9D9D9');borders.append(e)
        t._tbl.tblPr.append(borders)
        margin=OxmlElement('w:tblCellMar')
        for edge,val in [('top',85),('bottom',85),('left',90),('right',90)]:
            e=OxmlElement('w:'+edge);e.set(qn('w:w'),str(val));e.set(qn('w:type'),'dxa');margin.append(e)
        t._tbl.tblPr.append(margin)
        for col,w in zip(t.columns,widths):col.width=Cm(w)
        for row in [headers]+rows:
            cells=t.rows[0].cells if row is headers else t.add_row().cells
            for i,v in enumerate(row):cells[i].width=Cm(widths[i]);cells[i].text=str(v)
        for ri,row in enumerate(t.rows):
            pr=row._tr.get_or_add_trPr();pr.append(OxmlElement('w:cantSplit'))
            if ri==0:pr.append(OxmlElement('w:tblHeader'))
            for ci,cell in enumerate(row.cells):
                cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
                if ri==0:
                    fill=OxmlElement('w:shd');fill.set(qn('w:fill'),'E7EDF2');cell._tc.get_or_add_tcPr().append(fill)
                for p in cell.paragraphs:
                    p.alignment=WD_ALIGN_PARAGRAPH.LEFT if ci==0 else WD_ALIGN_PARAGRAPH.CENTER
                    p.paragraph_format.space_after=Pt(0);p.paragraph_format.line_spacing=Pt(13)
                    for r in p.runs:font(r,9,ri==0)
        p=d.add_paragraph();p.paragraph_format.line_spacing=Pt(3);p.paragraph_format.space_after=Pt(2)
        transcript.extend([caption,' | '.join(headers)]+[' | '.join(map(str,r)) for r in rows])
    def picture(name,caption,width=17):
        path=OUT/f'figures/{name}.png'
        p=d.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.line_spacing=1.0
        p.paragraph_format.keep_with_next=True
        pic=p.add_run().add_picture(str(path),width=Cm(width));pic._inline.docPr.set('descr',caption)
        p=d.add_paragraph(caption,'Caption');p.paragraph_format.keep_with_next=False
        transcript.append(caption)

    # 1. Verified scope and result comparisons.
    d.add_paragraph('长沙PM25实验阶段汇报','Title')
    d.add_paragraph('方法流程  当前结果  问题复核    2026年10月21日','Subtitle')
    para('当前已跑通专利主线的扩展流程，并保留物理化学软约束及条件GAN扩充。统一日窗口参考上的高值误差有所下降，但收益集中在最早历史折，整体误差尚未优于两邻城同日浓度直接取平均；峰值时间误差也未稳定改善。当前候选未通过完整采用判据，原主模型继续保留。')
    head('一 当前结果及适用范围')
    para('研究任务是长沙当天浓度估计：使用当天本地气象与共污染物、株洲和湘潭同日PM₂.₅。完整日值需待次日00时记录可用，因此当前结果属于回顾性的当天全日估计。')
    table('表1 主要方案的同口径误差 单位 μg/m³',['方案','整体RMSE','高值RMSE','普通日RMSE'],table_rows,[8,3,3,3])
    para('物化GAN相对未扩充残差模型：整体误差下降2.79%，高值下降5.98%。相对零训练邻城均值：整体误差高0.72%，高值低7.50%，普通日误差更高。不能仅据前一组比较宣称整体方案已经占优。')
    para('统一窗口档案参考的共同评价日为1020天，其中117个高值日、903个普通日；阈值固定为PM₂.₅＞75 μg/m³。完整日历有1089天，其余69天保留不可评价标记。GAN指标先逐seed合并历史折计算，再对42、2026、3407三个seed取均值，包含资格失败后的回退。',small=True)
    para('旧原表和新档案参考是两套目标版本。旧原表1089日评分仍保留，新结果不能与旧误差直接计算提升比例。档案参考也未完成官方站点日值认证。本次整理不新增训练，不访问2021-02-21之后的数值。',small=True)

    # 2. S01-S03.
    head('二 数据处理与聚类流程',new=True)
    head('S01 统一日窗口与领域指标',2)
    para('PM₂.₅与NO₂按当日01时至次日00时的结束时标聚合，至少20个有效小时；MDA8取次日00时发布字段，并检查08—24时至少14个有效8小时字段。缺档保留NaN，不用旧目标、模型估计或插值补齐。气象沿用原表，其日窗口和上游插补范围仍未完全核实。')
    equation('WS = √(U10² + V10²)    DI = BLH × WS')
    equation('RI_proxy = NO₂日均 + O₃日最大8小时浓度')
    para('DI表示扩散条件代理。RI由NO₂日均与O₃日最大8小时浓度相加，平均算子不同，是氧化环境的统计代理，不能解释为严格化学守恒。')
    head('S02 仅在训练期拟合预处理',2)
    para('每折训练期拟合Min–Max缩放、Pearson相关筛选（绝对值≥0.3）和VIF冗余处理（＞10），强制保留DI、RI。筛选变量用于AP；下游预测器使用完整20项本地环境与2项邻城PM。这一特征分工是当前扩展。anomaly_score及长沙当日真实PM不进入预测输入。')
    head('S03 AP聚类与扩充门槛',2)
    equation('S(i,j) = exp[−(yᵢ − yⱼ)² / (2σᵧ²)] × cos(zᵢ,zⱼ)')
    para('相似度由训练PM高斯核乘归一化环境余弦相似度组成。AP偏好分位0.1、阻尼0.9；均衡性B按类样本量计算。三个折均未触发交底书B＜0.60门槛，本轮GAN为显式强制机制消融，不能称自动按原阈值启动。')
    table('表2 历史时间划分与聚类',['折','训练来源截止','评价期','类数','B值'],[
        ['2018','2018-02-21','2018-03-01—2019-02-28','26','0.7390'],
        ['2019','2019-02-21','2019-03-01—2020-02-29','28','0.7577'],
        ['2020','2020-02-22','2020-03-01—2021-02-21','32','0.7798']],[1.3,3.4,7.2,1.7,3.4])
    para('训练与评价间保留7天空档；按实际来源时刻截止，最后可用训练日标签分别为2018-02-20、2019-02-20和2020-02-21。历史评价期已反复用于开发，三个seed不能替代独立测试。',small=True)

    # 3. S04-S06.
    head('三 GAN扩充与物化约束',new=True)
    head('S04 七日条件生成及软约束',2)
    para('前7个连续完整日输入LSTM，结合AP类别、8维随机噪声和两邻城当日PM条件，联合生成18个基础变量，再重算WS、DI、RI形成21维样本。生成器隐藏维64；判别器64／64／32。20轮重建预热后80轮对抗训练，采用WGAN-LP；固定末轮检查点。')
    equation('L_phys = max(C_DI − 0.01, 0) + max(−C_RI − 0.01, 0)')
    equation('L_G = L_adv + 2L_rec + 5L_moment + 0.2L_peak + 0.2L_phys')
    para('C为用训练标准差乘积缩放的协方差：惩罚PM–DI明显正向和PM–RI明显负向。峰值项惩罚超过训练历史最高浓度；重建与矩匹配帮助保留分布。关闭组仅去掉DI/RI软损失，仍保留非负映射、峰值惩罚和相同质量验收。软方向关系不能保证单个峰顶的时间排序。')
    head('S05 类别配额与整组验收',2)
    para('固定扩充量为可用训练日数的30%，三折请求302／401／504条，按AP类逆频率分配。每个配额位置固定64个候选；检查取值、训练支持、AP类别、历史变化及区域残差范围，整组再检查完整配额、DI/RI方向、均值、类内离散度和区域协方差。')
    para('原实现会丢掉同类其他位置剩余的合格候选。本轮修为同类统筹补缺，保留原选择、不新增候选、不放宽门槛。物化合格数3/9升至5/9；剩余4组仍整组回退。未补齐类别训练最高PM均低于75，不能将其统一归因于高污染样本不足。')
    head('S06 邻城基准与局地残差',2)
    equation('bₜ = (PM湘潭,ₜ + PM株洲,ₜ) / 2    rₜ = PM长沙,ₜ − bₜ')
    equation('PM估计,ₜ = max[0, bₜ + HGB(Xₜ)]')
    para('HGB固定200轮、学习率0.05、最多15叶、L2为1。每个真实父样本及其k个衍生样本各赋1/(1+k)，同时设置相同父样本与权重的真实重复对照。本轮未用评价期网格选择扩充量。已完成18个GAN、36个HGB；本次仅复算与作图。')

    # 4. A single baseline and all GAN seeds.
    head('四 参考值与估计值的逐seed对照',new=True)
    picture('02_一基线三seed','图1 未扩充共同基线与物化GAN三个seed 各含1020个可评价日',width=16.4)
    para('未扩充模型的三个seed逐日预测最大差为0，因此基线只保留一个面板。当前HGB固定设置下，改变seed没有改变该基线输出；GAN存在训练与生成随机性，三个结果分别保留。图中RMSE均由各自预测计算，没有把seed平均曲线与逐seed指标混用。',small=True)
    para('修复后的GAN整体RMSE分别为5.448、5.391、5.463，高值RMSE为9.206、9.390、9.317。三seed汇总均改善，并不表示三个历史时段均改善。R²约0.969也不能单独证明GAN有效或数据来源已无疑点。',small=True)

    # 5. Both the full time course and concentration of benefit.
    head('五 完整时段与收益分布',new=True)
    picture('03_完整历史时段','图2 三个历史评价期逐日对照 灰带为不可评价日期')
    picture('06_收益分布','图3 简单对照与跨历史折收益分解')
    para('按逐日seed均方误差分解，最早历史折贡献整体净收益94.14%、高值净收益99.20%；2020折高值RMSE反而由7.456升至7.522。相同的6%汇总改善掩盖了时段差异，当前尚未证明跨时期稳定。',small=True)

    # 6. Disputed peak versus newly introduced rank flips.
    head('六 峰值问题的实际状态',new=True)
    picture('04_固定三个峰','图4 原先关注的三个日期 第二个日期保持缺档')
    para('第一、第三峰在旧模型中已经对齐，本轮不计为新解决。原表2019-09-21的196.04来源仍未核实；统一窗口仅有4个有效小时，无法形成完整参考。保留原值与缺档，不用预测或邻城值替换，也不宣称此峰已经修复。',small=True)
    picture('07_双峰排序退步','图5 seed2026的两处新增峰时退步')
    para('2020-12-28和2021-01-28两个过程被估成26日峰，相邻峰顶高低顺序翻转，均提前2天。seed2026另有一处改善1天，40个匹配过程的绝对峰时误差和仍从5增至8天，MAE从0.125升至0.200。三seed平均MAE为0.140天，高于基线0.125天；不是所有峰都滞后一天。',small=True)

    # 7. Honest adoption status and patent correspondence.
    head('七 遇到的问题与当前判断',new=True)
    picture('05_扩充资格与峰时','图6 扩充完整验收及峰时与过程识别')
    para('1 生成覆盖不足。物化组5/9合格，另外4组零合成样本回退。配额分配缺陷已修复，生成器在低浓度稀少类别中的候选不足尚未解决。')
    para('2 泛化与对照不足。高值收益集中在最早历史折，当前整体还未超过零训练邻城均值。E20到R22同时增加区域信息和改变残差解码，不能把这一大幅变化归因于GAN。')
    para('3 峰顶排序仍不稳。浓度小幅变化即可翻转相邻峰的高低；仅优化汇总RMSE不能保证峰时改善。漏报均值8→7.33、误报6→5.67，但时间指标仍退步，需一起报告。')
    para('4 数据证据未闭合。气象窗口、上游CTGAN拟合范围及逐格来源仍有疑点，第二峰无可靠完整参考。RI与DI保留为软代理，不能用于证明局地污染机理。')
    para('5 与交底书存在扩展差异。保留S01—S06、AP、逆频配额、时序GAN及物化软约束；新增区域条件、WGAN-LP、质量门与权重校正。本轮B未触发、扩充量固定30%，应称专利骨架的扩展机制实验。')
    para('当前不替换主模型。下一轮先解释剩余类别缺额和2020折峰顶排序退步，固定邻城均值、未扩充残差、关闭DI/RI损失及真实重复对照，再评价高值收益是否跨时段成立。历史期已多次开发，后续独立评价须先冻结方案。')
    para('追溯：主实验outputs/patent_aligned_reference_20261021；配额修复allocation_repair；补充诊断diagnostics/result_evidence_20261021。方法依据为《样本不平衡-专利申请技术交底书0410(2).docx》。本包data保留逐日与逐seed结果，qa记录来源哈希与复算。',small=True)
    d.save(DOC)
    (OUT/'汇报正文.md').write_text('\n\n'.join(transcript),encoding='utf-8')
    assert all(sha(p)==h for p,h in hashes.items())
    manifest=dict(source_hashes=hashes,source_hashes_unchanged=True,n_calendar=1089,n_evaluable=1020,n_high=117,
        date_max=pred.date.max(),seed_list=SEEDS,new_training_runs=0,metric_recalculation_max_abs_diff=max_diff,
        baseline_seed_prediction_max_abs_diff=0,qualified_physics=5,adopted=False,
        document=str(DOC),document_sha256=sha(DOC),render_visual_review='pending',
        sources_are_archive_research_reference=True,original_table_scores_replaced=False)
    (OUT/'qa/verification.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(DOC);print('Metric max difference:',max_diff)
if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
