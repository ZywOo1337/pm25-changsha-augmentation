"""Create a factual visual briefing from the completed frozen experiment only."""
from pathlib import Path
import hashlib, json, shutil, sys
import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Cm, Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from build_method_results_report_20261021 import font, math_nodes, formatted_math, msub, mfrac, msup

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'outputs/patent_oof_residual_shrink_20261021'
OUT=ROOT/'reports/latest_visual_report_20261021'
DOC=OUT/'长沙PM25实验可视化汇报_真实结果版.docx'
SEEDS=[42,2026,3407]

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def read(p): return pd.read_csv(p,dtype={'fold':str},float_precision='round_trip')

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    for name in ['data','qa']:(OUT/name).mkdir(exist_ok=True)
    sources=[SRC/n for n in ['predictions_full_calendar.csv','pooled_metrics.csv','mean_seed_metrics.csv',
        'fold_metrics.csv','event_metrics.csv','alphas.json','fixed_dates_all_seeds.csv',
        'highest_peaks_all_seeds.csv','protocol_before_training.json','adoption_decision.json',
        'independent_verification.json','delivery_verification.json','coefficients_frozen_before_evaluation.json']]
    sources += [SRC/'report'/n for n in ['本轮结论.md','新增漏报_全部seed.csv','相同已匹配过程_峰时对照.csv',
        '收益归因_相同比较口径.csv','分历史折误差.csv']]
    method_sources=[ROOT/'outputs/patent_aligned_reference_20261021/protocol_before_training.json',
        ROOT/'outputs/patent_aligned_reference_20261021/allocation_repair/protocol_before_allocation.json',
        ROOT/'outputs/patent_aligned_reference_20261021/allocation_repair/all_qualifications.json',
        ROOT.parent/'样本不平衡-专利申请技术交底书0410(2).docx']
    hashes={str(p):sha(p) for p in sources}
    hashes.update({str(p):sha(p) for p in method_sources})
    assert js(SRC/'independent_verification.json')['passed']
    assert not js(SRC/'adoption_decision.json')['adopt']
    pred=read(SRC/'predictions_full_calendar.csv');pool=read(SRC/'pooled_metrics.csv')
    assert pred.date.max()<='2021-02-21'
    ref=pred[(pred.arm=='Nmean')&(pred.seed==42)].sort_values('date')
    assert len(ref)==1089 and ref.evaluable.sum()==1020
    assert (ref.loc[ref.evaluable,'reference_pm25']>75).sum()==117
    maxdiff=0.;recalc=[]
    for (arm,seed),g in pred.groupby(['arm','seed']):
        g=g.sort_values('date');a=g[g.evaluable]
        assert a.date.tolist()==ref.loc[ref.evaluable,'date'].tolist()
        np.testing.assert_array_equal(a.reference_pm25,ref.loc[ref.evaluable,'reference_pm25'])
        e=a.predicted_pm25.to_numpy()-a.reference_pm25.to_numpy();hi=a.reference_pm25.to_numpy()>75
        row={'arm':arm,'seed':int(seed),'n':len(a),'n_high':int(hi.sum())}
        stored=pool[(pool.arm==arm)&(pool.seed==seed)].iloc[0]
        for k,m in [('rmse_all',np.ones(len(a),bool)),('rmse_high',hi),('rmse_clean',~hi)]:
            row[k]=float(np.sqrt(np.mean(e[m]**2)));diff=abs(row[k]-stored[k]);maxdiff=max(maxdiff,diff);assert diff<1e-10
        recalc.append(row)
    means=pool.groupby('arm').mean(numeric_only=True)
    alphas=js(SRC/'alphas.json')
    folds=read(SRC/'report/分历史折误差.csv').set_index(['fold','arm'])
    for p in sources:shutil.copy2(p,OUT/'data'/p.name)
    for p in method_sources[:-1]:shutil.copy2(p,OUT/'data'/('前阶段_'+p.name))
    pd.DataFrame(recalc).to_csv(OUT/'data/汇报重新复算_逐seed.csv',index=False,encoding='utf-8-sig')

    d=Document();s=d.sections[0]
    s.page_width=Inches(8.5);s.page_height=Inches(11)
    s.top_margin=Cm(1.7);s.bottom_margin=Cm(1.7);s.left_margin=Cm(2);s.right_margin=Cm(2)
    s.footer_distance=Cm(.7)
    for border in list(d.styles.element.xpath('.//w:pBdr')):border.getparent().remove(border)
    for name in ['Normal','Title','Subtitle','Heading 1','Heading 2','Caption']:
        st=d.styles[name];st.font.name='Times New Roman';st.font.color.rgb=RGBColor(0,0,0)
        rf=OxmlElement('w:rFonts');rf.set(qn('w:eastAsia'),'黑体' if name in ['Title','Heading 1','Heading 2'] else '宋体')
        st.element.get_or_add_rPr().append(rf)
    d.styles['Normal'].font.size=Pt(11)
    fmt=d.styles['Normal'].paragraph_format;fmt.line_spacing=Pt(17.5);fmt.space_after=Pt(6)
    for name,size in [('Title',20),('Heading 1',14),('Heading 2',11.5)]:
        st=d.styles[name];st.font.size=Pt(size);st.font.bold=True
        st.paragraph_format.space_before=Pt(7);st.paragraph_format.space_after=Pt(7);st.paragraph_format.keep_with_next=True
    d.styles['Subtitle'].font.size=Pt(10.5);d.styles['Subtitle'].font.italic=False
    d.styles['Caption'].font.size=Pt(9);d.styles['Caption'].paragraph_format.line_spacing=Pt(13)
    footer=s.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
    font(footer.add_run('第 '),9);fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');footer._p.append(fld);font(footer.add_run(' 页'),9)
    d.core_properties.title='长沙PM25实验可视化汇报';d.core_properties.author=''
    transcript=[]
    def p(text,small=False):
        para=d.add_paragraph();font(para.add_run(text),9 if small else 11)
        if small:para.paragraph_format.line_spacing=Pt(13)
        transcript.append(text);return para
    def h(text,level=1,new=False):
        para=d.add_paragraph(text,f'Heading {level}');para.paragraph_format.page_break_before=new
        transcript.append('\n'+text);return para
    def eq(value,label):
        para=d.add_paragraph();para.alignment=WD_ALIGN_PARAGRAPH.CENTER;para.paragraph_format.line_spacing=1.0
        om=OxmlElement('m:oMath');om.extend(math_nodes(value));para._p.append(om);transcript.append(label)
    def tbl(caption,headers,rows,widths):
        para=d.add_paragraph(caption,'Caption');para.paragraph_format.keep_with_next=True
        t=d.add_table(rows=1,cols=len(headers));t.autofit=False;t.alignment=WD_TABLE_ALIGNMENT.CENTER
        borders=OxmlElement('w:tblBorders')
        for edge in ['top','left','bottom','right','insideH','insideV']:
            z=OxmlElement('w:'+edge);z.set(qn('w:val'),'single');z.set(qn('w:sz'),'5');z.set(qn('w:color'),'D9D9D9');borders.append(z)
        t._tbl.tblPr.append(borders)
        mar=OxmlElement('w:tblCellMar')
        for edge,v in [('top',100),('bottom',100),('left',100),('right',100)]:
            z=OxmlElement('w:'+edge);z.set(qn('w:w'),str(v));z.set(qn('w:type'),'dxa');mar.append(z)
        t._tbl.tblPr.append(mar)
        for col,w in zip(t.columns,widths):col.width=Cm(w)
        for ri,values in enumerate([headers]+rows):
            row=t.rows[0] if ri==0 else t.add_row();pr=row._tr.get_or_add_trPr();pr.append(OxmlElement('w:cantSplit'))
            if ri==0:pr.append(OxmlElement('w:tblHeader'))
            for ci,val in enumerate(values):
                cell=row.cells[ci];cell.width=Cm(widths[ci]);cell.text=str(val);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
                if ri==0:
                    z=OxmlElement('w:shd');z.set(qn('w:fill'),'E8EEF3');cell._tc.get_or_add_tcPr().append(z)
                for para in cell.paragraphs:
                    para.alignment=WD_ALIGN_PARAGRAPH.LEFT if ci==0 else WD_ALIGN_PARAGRAPH.CENTER
                    para.paragraph_format.space_after=Pt(0);para.paragraph_format.line_spacing=Pt(13.5)
                    for r in para.runs:font(r,9.5,ri==0)
        para=d.add_paragraph();para.paragraph_format.line_spacing=Pt(3);para.paragraph_format.space_after=Pt(3)
        transcript.extend([caption,' | '.join(headers)]+[' | '.join(map(str,r)) for r in rows])
    def fig(stem,caption,width=17):
        path=OUT/'figures'/f'{stem}.png'
        if '--text-only' in sys.argv:
            p('[图位] '+caption,True);return
        para=d.add_paragraph();para.alignment=WD_ALIGN_PARAGRAPH.CENTER;para.paragraph_format.line_spacing=1.0
        para.paragraph_format.space_after=Pt(3);para.paragraph_format.keep_with_next=True
        pic=para.add_run().add_picture(str(path),width=Cm(width));pic._inline.docPr.set('descr',caption)
        para=d.add_paragraph(caption,'Caption');transcript.append(caption)

    # Page 1: conclusions and exact matched-cohort comparisons.
    d.add_paragraph('长沙PM25实验可视化汇报','Title')
    d.add_paragraph('当前方法  核验结果  尚未解决的问题    2026年10月21日','Subtitle')
    p('本轮训练内残差校准降低了整体和普通日误差，高值误差基本持平，同时增加了污染片段漏报和峰值时间误差。新候选未通过预先规定的完整采用判据，原主模型保留。')
    h('一 当前结果')
    order=[('Nmean','邻城同日均值'),('R22_raw','未扩充 原修正'),('G_phys_raw','物化GAN 原修正'),('R22_oof','未扩充 训练内校准'),('G_phys_oof','物化GAN 训练内校准')]
    tbl('表1 同一批日期上的浓度误差 单位 μg/m³',['方案','整体RMSE','高值RMSE','普通日RMSE'],
        [[label]+[f'{means.loc[a,k]:.3f}' for k in ['rmse_all','rmse_high','rmse_clean']] for a,label in order],[8,3,3,3])
    p('相对上一轮物化GAN，整体RMSE下降4.47%，普通日下降6.86%；高值由9.304变为9.313，增加0.10%。匹配峰时MAE由0.140增至0.174天，平均漏报由7.33增至9.67个片段。不能把平均误差下降写成峰值问题已经解决。')
    p('相对零训练的邻城均值，新候选整体、高值和普通日RMSE分别下降3.78%、7.41%和1.44%。相同校准下，物化GAN相对未扩充模型的额外改善为1.59%、3.25%和0.59%；校准收益与GAN收益应分开汇报。')
    h('评价口径',2)
    p('共同可评价日期1020天，其中高值日117天、普通日903天；高值固定定义为参考PM₂.₅＞75 μg/m³。完整日历1089天，69天保留不可评价标记。表中指标先按seed合并三个历史时段评分，再对42、2026、3407取均值。seed范围表示随机种子差异，不是置信区间。')
    p('当前任务是利用长沙当天环境及株洲、湘潭同日PM₂.₅估计长沙全日浓度。它属于回顾性的当天估计，完整日值需待次日00时记录可用；这些结果不能直接表述为提前一天预报能力。')
    p('本次汇报仅读取冻结结果并复算作图，没有新增训练、补造数据、平移曲线或删除不利案例。最近一轮实验实际新增9个训练内HGB，新增GAN为0。',True)

    # Page 2: data and patent preprocessing.
    h('二 数据处理与专利流程',new=True)
    h('S01 统一日窗口及领域指标',2)
    p('长沙、湘潭、株洲的PM₂.₅与NO₂由小时档案按当日01时至次日00时的结束时标聚合，至少20个有效小时。MDA8取次日00时发布字段，并要求08—24时至少14个有效8小时字段。缺失目标保留为空，不用旧表值或模型估计补齐。档案日值是研究参考，尚非经过官方认证的日均观测。')
    eq(formatted_math('WS ='), 'WS = sqrt(U10² + V10²); DI = BLH × WS')
    eq(formatted_math('RI_proxy'), 'RI_proxy = NO₂日均 + O₃日最大8小时浓度')
    p('气象仍沿用原表，其日窗口和上游CTGAN插补拟合范围未完全核实。RI把两个不同平均算子的浓度相加，只能作为统计代理；DI使用日气象计算，也不等同于小时BLH×风速再求日均。')
    h('S02 训练期缩放与筛选',2)
    p('仅用训练期拟合Min–Max缩放、相关筛选（|r|≥0.3）和VIF冗余处理（＞10），强制保留DI与RI。筛选结果用于AP聚类；下游估计器使用20项本地环境变量与2项同日邻城PM。长沙当日真实PM和anomaly_score不作为推理输入。')
    h('S03 AP聚类与触发条件',2)
    p('使用训练PM高斯相似度与环境余弦相似度的乘积进行AP聚类。三折分别得到26、28、32类，均衡性B为0.739、0.758、0.780，均未低于交底书0.60门槛。因此当前扩充属于保留专利框架的强制机制消融，不能称为按原门槛自动触发。')
    tbl('表2 历史时间划分',['折','训练来源截止','评价日期','有效日'],[
        ['2018','2018-02-21','2018-03-01 至 2019-02-28','328'],
        ['2019','2019-02-21','2019-03-01 至 2020-02-29','343'],
        ['2020','2020-02-22','2020-03-01 至 2021-02-21','349']],[1.4,3.5,10,2.1])
    p('训练与评价间保留7天空档，并按日窗口实际来源时刻截断。三个训练集的最后标签日分别为2018-02-20、2019-02-20和2020-02-21。本报告没有读取或评价2021-02-21之后的数值，外层测试保持未使用。',True)

    # Page 3: GAN preservation and new decoder.
    h('三 GAN扩充及本轮校准',new=True)
    h('S04 条件生成与物化软约束',2)
    p('七日连续历史输入LSTM，结合AP类别、随机噪声与两邻城同日PM条件，联合生成18项基础变量，再重算WS、DI、RI。已有GAN采用20轮重建预热和80轮WGAN-LP训练，使用固定末轮模型；本轮直接复用。')
    eq(formatted_math('L_phys'), 'L_phys = max(C_DI − 0.01,0) + max(−C_RI − 0.01,0)')
    p('C为用训练标准差乘积缩放的协方差。软损失惩罚PM与DI明显同向、与RI明显反向，另保留重建、矩匹配和峰值上界项。这些统计方向偏好不保证单个峰顶的位置；关闭组只去掉DI/RI软损失，仍保留其余损失和同样的质量验收。')
    h('S05 配额及生成库验收',2)
    p('固定扩充量为训练日数30%，按AP类逆频率分配302／401／504条；每个配额位置固定64个候选，同类剩余合格候选用于补缺。物化库仅5/9通过整组验收，失败的4组全部回退未扩充模型。父样本及其k个子样本各赋1/(1+k)，保留每个父样本的总权重。')
    p('该权重使生成样本增加类内变化，但没有增加相应AP类的总有效权重。稀有AP类也不等于高污染类；合成行数不能当作新增独立污染过程。',True)
    h('S06 邻城基准与训练内残差校准',2)
    eq(formatted_math('bₜ'), 'b_t = (PM湘潭,t + PM株洲,t)/2; r_t = PM长沙,t − b_t')
    eq([msub('ŷ','t'),' = max(0, ',msub('b','t'),' + α·HGB(',msub('X','t'),'))'], 'yhat_t = max(0, b_t + alpha*HGB(X_t))')
    p('HGB学习长沙相对邻城均值的局地残差。每个外层训练期末尾365个日历日分成3个连续块，只用更早真实行产生时间留出预测q。按下式确定修正强度，三个系数在历史评价前冻结，并给各方案和全部seed共用。')
    eq(['α = clip(',mfrac(['Σ ',msub('r','t'),msub('q','t')],['Σ ',msup(msub('q','t'),'2')]),', 0, 1)'], 'alpha = clip(sum(r*q)/sum(q²),0,1)')
    tbl('表3 训练内校准系数',['历史折','α','留出有效日','其中高值日'],
        [[f,f'{v["alpha"]:.3f}',str(v['n_oof']),str(v['n_oof_high'])] for f,v in alphas.items()],[4.5,3.5,4.5,4.5])
    p('原修正对应α=1，邻城均值对应α=0。内层不带入全训练期的GAN或AP；本轮共拟合9个真实样本HGB。校准后内层拟合误差不能作为独立验证成绩。',True)

    # Page 4: all methods, no selective reporting.
    h('四 全部方案的浓度误差',new=True)
    fig('01_九组方案误差','图1 九组方案的同口径RMSE。均为1020个共同日期，包含生成库资格失败后的回退。')
    p('“原修正”与“训练内校准”使用相同的外层模型和合成库，仅改变局地残差的修正强度。未扩充模型校准后整体RMSE也从5.589降至5.275，说明这部分收益不能归给GAN。')
    tbl('表4 新物化GAN相对不同对照的RMSE变化',['比较对照','整体','高值','普通日'],[
        ['邻城同日均值','−3.78%','−7.41%','−1.44%'],
        ['未扩充 同样校准','−1.59%','−3.25%','−0.59%'],
        ['关闭DI/RI损失 同样校准','−1.01%','−2.44%','−0.14%'],
        ['真实重复 同样校准','−0.60%','−2.33%','+0.45%']],[8,3,3,3])
    p('负值表示误差下降。开启与关闭软损失的比较还包含生成库通过资格与回退的差异，不能解读为纯粹的物化梯度效应。相对真实重复对照，普通日误差略高，不能只汇报有利指标。',True)

    # Page 5: all seeds, one common baseline.
    h('五 参考浓度与估计浓度',new=True)
    fig('04_共同基线与新GAN散点','图2 邻城均值与训练内校准物化GAN的逐seed散点。各面板均含1020日；空心点为117个高值日。')
    p('共同基线只画一次，三个GAN结果分别展示。虚线为1∶1线，所有面板采用相同坐标范围。各面板的R²与RMSE由该面板实际预测计算，不以三个seed的平均曲线代替。')
    tbl('表5 新物化GAN的三个随机种子 单位 μg/m³',['seed','整体RMSE','高值RMSE','普通日RMSE'],
        [[str(seed)]+[f'{pool[(pool.arm=="G_phys_oof")&(pool.seed==seed)].iloc[0][k]:.3f}' for k in ['rmse_all','rmse_high','rmse_clean']] for seed in SEEDS],[4,4.4,4.3,4.3])
    p('较高R²首先需要结合邻城同日均值这一强对照理解。该结果支持当前历史样本上的拟合表现，但不能单凭散点紧贴对角线排除选择偏差、上游处理问题或过拟合。',True)

    # Page 6: full histories and year-dependent effects.
    h('六 完整历史时段与跨年差异',new=True)
    fig('02_三个历史时段完整曲线','图3 三个历史时段的完整日历对照。灰带为不可评价日，曲线在缺档处断开；GAN曲线为三个seed预测的算术均值。')
    tbl('表6 原物化GAN → 校准物化GAN的RMSE 单位 μg/m³',['折','整体','高值','普通日'],[
        [f]+[f'{folds.loc[(f,"G_phys_raw"),k]:.3f} → {folds.loc[(f,"G_phys_oof"),k]:.3f}' for k in ['rmse_all','rmse_high','rmse_clean']] for f in ['2018','2019','2020']],[2,5,5,5])
    p('2018折整体误差改善较多；2019折高值误差上升；2020折三类误差均上升。合并成绩改善不能改写为逐年稳定改善。图中的平均预测曲线用于展示走势，表中数值是逐seed评分后的均值，两者不是同一统计量。',True)

    # Page 7: fixed examples including unresolved disputed reference.
    h('七 固定峰值案例',new=True)
    fig('03_固定五个峰值案例','图4 五个固定案例均保留。蓝色线分别为新物化GAN的三个seed，原物化GAN用均值线作对照。')
    p('2018-12-01和2021-01-05两个原始案例在此前已经对齐，不能算作本轮新解决。另保留2020-12-28与2021-01-28两个双峰案例，用于检查峰顶排序变化。')
    p('2019-09-21原表数值为196.04 μg/m³，但其来源标记和预处理脚本缺失；统一日窗口档案仅有4个有效小时，不能构成合格日均参考。图中保留红色原表标记与参考缺口，不用小时不足的均值、邻城值或预测值替换。该峰仍未解决。')
    p('旧原表和当前档案参考属于不同目标版本，日期数也不同。此前旧表误差与本报告误差不能直接相减并称作算法提升。',True)

    # Page 8: negative consequences and event-level interpretation.
    h('八 过程识别的退步',new=True)
    fig('05_误差收益与过程代价','图5 相对原物化GAN的收益与代价。峰时只在各自匹配成功的片段上统计，必须结合漏报解读。')
    p('三个seed合计新增7次未匹配，恢复检出0次；这是“seed×片段”次数，涉及3个独立峰值日期。2019-10-22和2020-03-23在三个seed中均由略高于75变为低于75，共6次。')
    p('另1次为seed 3407的2019-12-27：当天估计由91.72升至97.69，并未低于阈值；但次日谷值由74.58升至75.72，将两个预测过程连在一起。一一匹配只能分配给其中一个观测过程，因此27日被计为未匹配。这属于过程合并，不能说成当天浓度低估。')
    p('在两方法都匹配成功的共同片段上，峰时MAE依次为：seed 42，0.128→0.154天；seed 2026，0.211→0.211天；seed 3407，0.105→0.158天。固定匹配集合后仍没有峰时改善证据。',True)

    # Page 9: limits, exact adoption status and traceability.
    h('九 当前判断与结果核验',new=True)
    h('采用判据',2)
    tbl('表7 预先规定的主要检查',['检查项','结果'],[
        ['相对邻城均值的整体与普通日误差不升','三个seed通过'],
        ['相对邻城均值的高值误差至少下降5%','三个seed通过'],
        ['相对原未扩充模型的峰时与漏报不退步','三个seed均未通过'],
        ['所有物化扩充库通过整组资格','5/9通过 未满足'],
        ['最终采用','否 保留原主模型']],[12,5])
    p('本轮说明局地残差的完整修正有时会损害区域基准，适当收缩能降低平均浓度误差；同时，统一缩小修正强度会压低部分临界高值，或抬高谷值而合并过程。当前方法还不能兼顾幅度误差与峰时、检出率。')
    h('仍然影响结论的问题',2)
    p('历史年份已多次用于分析和选择方案，本轮属于探索性比较，三个随机种子不能替代独立测试。上游气象插补范围及日期窗口仍待追溯；第二个争议峰缺少合格日参考。当前高R²不能消除这些限制，也不能证明GAN本身带来同等幅度的提升。')
    p('专利中的DI/RI、AP分类和GAN扩充已保留，但本实验采用强制扩充、固定30%配额、邻城残差及训练内校准等扩展。结果应按实际实现描述；残差建模、条件GAN和收缩校准均为已有技术，尚不能据此宣称新的算法或稳定的物化机制优势。')
    h('核验与可追溯材料',2)
    p('已有独立核验重放了9个内层模型、36个既有外层模型和81个“折×seed×方案”结果，预测重放差为0。本次另从逐日文件重新计算27组整体／高值／普通日RMSE，与保存指标一致；69个缺档日及所有不合格库的回退均保留。')
    p('事件指标遵循冻结的分段与一一匹配定义：缺档会切断过程，共有48个可观察片段，含4个边界删失片段。因此片段漏报与峰时MAE不是全时段完整污染过程的无偏估计。')
    p('结果来源：outputs/patent_oof_residual_shrink_20261021。随附data保存逐日预测、逐seed指标、历史折指标、峰值案例、训练协议、冻结系数、采用判断及独立核验。所有图由这些冻结数据生成；来源哈希及汇报复算记录见report_verification.json。',True)
    p('如继续优化，应先用训练期检验阈值附近与双峰过程的残差变化，再冻结改动并评价。不能按本轮评价峰顶选择系数、挑选seed或人工调高曲线。本报告未启动新的实验。',True)

    (OUT/'汇报正文_可核对.txt').write_text('\n\n'.join(transcript),encoding='utf-8')
    if '--text-only' not in sys.argv:d.save(DOC)
    for path,digest in hashes.items():assert sha(path)==digest
    receipt={'source_numeric_cap':'2021-02-21','new_training_for_report':0,'cohort':{'calendar_n':1089,'n':1020,'high_n':117,'missing_n':69},
        'recomputed_seed_arm_groups':len(recalc),'rmse_max_abs_difference':maxdiff,'source_hashes':hashes,'sources_unchanged':True,
        'adopt':False,'docx':str(DOC),'docx_sha256':sha(DOC) if DOC.exists() else None,'visual_qa_pending':True}
    (OUT/'report_verification.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'docx':str(DOC),'text_only':'--text-only' in sys.argv,'groups':len(recalc),'maxdiff':maxdiff},ensure_ascii=False))

if __name__=='__main__':main()
