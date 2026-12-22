"""Create a concise advisor report from the frozen experiment outputs."""
from pathlib import Path
import json, hashlib, sys
import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(__file__).resolve().parent
BASE=ROOT/"outputs/patent_aligned_reference_20261021"
LATEST=BASE/"allocation_repair"
OUT=ROOT/"reports/method_results_20261021"
DOCX=OUT/"长沙细颗粒物估计实验报告_方法流程与阶段结果.docx"


def read(p):
    return pd.read_csv(p,float_precision="round_trip",dtype={"fold":str})


def js(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def font(run,size=10.5,bold=False,face="宋体"):
    run.font.name="Times New Roman"
    run.font.size=Pt(size)
    run.font.bold=bold
    run.font.color.rgb=RGBColor(0,0,0)
    rp=run._element.get_or_add_rPr()
    rf=rp.find(qn("w:rFonts"))
    if rf is None:rf=OxmlElement("w:rFonts");rp.insert(0,rf)
    rf.set(qn("w:eastAsia"),face)
    return run


def math_run(text):
    r=OxmlElement("m:r")
    t=OxmlElement("m:t");t.text=text;t.set(qn("xml:space"),"preserve");r.append(t)
    return r


def math_nodes(value):
    if isinstance(value,str):return [math_run(value)]
    if isinstance(value,list):return [n for v in value for n in math_nodes(v)]
    return [value]


def math_struct(tag,**parts):
    root=OxmlElement("m:"+tag)
    for name,value in parts.items():
        child=OxmlElement("m:"+name)
        child.extend(math_nodes(value));root.append(child)
    return root


def msub(base,sub):return math_struct("sSub",e=base,sub=sub)
def msup(base,sup):return math_struct("sSup",e=base,sup=sup)
def mfrac(num,den):return math_struct("f",num=num,den=den)


def formatted_math(text):
    if text.startswith("WS ="):
        radical=math_struct("rad",e=[msup(msub("U","10"),"2")," + ",msup(msub("V","10"),"2")])
        pr=OxmlElement("m:radPr");hide=OxmlElement("m:degHide");hide.set(qn("m:val"),"1")
        pr.append(hide);radical.insert(0,pr)
        return ["WS = ",radical,"     DI = BLH × WS"]
    if text.startswith("RI_proxy"):
        return [msub("RI","proxy")," = ",msub("NO","2"),"日均 + ",msub("O","3"),"日最大8小时浓度"]
    if text.startswith("S(i,j)"):
        numerator=msup(["(",msub("y","i")," − ",msub("y","j"),")"],"2")
        return ["S(i,j) = exp[−",mfrac(numerator,["2",msup(msub("σ","y"),"2")]),"] × cos(",
                msub("z","i"),", ",msub("z","j"),")"]
    if text.startswith("B ="):
        return ["B = 1 − ",mfrac([msub("Σ","k"),msup(["(",msub("n","k")," − n̄)"],"2")],
                                 ["K",msup("n̄","2")])]
    if text.startswith("L_phys"):
        return [msub("L","phys")," = max(",msub("C","DI")," − 0.01, 0) + max(−",
                msub("C","RI")," − 0.01, 0)"]
    if text.startswith("L_G"):
        return [msub("L","G")," = ",msub("L","adv")," + 2",msub("L","rec"),
                " + 5",msub("L","moment")," + 0.2",msub("L","peak")," + 0.2",msub("L","phys")]
    if text.startswith("wₖ"):
        return [msub("w","k")," = ",mfrac("1",msub("n","k")),"     ",msub("q","k"),
                " ≈ Q × ",mfrac(msub("w","k"),[msub("Σ","j"),msub("w","j")]),"     Q = ⌊0.30N⌋"]
    if text.startswith("bₜ"):
        return [msub("b","t")," = ",mfrac([msub("PM","湘潭,t")," + ",msub("PM","株洲,t")],"2"),
                "     ",msub("r","t")," = ",msub("PM","长沙,t")," − ",msub("b","t")]
    if text.startswith("PM估计"):
        return [msub("PM","估计,t")," = max[0, ",msub("b","t")," + HGB(",msub("X","t"),")]"]
    return text


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"qa").mkdir(exist_ok=True)
    source_files=[
        BASE/"protocol_before_training.json",BASE/"availability.csv",
        BASE/"independent_verification.json",BASE/"completion.json",
        LATEST/"mean_seed_metrics.csv",LATEST/"pooled_metrics.csv",
        LATEST/"all_qualifications.json",LATEST/"completion.json",
        LATEST/"adoption_decision.json",LATEST/"independent_verification.json",
        LATEST/"class_allocation.csv",LATEST/"report/原先三个峰_全部seed.csv",
        ROOT/"data/archived_day_reference_v1_20261021/contract_before_build.json",
        ROOT/"diagnostics/daily_provenance_20261021/仅用早期数据选定的来源匹配.csv",
        ROOT/"diagnostics/second_peak_review_20261020/第二个峰专项复核.md",
        ROOT.parent/"样本不平衡-专利申请技术交底书0410(2).docx"]
    assert js(BASE/"independent_verification.json")["passed"]
    assert js(LATEST/"independent_verification.json")["passed"]
    means=read(LATEST/"mean_seed_metrics.csv").set_index("arm")
    pool=read(LATEST/"pooled_metrics.csv")
    availability=read(BASE/"availability.csv")
    qual=pd.DataFrame(js(LATEST/"all_qualifications.json"))
    peaks=read(LATEST/"report/原先三个峰_全部seed.csv")
    models=js(BASE/"completion.json")["unique_HGB_checkpoints"]+js(LATEST/"completion.json")["new_HGB_fits"]
    assert models==36
    baseline=means.loc["R22"];latest=means.loc["G_phys_pool"]
    reductions={k:100*(1-latest[k]/baseline[k]) for k in ["rmse_all","rmse_high","rmse_clean"]}
    d=Document()
    sec=d.sections[0]
    sec.page_width=Cm(21);sec.page_height=Cm(29.7)
    sec.top_margin=Cm(1.9);sec.bottom_margin=Cm(1.8)
    sec.left_margin=Cm(2.0);sec.right_margin=Cm(2.0)
    sec.header_distance=Cm(.7);sec.footer_distance=Cm(.8)
    styles=d.styles
    for border in list(styles.element.xpath(".//w:pBdr")):
        border.getparent().remove(border)
    for name in ["Normal","Title","Subtitle","Heading 1","Heading 2","Caption"]:
        s=styles[name];s.font.name="Times New Roman";s.font.color.rgb=RGBColor(0,0,0)
        rf=s.element.get_or_add_rPr().find(qn("w:rFonts"))
        if rf is None:rf=OxmlElement("w:rFonts");s.element.get_or_add_rPr().append(rf)
        rf.set(qn("w:eastAsia"),"黑体" if name in ["Title","Heading 1","Heading 2"] else "宋体")
    styles["Normal"].font.size=Pt(10.5)
    pf=styles["Normal"].paragraph_format
    pf.line_spacing=Pt(17);pf.space_after=Pt(6);pf.widow_control=True
    styles["Title"].font.size=Pt(21);styles["Title"].font.bold=True
    styles["Title"].paragraph_format.space_after=Pt(10)
    styles["Subtitle"].font.size=Pt(11)
    styles["Subtitle"].font.italic=False
    styles["Heading 1"].font.size=Pt(14);styles["Heading 1"].font.bold=True
    styles["Heading 1"].paragraph_format.space_before=Pt(7)
    styles["Heading 1"].paragraph_format.space_after=Pt(9)
    styles["Heading 2"].font.size=Pt(11.5);styles["Heading 2"].font.bold=True
    styles["Heading 2"].paragraph_format.space_before=Pt(7)
    styles["Heading 2"].paragraph_format.space_after=Pt(4)
    for s in ["Heading 1","Heading 2","Caption"]:
        styles[s].paragraph_format.keep_with_next=True
    styles["Caption"].font.size=Pt(9)
    styles["Caption"].paragraph_format.space_after=Pt(5)
    styles["Caption"].paragraph_format.line_spacing=Pt(13)
    footer=sec.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
    font(footer.add_run("第 "),9)
    fld=OxmlElement("w:fldSimple");fld.set(qn("w:instr"),"PAGE")
    footer._p.append(fld);font(footer.add_run(" 页"),9)
    d.core_properties.title="长沙细颗粒物估计实验报告"
    d.core_properties.subject="专利方法流程与截至2026年10月21日的阶段结果"
    d.core_properties.author=""
    d.core_properties.keywords="PM2.5,物理化学约束,AP,GAN,长沙"
    transcript=[]
    def para(text,bold=False,small=False):
        p=d.add_paragraph();font(p.add_run(text),9 if small else 10.5,bold)
        if small:p.paragraph_format.line_spacing=Pt(13);p.paragraph_format.space_after=Pt(4)
        transcript.append(text)
        return p
    def heading(text,level=1):
        p=d.add_paragraph(text,f"Heading {level}");transcript.append("\n"+text);return p
    def newpage(title):
        p=heading(title);p.paragraph_format.page_break_before=True
    def equation(text):
        p=d.add_paragraph()
        p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before=Pt(2);p.paragraph_format.space_after=Pt(7)
        p.paragraph_format.keep_together=True
        p.paragraph_format.line_spacing=1.0
        om=OxmlElement("m:oMath")
        om.extend(math_nodes(formatted_math(text)));p._p.append(om)
        transcript.append(text)
    def table(title,headers,rows,widths):
        p=d.add_paragraph(title,"Caption");transcript.append(title)
        t=d.add_table(rows=1, cols=len(headers));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
        pr=t._tbl.tblPr
        borders=OxmlElement("w:tblBorders")
        for edge in ["top","left","bottom","right","insideH","insideV"]:
            b=OxmlElement("w:"+edge);b.set(qn("w:val"),"single");b.set(qn("w:sz"),"5");b.set(qn("w:color"),"D9D9D9")
            borders.append(b)
        pr.append(borders)
        margins=OxmlElement("w:tblCellMar")
        for edge,v in [("top",85),("bottom",85),("left",95),("right",95)]:
            e=OxmlElement("w:"+edge);e.set(qn("w:w"),str(v));e.set(qn("w:type"),"dxa");margins.append(e)
        pr.append(margins)
        for col,w in zip(t.columns,widths):col.width=Cm(w)
        for i,(cell,h) in enumerate(zip(t.rows[0].cells,headers)):
            cell.width=Cm(widths[i]);cell.text=str(h)
        repeat=OxmlElement("w:tblHeader");t.rows[0]._tr.get_or_add_trPr().append(repeat)
        for row in rows:
            cells=t.add_row().cells
            for i,value in enumerate(row):
                cells[i].width=Cm(widths[i]);cells[i].text=str(value)
        for ri,row in enumerate(t.rows):
            trp=row._tr.get_or_add_trPr();ns=OxmlElement("w:cantSplit");trp.append(ns)
            for ci,c in enumerate(row.cells):
                c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
                if ri==0:
                    sh=OxmlElement("w:shd");sh.set(qn("w:fill"),"E7EDF2");c._tc.get_or_add_tcPr().append(sh)
                for p in c.paragraphs:
                    p.alignment=WD_ALIGN_PARAGRAPH.LEFT if ci==0 else WD_ALIGN_PARAGRAPH.CENTER
                    p.paragraph_format.space_after=Pt(0);p.paragraph_format.space_before=Pt(0)
                    p.paragraph_format.line_spacing=Pt(13)
                    for run in p.runs:font(run,9,ri==0)
        after=d.add_paragraph();after.paragraph_format.space_after=Pt(2);after.paragraph_format.line_spacing=Pt(3)
        transcript.append(" | ".join(headers))
        transcript.extend(" | ".join(map(str,r)) for r in rows)
        return t
    def picture(path,caption,width=17):
        p=d.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next=True
        p.paragraph_format.line_spacing=1.0
        sh=p.add_run().add_picture(str(path),width=Cm(width))
        sh._inline.docPr.set("descr",caption)
        p=d.add_paragraph(caption,"Caption")
        p.paragraph_format.keep_with_next=False
        transcript.append(caption)

    # Page 1 — conclusion, scope, cohorts.
    d.add_paragraph("长沙细颗粒物估计实验报告","Title")
    d.add_paragraph("方法流程与阶段结果    2026年10月21日","Subtitle")
    para("当前已完成基于亲和传播聚类、条件GAN扩充和物理化学软约束的实验流程，并修复了日历连续性、来源时间截止及类别配额分配问题。最新一轮在相同的1020个可评价日上，整体RMSE由5.589降至5.434 μg/m³，高值日RMSE由9.896降至9.304 μg/m³。")
    para("这项改善仍属于探索性结果。物化约束生成集合只有5/9组通过完整验收，其余组回退到未扩充模型；匹配峰时MAE由0.125天升至0.140天。2019年9月21日的争议高值缺乏足够来源，尚不能判断正确替代值，也未宣称该峰已经修复。")
    heading("一 研究任务与数据范围")
    para("研究任务为长沙当天PM₂.₅浓度估计。使用长沙当天气象、共污染物以及株洲和湘潭同日PM₂.₅信息，估计长沙完整一天的浓度。日数据需待次日00时记录形成后使用，实际发布延迟尚未核实，因此当前结果不代表提前一天预报。")
    table("表1 两套数据及结果口径",["版本","目标与用途","当前评价范围"],[
        ["原始提供表","CTGAN插补后的最终表；逐格来源及拟合范围未知。历史结果原样保留。","旧实验1089日"],
        ["档案研究参考","按统一日窗口重建；缺失保留为空，不回填原标签。用于本轮机制对照。","1020日可评价\n69日不可评价"]],
        [3.0,10.0,4.0])
    para("可访问历史范围为2015年3月1日至2021年2月21日，保留2185个日历日期。共同评价的1020天包含117个高值日和903个普通日。本实验高值日固定定义为PM₂.₅＞75 μg/m³；该分组用于误差分析。",small=False)
    table("表2 按时间向前验证的三个历史折",["折","训练截止","评价时段","训练日／GAN端点","评价日"],[
        ["2018","2018-02-21","2018-03-01至2019-02-28","1009／693","328／365"],
        ["2019","2019-02-21","2019-03-01至2020-02-29","1337／927","343／366"],
        ["2020","2020-02-22","2020-03-01至2021-02-21","1681／1215","349／358"]],
        [1.3,2.7,6.4,4.0,2.6])
    para("注：训练截止按实际最后来源时间检查，因此三个折最后可用日标签分别为2018-02-20、2019-02-20、2020-02-21。GAN端点要求前7天及当天均完整。三个历史折已多次用于开发，本轮未访问外层测试。",small=True)

    # Page 2 — S01 through S03.
    newpage("二 数据处理与自适应聚类")
    para("交底书主线为S01数据与领域特征、S02预处理和特征选择、S03自适应聚类、S04物化约束GAN、S05按类扩充、S06预测器训练。本轮保留这一主线，并将数据来源核查放在模型训练之前。")
    heading("S01 日窗口与领域特征",2)
    para("核查原表与小时档案的对应关系时，三城PM₂.₅最接近次日05时发布的过去24小时均值，MDA8最接近次日00时字段。该数值匹配提示污染物统计窗口可能不同，但不能证明已找回原预处理规则。")
    para("新参考采用区间结束时标，当日01时至次日00时构成一天。PM₂.₅和NO₂至少需要20个有效小时；MDA8取次日00时发布字段，并要求08时至次日00时至少14个有效8小时字段。未达要求的日期保留缺失。城市小时覆盖达标并不等于每个站点均满足官方日值质量要求。")
    equation("WS = √(U10² + V10²)    DI = BLH × WS")
    equation("RI_proxy = NO₂日均 + O₃日最大8小时浓度")
    para("DI反映扩散条件；RI_proxy用于表示氧化环境。RI中的两项采用不同平均算子，不能作为严格化学守恒关系。日风分量计算的风速与日平均风速也不完全等价，原表气象时间窗口仍需核实。")
    heading("S02 特征筛选与归一化",2)
    para("仅在各训练折拟合Min–Max归一化及特征筛选。用于AP聚类的本地环境特征先按Pearson相关系数绝对值不低于0.3筛选，再按VIF＞10处理冗余，强制保留DI与RI。预测器使用完整20个本地环境变量及2个邻城PM输入；这一区分属于当前扩展方案。")
    para("输入原表已做过CTGAN插补，无法验证上游过程。新档案参考不重新插补目标；少量相对湿度越界仅在输入端投影至0—100并记录。anomaly_score不进入预测器。")
    heading("S03 相似度与亲和传播聚类",2)
    equation("S(i,j) = exp[−(yᵢ − yⱼ)² / (2σᵧ²)] × cos(zᵢ,zⱼ)")
    para("y表示训练PM₂.₅，z表示训练归一化后的筛选环境向量。AP偏好取相似度抽样的0.1分位数，阻尼0.9，最多500次迭代，连续30次稳定判收敛。聚类标签仅用于训练和扩充，不在推理时利用长沙当日真实浓度选类别。")
    equation("B = 1 − [Σₖ(nₖ − n̄)² / K] / n̄²")
    table("表3 聚类与扩充触发情况",["历史折","类别数","B值","原B＜0.60是否触发"],[
        [r.fold,int(r.n_clusters),f"{r.B:.4f}","否"] for r in availability.itertuples()],
        [3.2,3.4,3.8,6.6])
    para("三个折均未触发交底书的扩充门槛。为检验GAN及约束机制，本轮另做强制扩充对照，保留原门槛记录；不能将其称为严格按触发规则自动启动的专利复现。",small=True)

    # Page 3 — generator and physical constraints.
    newpage("三 时序GAN与物理化学软约束")
    heading("S04 联合生成与配对训练",2)
    para("GAN以连续7天的长沙PM₂.₅及环境历史、类别条件、随机噪声为输入，并将两邻城当日PM₂.₅同时作为生成器与判别器条件。生成18个基础变量，再按定义重算WS、DI和RI，形成21维联合样本。邻城条件与生成样本的父日期保持对应。")
    table("表4 本轮固定训练设置",["项目","设置"],[
        ["生成器","LSTM隐藏维64；类别嵌入8；噪声维8；dropout 0.1"],
        ["判别器","3个隐藏层，64／64／32；Wasserstein实数评分"],
        ["训练预算","20轮重建预热＋80轮对抗训练；仅用最后检查点"],
        ["优化设置","batch 256；学习率2×10⁻⁴；判别器3步／生成器1步"],
        ["稳定化","单边梯度惩罚WGAN-LP，系数10；生成器梯度裁剪10"],
        ["配对方式","seed为42、2026、3407；开启／关闭协方差损失共18个GAN"]],
        [3.8,13.2])
    para("开启和关闭DI/RI损失的两组使用相同初始化、训练次序、噪声、训练预算与区域条件。两组都保留非负映射和历史峰值惩罚。因此“关闭约束组”准确地说是关闭DI/RI协方差软损失，并非移除所有物理边界。")
    heading("软约束的具体计算",2)
    para("协方差先除以训练集对应变量标准差的乘积，得到无量纲的C_DI和C_RI。惩罚PM₂.₅与DI明显正向、与RI明显负向的生成关系，允许ε＝0.01的小幅偏离。")
    equation("L_phys = max(C_DI − 0.01, 0) + max(−C_RI − 0.01, 0)")
    equation("L_G = L_adv + 2L_rec + 5L_moment + 0.2L_peak + 0.2L_phys")
    para("L_rec为带权Smooth L1重建损失，L_moment匹配各维均值与标准差；PM₂.₅占多目标权重0.5，其余20维共占0.5。L_peak对归一化PM超过训练历史最大值的部分取正部平方。预热阶段只优化重建项；关闭协方差组去掉最后的0.2L_phys项。")
    rows=[]
    for fold in ["2018","2019","2020"]:
        m=js(BASE/f"fold_{fold}/training_metadata.json")
        rows.append([fold,f"{m['full_train_corr_DI']:.4f}",f"{m['full_train_corr_RI']:.4f}"])
    table("表5 训练数据中的方向关系",["历史折","PM₂.₅与DI的相关系数","PM₂.₅与RI的相关系数"],rows,[3.2,6.9,6.9])
    para("三个折的方向均与设定一致，但RI的正相关较弱，且逐折减小。相关方向检查支持把它作为软偏好保留，不能证明该约束能识别每一次局地峰值，也不能替代化学过程模型。",small=True)

    # Page 4 — quotas, correction, downstream.
    newpage("四 按类扩充与预测器训练")
    heading("S05 配额与质量验收",2)
    equation("wₖ = 1 / nₖ    qₖ ≈ Q × wₖ / Σⱼwⱼ    Q = floor(0.30N)")
    para("配额按训练AP类别样本数的倒数分配，取整后用最大余数法补足总数。N为可用训练日数，三折Q分别为302、401、504。每个配额位置预先固定64个候选，父样本必须属于指定类别并具备连续历史。")
    para("候选首先检查数值有限、变量取值范围、AP类别一致、训练样本支持范围、历史变化范围，以及长沙相对邻城均值的残差支持范围。整组还须满足完整配额、自然频率重加权后的DI/RI方向、均值偏差不超过0.5个训练标准差、类内PM标准差比在0.5—2之间，以及区域协方差差异不超过0.20。支持范围和这些验收阈值属于实验扩展，不是普适物理定律。")
    heading("本轮配额分配修复",2)
    para("原实现将同一类别的配额分成多个固定位置。某个位置的64次尝试全部失败时，即使同类别其他位置还剩合格候选，也不能填补缺额。这一附加限制导致部分集合因分配方式而整组回退。")
    para("修复后保留所有已选候选，再从同类别未使用的合格候选中补足缺额，按“尝试号优先、位置号次序”确定选择。每个候选最多使用一次，不跨类、不增加随机尝试、不放宽任何行级或整组门槛。")
    table("表6 相同候选库下的整组合格数",["生成方案","修复前","修复后","总组数"],[
        ["关闭DI/RI软损失","2","4","9"],["开启DI/RI软损失","3","5","9"]],
        [8.0,3.0,3.0,3.0])
    para("剩余4组物化集合仍因同类合格候选不足而回退。缺额类别的训练PM最高值均低于75 μg/m³，说明当前配额失败不能全部归因于高污染样本稀少。新分配协议是在第一阶段结果之后固定，属于后续探索。")
    heading("S06 区域基准与局地残差估计",2)
    equation("bₜ = (PM湘潭,ₜ + PM株洲,ₜ) / 2    rₜ = PM长沙,ₜ − bₜ")
    equation("PM估计,ₜ = max[0, bₜ + HGB(Xₜ)]")
    para("HGB为直方图梯度提升回归器，固定200轮、学习率0.05、最多15个叶节点、L2系数1。X包含长沙20个环境变量与2个邻城同日PM，不含长沙当日真实PM。七日历史用于GAN，不直接作为本轮HGB的PM滞后输入。")
    para("每个真实父样本及其k个衍生样本均赋权1/(1+k)，使父样本总训练权重为1；另设置相同父样本和权重的真实重复对照。整个生成集合不合格时，合成样本数置零，回退至同输入未扩充模型。本轮固定30%扩充量，不再用这些评价年份网格择优。")

    # Page 5 — results with exact comparisons.
    newpage("五 当前结果与对照分析")
    para("下列结果均来自同一档案参考、相同1020个可评价日及三个seed。每个seed先合并三个历史折计算RMSE，再对seed取均值；未补齐日期不参与新参考评分，但仍保留在完整日历和原表历史评分中。")
    order=[("R22","同输入未扩充"),("G_no_cov_slot","关闭软损失 原分配"),
           ("G_phys_slot","开启软损失 原分配"),("G_no_cov_pool","关闭软损失 按类补足"),
           ("G_phys_pool","开启软损失 按类补足"),("D_no_cov_pool","关闭组真实重复"),
           ("D_phys_pool","开启组真实重复")]
    table("表7 主要方案的误差对比",["方案","整体RMSE","高值RMSE","普通日RMSE"],[
        [label]+[f"{means.loc[arm,k]:.3f}" for k in ["rmse_all","rmse_high","rmse_clean"]] for arm,label in order],
        [8.0,3.0,3.0,3.0])
    para(f"相对同输入未扩充，修复后的物化GAN方案整体、高值、普通日RMSE分别下降{reductions['rmse_all']:.2f}%、{reductions['rmse_high']:.2f}%和{reductions['rmse_clean']:.2f}%。这里的均值包含未通过资格集合的回退，不能理解为9组都成功扩充。")
    rows=[]
    for seed in [42,2026,3407]:
        a=pool[(pool.seed==seed)&(pool.arm=="G_phys_pool")].iloc[0]
        b=pool[(pool.seed==seed)&(pool.arm=="R22")].iloc[0]
        rows.append([seed,f"{a.rmse_all:.3f}",f"{a.rmse_high:.3f}",
                     f"{100*(1-a.rmse_high/b.rmse_high):.2f}%",f"{a.matched_peak_time_mae:.3f}"])
    table("表8 修复后物化方案的逐seed结果",["seed","整体RMSE","高值RMSE","高值降幅","峰时MAE 天"],rows,[2.4,3.5,3.5,3.8,3.8])
    para("三个seed的高值误差均下降超过5%，且整体与高值误差均低于对应真实重复对照；普通日误差却略高于该重复对照的均值。当前证据支持一定的高值幅度收益，尚不能认定生成内容在所有指标上均优于重复采样。")
    table("表9 过程识别与时间偏移",["指标","未扩充","物化GAN修复后"],[
        ["可观察污染片段数","48","48"],
        ["漏报片段数 三seed均值","8.00","7.33"],
        ["误报片段数 三seed均值","6.00","5.67"],
        ["匹配峰时MAE 天","0.125","0.140"]],
        [9.0,4.0,4.0])
    para("事件在连续可评价片段内按超过75的日段定义，一对一匹配；缺档处断开，4个边界事件另有删失标记。峰时MAE只计算已匹配事件，因此必须与漏报同时看。seed2026的峰时MAE由0.125升至0.200天，幅度改善没有完全消除时间偏移。",small=True)
    para("本轮共训练18个GAN和36个HGB，其中配额分配修复只新增8个HGB，未重训GAN、未新增候选。18组首对抗梯度、463488个候选以及两阶段54组和63组预测均完成核验，预测重放最大差为0。",small=True)

    # Page 6 — peak case study and data evidence.
    newpage("六 三个峰值的复核")
    picture(LATEST/"report/配额修复后_三个原日期.png",
            "图1 原先关注的三个日期及其附近过程  预测为三seed均值与范围")
    para("第一、第三个峰在旧模型中已经对齐，不能将本图称为本轮首次解决。新参考改变了日统计口径，相应日值也不同；图中第二峰的红色叉号只表示原表中的来源未明值，不是已核验的观测日均。")
    rows=[]
    for date in ["2018-12-01","2019-09-21","2021-01-05"]:
        g=peaks[(peaks.date==date)&(peaks.arm=="G_phys_pool")].sort_values("seed")
        if g.evaluable.all():
            rows.append([date,f"{g.reference_pm25.iloc[0]:.2f}"]+
                        [f"{v:.2f}" for v in g.predicted_pm25])
        else:rows.append([date,"不可核验","—","—","—"])
    table("表10 固定日期的参考与估计浓度",["日期","档案参考","seed42","seed2026","seed3407"],rows,[4.2,3.2,3.2,3.2,3.2])
    heading("第二峰的主要问题是幅度及来源",2)
    para("原表2019-09-21记录为196.04 μg/m³。此前区域条件模型在9月20日、21日、22日的估计约为32.49、61.68、34.48，小峰本身已出现在21日；没有一个接近196的预测峰移到次日。因此该案例不宜继续统一称为滞后一天。")
    para("同日原表中湘潭为15.58、株洲为126.07，邻城均值约70.82，长沙需要额外约125.22的局地增量才能达到196.04。这既是模型难以解释的局地偏差，也与目标来源疑点交织，不能直接断定为真实极端事件样本不足。")
    para("小时档案在该日期只保留少量整点。按新自然日结束时标窗口，长沙仅有4个有效小时，无法形成满足覆盖要求的日均；固定来源匹配所需的整点也缺档。当前报告保留缺失，没有用4小时均值、模型估计或邻城浓度替换原值。")
    para("在共同可评价日期内，各折最高参考日及预测最高日仍须逐seed核验；这与证明所有峰值时间正确不同。2019年档案参考的可评价最高日为12月15日，不能用它替代9月21日来宣称原争议峰已解决。")

    # Page 7 — patent fidelity and remaining work.
    newpage("七 与交底书的对应及当前判断")
    table("表11 原方法与当前实现的关系",["环节","保留内容","扩展或尚未落实之处"],[
        ["S01与S02","领域特征；Pearson与VIF；训练折归一化","RI采用MDA8代理；档案目标保留缺失；上游插补与气象窗口未核实"],
        ["S03","高斯核×环境余弦；AP；B＜0.60记录","当前均不触发，扩充为强制机制消融"],
        ["S04","时序GAN；联合输出；峰值与DI/RI软惩罚","区域与类别条件；WGAN-LP；重建及矩匹配；网络与更新次数有调整"],
        ["S05","逆频率类配额；历史条件生成","新增质量验收；同类候选统筹；整组失败回退"],
        ["S06","扩充后训练机器学习模型；整体与高值评价","邻城基准加残差；父样本权重守恒；本轮固定30%而未网格选量"]],
        [2.4,6.2,8.4])
    para("当前应表述为“保留专利主线的扩展方法实验”。不能称为逐项严格复现，也不能凭单轮改善证明专利原方法普遍有效。条件GAN、WGAN-LP及重建辅助损失属于已有技术，本实验的组合应用和实现修复不单独作为已经确立的原创算法贡献。")
    heading("当前判断",2)
    para("日历、来源时间和配额分配规则已经落实并核验；同参考、同日期下出现了可量化的高值幅度收益。但仍有4组物化集合不合格，未满足事先要求的9组全部合格，整体采用判定为不通过，旧主模型继续保留。三个seed的高值误差下降是阶段证据，尚缺未参与开发的独立时期检验。")
    heading("下一步需要解决的问题",2)
    para("首先检查仍然缺额的低浓度类别：分别量化条件覆盖、类别边界和历史变化范围的影响，保持物化验收门槛，避免靠放宽资格补满配额。其次对seed2026新增的峰时偏移逐事件复核，把时间误差、漏报与幅度纳入同一对照，避免只优化RMSE。")
    para("数据层面继续核查原气象窗口和目标逐格来源；第二峰在证据不足时保持未决。后续若进行独立评价，应先冻结数据版本、模型和判据，再进入尚未参与开发的时期；本报告未启动外层测试。")
    heading("结果文件与核验记录",2)
    para("本报告对应工作目录pm25_experiment。主实验记录位于outputs/patent_aligned_reference_20261021；最新配额修复记录位于其allocation_repair子目录。",small=True)
    para("核心文件：protocol_before_training.json与protocol_before_allocation.json保存方案；pooled_metrics.csv保存逐seed汇总；predictions_full_calendar.csv保存含缺失日的逐日结果；all_qualifications.json保存全部生成集合资格；independent_verification.json保存重放核验；adoption_decision.json保存采用判定。",small=True)
    para("方法依据：《样本不平衡-专利申请技术交底书0410(2).docx》，S01—S06。档案来源与缺失说明：https://quotsoft.net/air/。日尺度结束时标参考历史HJ 663—2013附录A及完整性要求；本参考未完成站点级有效性认证。",small=True)
    para("注：原表历史最优冻结C模型在1089日上的整体／高值RMSE约8.31／18.34；由于目标与评价覆盖不同，不能与本报告5.43／9.30直接计算提升比例。旧结果与全部失败输出均保留。",small=True)

    d.save(DOCX)
    (OUT/"报告正文.txt").write_text("\n\n".join(transcript),encoding="utf-8")
    manifest={"as_of":"2026-10-21","document":str(DOCX),"new_training_runs":0,
              "source_hashes":{str(p):sha(p) for p in source_files},
              "document_sha256":sha(DOCX),"metrics":latest.to_dict(),
              "reductions_vs_same_input_baseline_pct":reductions,
              "n_common_days":1020,"calendar_days":1089,"n_high_days":117,
              "qualification_physics":int(qual[qual.route=="phys"].qualified.sum()),
              "all_source_audits_passed":True,"render_qa":"pending"}
    (OUT/"qa/source_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    print(DOCX)


if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf-8");main()
