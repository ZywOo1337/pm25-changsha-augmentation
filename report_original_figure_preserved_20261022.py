"""Preserve the original plot verbatim; disclose different evaluation cohorts."""
from pathlib import Path
from copy import deepcopy
import hashlib,json,shutil
from docx import Document
from docx.shared import Cm,Pt
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
from build_method_results_report_20261021 import font
R=Path(__file__).resolve().parent
O=R/'reports/original_figure_preserved_20261022';O.mkdir(exist_ok=True)
(O/'qa').mkdir(exist_ok=True)
old=R/'outputs/journal_figures_20261014/staging_published_style/Fig02_HGB观测估计.png'
current=R/'reports/latest_visual_report_20261021/figures/04_共同基线与新GAN散点.png'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
hashes={str(p):sha(p) for p in [old,current]}
shutil.copy2(old,O/'01_最初原图_完整保留.png')
shutil.copy2(current,O/'02_当前结果_原图保留.png')
d=Document(R/'reports/before_after_comparison_20261022/长沙PM25优化前后对照汇报.docx')
for child in list(d._element.body):
    if child.tag!=qn('w:sectPr'):d._element.body.remove(child)
for rel in list(d.part.rels.values()):
    if rel.reltype.endswith('/image'):d.part.drop_rel(rel.rId)
def p(text,small=False):
    a=d.add_paragraph();font(a.add_run(text),9 if small else 11)
    if small:a.paragraph_format.line_spacing=Pt(13)
def picture(file,caption):
    a=d.add_paragraph();a.alignment=WD_ALIGN_PARAGRAPH.CENTER;a.paragraph_format.line_spacing=1.;a.paragraph_format.keep_with_next=True
    a.add_run().add_picture(str(O/file),width=Cm(17));d.add_paragraph(caption,'Caption')
d.add_paragraph('最初原图与当前结果','Title')
p('2026年10月22日  原始图完整保留',True)
p('原图横坐标约230 μg/m³的样本确实存在，原始估计明显低于观测。此前共同日期回算改用了2020历史折，因此没有包含这个样本；其缺席不能解释为预测已经改善。')
picture('01_最初原图_完整保留.png','图1 最初发布的HGB图完整保留，未裁剪、重画或改动点位。RMSE依次为16.91、16.72、17.06，均为原图口径。')
p('原图评价期为2022-03-01至2023-08-31，共549日，显示seed 42。与后来回算采用的349日不是同一批样本。这个超过225的点并非因新图坐标轴截断而消失，而是评价日期不同。',True)
p('此前共同日期回算图应标为“2020历史折方案回算”，不应作为最初原图的替代品。该回算只说明另一批共同日期上的表现，不能证明原图这个高值样本已被修复。',True)
a=d.add_paragraph('当前结果及比较范围','Heading 1');a.paragraph_format.page_break_before=True
picture('02_当前结果_原图保留.png','图2 当前报告中的邻城均值和校准物化GAN三个seed。图1与图2的日期、参考数据、输入信息及坐标范围不同，仅作实验阶段展示。')
p('当前结果合并2018-03-01至2021-02-21的三个历史时段，1020个可评价日；原图549天均不在这一日期范围内。因此两张图之间不能建立那个高值点的一一对应，也不计算跨图误差下降百分比。')
p('当前增加了株洲、湘潭同日PM₂.₅输入，并更换统一日窗口档案参考，属于当天浓度回顾估计。要判断原图中那个具体高值日是否改善，需要在该日相同参考与可用输入条件下运行冻结的当前模型，并保留全部评价样本；截至本次汇报，这项逐日核验未完成。',True)
p('本次仅完整保留已有原图与当前图，未访问2021-02-21之后的新数值，未重训模型。当前候选相对上一轮的漏报与峰时退步仍保留，最终采用判断仍为否。',True)
doc=O/'最初原图与当前结果_样本范围说明.docx';d.save(doc)
assert sha(O/'01_最初原图_完整保留.png')==sha(old)
assert sha(O/'02_当前结果_原图保留.png')==sha(current)
assert all(sha(p)==h for p,h in hashes.items())
(O/'核验记录.json').write_text(json.dumps({'source_hashes':hashes,'original_figure_byte_identical':True,'current_figure_byte_identical':True,'new_training':0,'raw_future_values_read':False,'specific_high_point_resolved':False,'figures_have_same_evaluation_cohort':False,'docx_sha256':sha(doc),'visual_review_pending':True},ensure_ascii=False,indent=2),encoding='utf-8')
print(doc)
