"""Package verified scientific plots into a vector PDF booklet and local gallery."""
from pathlib import Path
import json, hashlib, shutil, zipfile, io, html
from PIL import Image, ImageOps, ImageDraw, ImageFont
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from pypdf import PdfReader, PdfWriter

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs'/'advisor_figures_20261013'
DELIVER=ROOT.parent/'导师汇报图包_20261013'
ORDER=['Fig01_experiment_workflow','Fig02_data_and_time_splits','Fig03_model_prediction_comparison',
       'Fig08_physical_constraint_ablation','Fig05_class_drift_repair','Fig06_within_width',
       'Fig04_svr_candidate_context','Fig09_pollution_underestimation','Fig07_sparse_RI_shift']
TITLES=['实验路线与固定对照','数据分布与时间划分','全部预测模型的结果对照','物理软约束与生成通过率',
        '后期类别漂移的修复','类内分布宽度的改善','最新方案与保留预测候选','高污染日仍然低估','稀疏类别RI偏移与约束冲突']
TALKS=[
 '我们已按交底书路线搭建完整实验，并明确区分原方法与扩展。新增类别一致性和类内矩用于解决已经观察到的生成问题。',
 '3653个日样本中，实验污染日约13%。所有预处理在各自训练时段拟合，当前三段验证日期已用于探索，需要新数据独立确认。',
 '相同模型、输入和配额下展示完整结果。污染日误差有小幅改善，整体结果存在年度差异，不能从一个最好时段宣布全面胜出。',
 'DI/RI软项对照的生成检查通过数为2/9与8/9；新增类别与类内配置各9/9。共同硬约束一直存在，符号通过与预测改善分别判断。',
 '这是公开的失败个例：固定100轮、同一历史和噪声，旧模型请求类覆盖3/36；类别项修复为36/36。实际生成25/128恢复到128/128。',
 '类别项单独使用会进一步收缩。加入类内矩后，真实类内波动的比例由16%-18%提高到41%-56%，但仍偏窄且均值偏移增加。',
 '原逆频R2候选与最新方案的配额、选模流程不同，只作完整流程比较。最新生成器保留研究用途，当前预测候选仍保留原版本。',
 '全部549个主验证日均展示。三个种子的预测平均仅供绘图，高污染日低估仍明显，说明生成修复没有完全解决预测问题。',
 '稀疏类RI偏移主要来自MDA8。两个历史折中，全类精确保持真实均值/方差与全局RI正向不能同时满足，需研究代理与参考分布。']
INK='#172B4D';TEAL='#008C82';BLUE='#4D79B6';GRAY='#526375'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def wrap_text(c,text,x,y,width,font='Chinese',size=21,leading=31,color=INK):
    c.setFillColor(HexColor(color));c.setFont(font,size)
    line=''
    for ch in text:
        if ch=='\n' or pdfmetrics.stringWidth(line+ch,font,size)>width:
            c.drawString(x,y,line);y-=leading;line='' if ch=='\n' else ch
        else:line+=ch
    if line:c.drawString(x,y,line);y-=leading
    return y


def cover_page(path):
    c=canvas.Canvas(str(path),pagesize=(1152,648));c.setTitle('导师汇报：实验结果图册')
    c.setFillColor(HexColor(TEAL));c.rect(0,626,1152,22,fill=1,stroke=0)
    c.setFont('Chinese',18);c.setFillColor(HexColor(GRAY));c.drawString(64,575,'空气污染样本不平衡研究 / 2026-10-13整理版')
    c.setFillColor(HexColor(INK));c.setFont('Chinese',41);c.drawString(64,507,'物理约束条件GAN实验结果')
    c.setFont('Chinese',25);c.drawString(64,457,'生成稳定性、预测对照与分布真实性诊断')
    c.setFont('Chinese',18);c.setFillColor(HexColor(GRAY));c.drawString(64,411,'同日PM25估计 | 三个时间折 | 三个随机种子 | 最新轮两个损失配置')
    for i,(value,label) in enumerate([('18','最新轮GAN训练'),('75','最新轮预测器拟合'),('18/18','末轮配额与约定检查通过')]):
        x=64+i*348;c.setFillColor(HexColor('#F1F7F8'));c.roundRect(x,245,320,124,10,fill=1,stroke=0)
        c.setFillColor(HexColor(TEAL));c.setFont('Chinese',50);c.drawString(x+22,305,value)
        c.setFillColor(HexColor(INK));c.setFont('Chinese',17);c.drawString(x+22,270,label)
    wrap_text(c,'主要进展：修复末轮类别漂移，类内波动从约16%-18%提高到41%-56%。',64,192,1020,size=22,leading=34)
    wrap_text(c,'当前边界：污染日误差降幅约1%，年度整体结果不一致；RI/MDA8偏移仍需处理。',64,142,1020,size=22,leading=34)
    c.setFillColor(HexColor(GRAY));c.setFont('Chinese',13);c.drawString(64,47,'所有图由已保存并复核的结果绘制；当前结果是重复验证时段上的探索实验。')
    c.showPage();c.save()


def closing_page(path):
    c=canvas.Canvas(str(path),pagesize=(1152,648));c.setTitle('结论与后续研究')
    c.setFillColor(HexColor(INK));c.setFont('Chinese',35);c.drawString(64,579,'本次汇报结论与下一步')
    sections=[(64,TEAL,'已经取得的进展',[
        '已搭建数据、AP分群、GAN及预测对照流程。',
        '新配置18个末轮模型均通过约定生成检查。',
        '类别一致性修复漂移，类内矩缓解收缩。',
        'SVR污染日RMSE下降约0.83%-1.11%。']),
        (612,BLUE,'需要继续解决的问题',[
        '2020年整体RMSE仍比真实基线上升约0.27%。',
        '稀疏类别的RI偏移主要来自MDA8分布变化。',
        '全局RI先验与真实类统计存在结构性张力。',
        '需要新的时段或外部数据验证泛化。'])]
    for x,col,title,items in sections:
        c.setFillColor(HexColor('#F4F7FA'));c.roundRect(x,230,475,293,10,fill=1,stroke=0)
        c.setFillColor(HexColor(col));c.setFont('Chinese',27);c.drawString(x+24,476,title)
        y=425
        for item in items:
            y=wrap_text(c,'· '+item,x+24,y,425,size=18,leading=29);y-=18
    c.setFillColor(HexColor('#EAF5F2'));c.roundRect(64,93,1020,98,10,fill=1,stroke=0)
    wrap_text(c,'当前决策：保留改进生成器用于后续研究；预测候选暂不替换。\n汇报中区分“约定检查通过”“分布更接近真实”与“预测误差下降”。',88,153,970,size=22,leading=32)
    c.setFillColor(HexColor(GRAY));c.setFont('Chinese',13);c.drawString(64,45,'新增损失与强制扩充是交底书路线扩展；RI使用NO2+MDA8代理，全局协方差不等于化学动力学。')
    c.showPage();c.save()


def contact_sheet():
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',25)
    title_font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',37)
    sheet=Image.new('RGB',(1980,1260),'#F3F6FA');draw=ImageDraw.Draw(sheet)
    draw.text((40,20),'导师汇报图览 · 推荐顺序',font=title_font,fill=INK)
    for i,(name,title) in enumerate(zip(ORDER,TITLES)):
        x=30+(i%3)*650;y=93+(i//3)*383
        im=Image.open(OUT/'figures'/f'{name}.png').convert('RGB');im.thumbnail((620,349))
        sheet.paste(im,(x+(620-im.width)//2,y));draw.text((x+10,y+349),f'{i+1:02d}  {title}',font=font,fill=INK)
    sheet.save(DELIVER/'图览.png')


def gallery_and_guide():
    guide=['# 导师汇报图包使用说明','',
        '9张16:9科学图，提供300dpi PNG、矢量PDF/SVG和可追溯CSV。推荐按下列顺序讲，约8-12分钟。',
        '','点和误差线表示三种子均值与种子标准差，标准差不是置信区间。固定100轮是主比较；原逆频选模候选仅作完整流程参考。',
        '','该任务是同日PM25估计。验证日期已重复探索；当前图包没有重新评分旧测试期，也没有新增模型拟合。浓度单位沿用现有实验解释。',
        '','复现脚本依赖原实验项目及已保存输出，请在 E:/2026论文2/pm25_experiment 中使用原脚本运行；图表数据CSV和来源哈希已另附。','']
    cards=[]
    for i,(name,title,talk) in enumerate(zip(ORDER,TITLES,TALKS)):
        guide.extend([f'## {i+1:02d} {title}','',talk,'',f'- PNG：PNG/{name}.png',f'- 矢量：矢量PDF/{name}.pdf、SVG/{name}.svg',f'- 数据：图表数据/{name}.csv 或同名前缀逐种子CSV',''])
        cards.append(f'<article><div class="head"><span>{i+1:02d}</span><h2>{html.escape(title)}</h2></div><a href="PNG/{name}.png"><img src="PNG/{name}.png" alt="{html.escape(title)}"></a><p>{html.escape(talk)}</p><nav><a href="PNG/{name}.png">高清PNG</a><a href="矢量PDF/{name}.pdf">矢量PDF</a><a href="SVG/{name}.svg">SVG</a></nav></article>')
    guide.extend(['## 汇报时的关键边界','',
        '- 本轮图表并不证明GAN已全面优于真实重采样。',
        '- 原B门槛没有触发扩充，本研究为明确的强制扩充扩展。',
        '- 物理通过率比较的是约定域、代数、峰值与协方差门槛；RI仍是代理。',
        '- 主验证原限额GAN只有2/3完整种子，完整三种子均值留空，失败保留。',
        '- 两个历史折的全类精确矩匹配与全局RI非负存在代数冲突；稀疏类偏移需要继续分析。',''])
    (DELIVER/'汇报讲解与图注.md').write_text('\n'.join(guide),encoding='utf-8')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>导师汇报实验图册</title><style>body{margin:0;background:#f3f6fa;color:#172b4d;font:17px/1.65 "Microsoft YaHei",sans-serif}main{max-width:1160px;margin:48px auto;padding:0 24px}h1{font-size:36px;margin:0}header{margin-bottom:32px}header p{max-width:850px;color:#526375}article{background:white;border:1px solid #dbe4ec;border-radius:16px;margin:28px 0;overflow:hidden;padding:24px}.head{display:flex;align-items:center;gap:14px}.head span{background:#eaf5f2;color:#008c82;font-weight:bold;padding:8px 14px;border-radius:9px}h2{font-size:24px;margin:0}img{display:block;width:100%;height:auto;margin:15px 0}nav{display:flex;gap:20px}a{color:#008c82;text-decoration:none}p{color:#526375}footer{margin:40px 0;color:#66798a}</style><main><header><h1>物理约束条件GAN · 实验结果图册</h1><p>9张科学图，覆盖方法、数据、预测对照、生成修复与RI约束边界。全部来自已保存并复核的实验。推荐按编号顺序汇报。</p><nav><a href="导师汇报_实验结果图册.pdf">打开完整PDF图册</a><a href="汇报讲解与图注.md">讲解与图注</a></nav></header>'''+''.join(cards)+'''<footer>同日估计任务 · 三时间折与三种子 · 重复验证上的探索结果 · 原始数据未修改</footer></main></html>'''
    (DELIVER/'图册浏览.html').write_text(page,encoding='utf-8')


def main():
    for name in ORDER:
        for fmt in ['png','pdf','svg']:assert (OUT/'figures'/f'{name}.{fmt}').exists()
    DELIVER.mkdir(exist_ok=True)
    for folder,fmt in [('PNG','png'),('矢量PDF','pdf'),('SVG','svg')]:
        dest=DELIVER/folder;dest.mkdir(exist_ok=True)
        for name in ORDER:shutil.copyfile(OUT/'figures'/f'{name}.{fmt}',dest/f'{name}.{fmt}')
    datadir=DELIVER/'图表数据';datadir.mkdir(exist_ok=True)
    for p in (OUT/'source_data').iterdir():
        if p.is_file():shutil.copyfile(p,datadir/p.name)
    shutil.copyfile(OUT/'advisor_figure_audit.md',DELIVER/'图表审计与方法边界.md')
    scripts=DELIVER/'复现脚本';scripts.mkdir(exist_ok=True)
    for name in ['build_advisor_figures.py','build_advisor_diagnostics.py','package_advisor_figures.py']:
        shutil.copyfile(ROOT/name,scripts/name)
    pdfmetrics.registerFont(TTFont('Chinese','C:/Windows/Fonts/simhei.ttf'))
    temp=OUT/'tmp'/'pdfs';temp.mkdir(parents=True,exist_ok=True)
    cover_page(temp/'cover.pdf');closing_page(temp/'closing.pdf')
    writer=PdfWriter()
    for path in [temp/'cover.pdf']+[OUT/'figures'/f'{n}.pdf' for n in ORDER]+[temp/'closing.pdf']:
        reader=PdfReader(path);assert len(reader.pages)==1;writer.add_page(reader.pages[0])
    writer.add_metadata({'/Title':'导师汇报：物理约束条件GAN实验结果','/Author':'实验结果整理','/Subject':'可复现结果与生成分布诊断'})
    pdf=DELIVER/'导师汇报_实验结果图册.pdf'
    with pdf.open('wb') as f:writer.write(f)
    check=PdfReader(pdf);assert len(check.pages)==11
    for p in check.pages:assert float(p.mediabox.width)==1152 and float(p.mediabox.height)==648
    contact_sheet();gallery_and_guide()
    manifest=dict(completed=True,figures=9,pdf_pages=11,export_formats=['PNG300dpi','vectorPDF','SVG'],
        no_fitting=True,no_new_test_scoring=True,source_data_and_metadata_preserved=True,
        files={str(p.relative_to(DELIVER)):sha(p) for p in DELIVER.rglob('*') if p.is_file() and p.name!='交付清单.json'})
    (DELIVER/'交付清单.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    zip_path=DELIVER.with_suffix('.zip')
    with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as z:
        for p in DELIVER.rglob('*'):
            if p.is_file():z.write(p,str(p.relative_to(DELIVER.parent)))
    print(str(pdf));print(str(zip_path));print('9 figures, 11-page vector booklet, source data, captions and local HTML gallery packaged.')


if __name__=='__main__':main()
