"""Collapse the verified identical baselines; preserve all GAN seeds and prior figures."""
from pathlib import Path
import hashlib,json,zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pymupdf
from visualize_current_results_20261021 import style, clean, foot, BLUE, ORANGE, BLACK, GREY, UNIT

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'outputs/patent_aligned_reference_20261021/allocation_repair'
PREV=ROOT/'reports/current_results_visuals_20261021'
OUT=PREV/'scatter_revision_v2'
OUT.mkdir(exist_ok=True)
source=SRC/'predictions_full_calendar.csv'
source_hash=hashlib.sha256(source.read_bytes()).hexdigest()
p=pd.read_csv(source,float_precision='round_trip')
baseline=p[p.arm=='R22'].pivot(index=['fold','date'],columns='seed',values='predicted_pm25')
for seed in [2026,3407]:
    assert np.array_equal(baseline[42],baseline[seed],equal_nan=True)
assert p.date.max()<='2021-02-21'
style()
fig,axes=plt.subplots(2,2,figsize=(8.5,8.1),sharex=True,sharey=True)
panels=[('R22',42,'未扩充 · 共同基线'),('G_phys_pool',42,'物化GAN · seed 42'),
        ('G_phys_pool',2026,'物化GAN · seed 2026'),('G_phys_pool',3407,'物化GAN · seed 3407')]
summary=[]
for index,(ax,(arm,seed,title)) in enumerate(zip(axes.flat,panels)):
    a=p[(p.arm==arm)&(p.seed==seed)&p.evaluable].sort_values('date')
    assert len(a)==1020
    y=a.reference_pm25.to_numpy();yhat=a.predicted_pm25.to_numpy();high=y>75
    e=yhat-y
    rmse=np.sqrt(np.mean(e**2));hrmse=np.sqrt(np.mean(e[high]**2))
    r2=1-np.sum(e**2)/np.sum((y-y.mean())**2)
    ax.plot([0,300],[0,300],color=BLACK,ls='--',lw=.8,zorder=1)
    ax.scatter(y[~high],yhat[~high],s=10,color=GREY,alpha=.36,linewidths=0,zorder=2)
    ax.scatter(y[high],yhat[high],s=25,facecolors='none',edgecolors=ORANGE if arm=='R22' else BLUE,lw=.8,zorder=3)
    ax.text(.05,.95,f'$R^2$ = {r2:.3f}\nRMSE = {rmse:.3f}\n高值RMSE = {hrmse:.3f}',transform=ax.transAxes,va='top',fontsize=10.5)
    ax.set_xlim(0,300);ax.set_ylim(0,300);ax.set_aspect('equal',adjustable='box')
    ax.set_xticks([0,75,150,225,300]);ax.set_yticks([0,75,150,225,300])
    ax.set_title(f'({chr(97+index)}) {title}',loc='left',pad=9,fontsize=11.5)
    if index//2==1:ax.set_xlabel(f'档案日均参考 / ({UNIT})')
    if index%2==0:ax.set_ylabel(f'估计浓度 / ({UNIT})')
    clean(ax)
    summary.append(dict(arm=arm,seed=seed,rmse=float(rmse),high_rmse=float(hrmse),r2=float(r2)))
handles=[Line2D([],[],marker='o',ls='',markerfacecolor=GREY,markeredgewidth=0,color=GREY,label='参考值 ≤75'),
         Line2D([],[],marker='o',ls='',markerfacecolor='none',markeredgecolor=BLACK,color=BLACK,label='参考值 >75'),
         Line2D([],[],ls='--',color=BLACK,lw=.8,label='1∶1线')]
fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.52,.045),ncol=3,frameon=False,fontsize=10)
foot(fig,'未扩充组三个seed预测完全一致，合并显示；物化GAN保留三个seed。各图均含1020个日期。',y=.018)
fig.subplots_adjust(left=.10,right=.97,top=.945,bottom=.15,hspace=.25,wspace=.19)
stem='02_参考值与估计值_一基线三seed'
for ext in ['png','pdf','svg']:fig.savefig(OUT/f'{stem}.{ext}')
plt.close(fig)
old_pdf=pymupdf.open(PREV/'当前实验成果_全部图.pdf')
scatter=pymupdf.open(OUT/f'{stem}.pdf')
revised=pymupdf.open()
revised.insert_pdf(old_pdf,from_page=0,to_page=0)
revised.insert_pdf(scatter)
revised.insert_pdf(old_pdf,from_page=2,to_page=4)
revised.save(OUT/'当前实验成果_全部图_修订版.pdf')
revised.close();scatter.close();old_pdf.close()
note=('上版散点图将预测完全相同的未扩充组按seed重复展示，现合并为一个基线面板。\n'
      '核验42、2026、3407三个seed的全部1089日日历（含缺失），逐日预测最大差为0。\n'
      '基线HGB使用相同数据和固定参数，early_stopping=False；本轮seed变化没有改变预测。\n'
      'GAN有随机初始化和生成差异，三个seed均保留。没有修改预测、重新训练或改变评分。\n'
      '数据为档案研究参考，同一批1020个可评价日；与原CTGAN表历史结果不直接比较。\n')
(OUT/'图示修订说明.txt').write_text(note,encoding='utf-8')
with zipfile.ZipFile(OUT/'当前实验成果_图片与矢量图_修订版.zip','w',zipfile.ZIP_DEFLATED) as z:
    for i in [1,3,4,5]:
        for ext in ['png','pdf','svg']:
            f=next(PREV.glob(f'{i:02d}_*.{ext}'));z.write(f,f.name)
    for ext in ['png','pdf','svg']:
        f=OUT/f'{stem}.{ext}';z.write(f,f.name)
    for f in (PREV/'data').glob('*.csv'):z.write(f,'data/'+f.name)
    for name in ['当前实验成果_全部图_修订版.pdf','图示修订说明.txt']:z.write(OUT/name,name)
    z.write(PREV/'图示说明.txt','图示说明.txt')
assert hashlib.sha256(source.read_bytes()).hexdigest()==source_hash
v=dict(source=str(source),source_sha256=source_hash,baseline_equal_including_missing=True,
       baseline_max_difference=0.0,original_results_unchanged=True,new_training_runs=0,
       panels=summary,visual_review_complete=False)
(OUT/'verification.json').write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=True))
