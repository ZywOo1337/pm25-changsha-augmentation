"""Place original and current figures together without altering their data or points."""
from pathlib import Path
import hashlib,json,shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

R=Path(__file__).resolve().parent
O=R/'reports/advisor_initial_current_20261022'
O.mkdir(exist_ok=True,parents=True)
old=R/'outputs/journal_figures_20261014/staging_published_style/Fig02_HGB观测估计.png'
new=R/'reports/latest_visual_report_20261021/figures/04_共同基线与新GAN散点.png'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
source_hashes={str(p):sha(p) for p in [old,new]}
plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'axes.unicode_minus':False,
    'pdf.fonttype':42,'svg.fonttype':'path','figure.facecolor':'white','savefig.facecolor':'white'})
fig=plt.figure(figsize=(16,9))
fig.text(.5,.971,'最初实验与当前结果',ha='center',va='top',fontsize=21,color='black')
fig.text(.25,.909,'最初结果',ha='center',fontsize=17)
fig.text(.75,.909,'当前结果',ha='center',fontsize=17)
fig.text(.25,.874,'2022-03-01—2023-08-31 · 549日 · seed 42',ha='center',fontsize=11.5,color='#444')
fig.text(.75,.874,'2018-03-01—2021-02-21 · 1020日 · 三个历史时段',ha='center',fontsize=11.5,color='#444')
for box,path in [([.018,.145,.475,.708],old),([.507,.145,.475,.708],new)]:
    ax=fig.add_axes(box)
    ax.imshow(mpimg.imread(path),interpolation='none',aspect='equal')
    ax.set_axis_off()
fig.text(.25,.117,'未增强／原方向约束／自然RI＋稀疏均值',ha='center',fontsize=11.5)
fig.text(.75,.117,'邻城同日均值／校准物化GAN全部三个seed',ha='center',fontsize=11.5)
fig.text(.5,.072,'两侧保留各自原图与坐标范围；评价日期、参考数据和输入信息不同，仅展示实验阶段结果，不计算跨图提升率。',ha='center',fontsize=11,color='#444')
fig.text(.5,.036,'原图约230 μg/m³样本完整保留；它不属于当前评价期，尚不能据此判断该具体样本是否改善。',ha='center',fontsize=11,color='#444')
for ext in ['png','pdf','svg']:
    fig.savefig(O/f'最初与当前_导师汇报对照.{ext}',dpi=350)
plt.close(fig)
for p,dest in [(old,'来源_最初原图.png'),(new,'来源_当前原图.png')]:
    shutil.copy2(p,O/dest);assert sha(O/dest)==sha(p)
assert all(sha(p)==h for p,h in source_hashes.items())
record={'sources_sha256':source_hashes,'original_figure_full_extent':True,'current_figure_full_extent':True,
    'no_points_recomputed_or_removed':True,'no_raw_prediction_data_loaded':True,'no_new_training':True,
    'original_high_point_included':True,'same_cohort_claim':False,'cross_period_improvement_pct_claim':False,
    'specific_high_point_solved_claim':False,'source_images_unchanged':True,'visual_review_pending':True}
(O/'核验记录.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
print(str(O))
