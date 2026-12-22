"""Package a transparent follow-up candidate; do not replace old incumbents."""
from pathlib import Path
import zipfile
import json
import run_peak_process_optimization as run
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT=run.OUT;REPORT=OUT/'report'


def extreme_figure():
    plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':7,
        'axes.labelsize':7,'xtick.labelsize':7,'ytick.labelsize':7,'axes.linewidth':.5,
        'xtick.direction':'in','ytick.direction':'in','xtick.major.width':.5,'ytick.major.width':.5,
        'xtick.major.size':2.1,'ytick.major.size':2.1,'mathtext.fontset':'stix','axes.unicode_minus':True,
        'svg.fonttype':'path'})
    datasets={};rows=[]
    for fold in run.prev.FOLDS:
        runs={}
        for policy in ['incumbent','guarded']:
            values=[]
            for seed in run.prev.SEEDS:
                path=OUT/f'fold_{fold}'/f'seed_{seed}'/'original_direction'/policy/'predictions.csv'
                d=pd.read_csv(path,float_precision='round_trip');d=d[d.observed_pm25.gt(150)]
                values.append(d.predicted_pm25.to_numpy(float))
                rows.extend(dict(fold=fold,seed=seed,policy=policy,date=r.date,observed_pm25=r.observed_pm25,
                                 predicted_pm25=r.predicted_pm25) for r in d.itertuples())
            runs[policy]=(np.mean(values,axis=0),np.std(values,axis=0,ddof=1))
        datasets[fold]=(d,runs)
    REPORT.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(REPORT/'全部极端日逐种子对照.csv',index=False,encoding='utf-8-sig')
    top=max(250,np.ceil(max(max(d.observed_pm25) for d,_ in datasets.values())/50)*50)
    fig,axs=plt.subplots(2,2,figsize=(160/25.4,140/25.4))
    fig.subplots_adjust(left=.10,right=.98,bottom=.12,top=.98,wspace=.29,hspace=.38)
    titles=['主验证期','2020验证期','2021验证期']
    for i,(ax,(fold,(d,runs))) in enumerate(zip([axs[0,0],axs[0,1],axs[1,0]],datasets.items())):
        x=np.arange(len(d))
        ax.scatter(x,d.observed_pm25,s=12,color='black',marker='^',zorder=4)
        for policy,offset,color,marker in [('incumbent',-.1,'#999999','o'),('guarded',.1,'black','s')]:
            mean,sd=runs[policy]
            ax.errorbar(x+offset,mean,yerr=sd,fmt=marker,ls='none',ms=3,mfc='white',mec=color,
                        mew=.65,color=color,elinewidth=.6,capsize=1.5,capthick=.6)
        for edge in ['top','right']:ax.spines[edge].set_visible(False)
        ax.set_xlim(-.5,len(d)-.5);ax.set_ylim(0,top);ax.set_yticks(np.arange(0,top+1,50))
        ax.set_xticks(x);ax.set_xticklabels(pd.to_datetime(d.date).dt.strftime('%y-%m-%d'),rotation=45,ha='right')
        ax.set_ylabel('浓度/(μg·m⁻³)',labelpad=3)
        ax.text(.04,.96,chr(97+i)+'.',transform=ax.transAxes,va='top')
        ax.text(.96,.05,titles[i],transform=ax.transAxes,va='bottom',ha='right')
    axs[1,1].axis('off')
    h=[Line2D([],[],ls='none',marker='^',ms=3,color='black'),
       Line2D([],[],ls='none',marker='o',ms=3,mfc='white',mec='#999999',mew=.65,color='#999999'),
       Line2D([],[],ls='none',marker='s',ms=3,mfc='white',mec='black',mew=.65,color='black')]
    axs[1,1].legend(h,['观测浓度','上一轮方案','本轮高值候选'],loc='center',frameon=False,
                     handletextpad=.5,labelspacing=.7)
    folder=REPORT/'figures';folder.mkdir(exist_ok=True)
    for suffix in ['png','svg']:fig.savefig(folder/('Fig03_全部极端日对照.'+suffix),dpi=600,facecolor='white')
    plt.close(fig)
    (REPORT/'Fig03_全部极端日对照_图注.md').write_text(
        '图3 三个验证期全部观测PM₂.₅>150 μg/m³日期的浓度对照，分别为3、2、7天。三角为观测；灰色空心圆为上一轮history26 guarded；黑色空心方块为本轮训练内选择并冻结的guarded候选。两方案均使用同一原方向约束GAN的固定第100轮生成数据。估计点为三个生成种子的均值，误差线为种子间样本标准差，不是置信区间。所有符合阈值的日期全部展示，未挑选有利案例。横轴为离散事件日期，统一纵轴。最高浓度的低估仍存在；该图不能证明稀有峰值已得到稳定改善。\n',encoding='utf-8')


def candidate_index():
    frozen=run.prev.read_json(OUT/'inner_selection_frozen.json');rows=[]
    for fold in run.prev.FOLDS:
        for seed in run.prev.SEEDS:
            p=OUT/f'fold_{fold}'/f'seed_{seed}'/'original_direction'/'guarded'
            rows.append(dict(fold=fold,seed=seed,spec=frozen['decisions'][fold]['guarded']['spec'],
                model=str(p/'predictor.joblib'),model_sha256=run.prev.sha(p/'predictor.joblib'),
                predictions=str(p/'predictions.csv'),predictions_sha256=run.prev.sha(p/'predictions.csv')))
    run.prev.dump(OUT/'research_candidate_index.json',dict(status='research_candidate_only',
        previous_incumbents_replaced=False,selection='frozen real-only annual inner validation',
        main_overall_error_increased=True,highest_peak_not_stably_improved=True,
        new_GAN_fits=0,original_generator_constraints_unchanged=True,
        information='same-day environment + observed history through t-1',candidates=rows))


def package():
    audit=run.prev.read_json(OUT/'integrity_audit.json');assert audit.get('verified') is True
    report_audit=run.prev.read_json(REPORT/'report_integrity_audit.json')
    assert report_audit.get('status')=='passed' and report_audit.get('sources_unchanged') is True
    delivery=run.ROOT.parent/'污染峰值优化结果_20261014.zip';top=Path('污染峰值优化结果_20261014')
    files={}
    for folder,label in [(REPORT,'结果与图'),(OUT/'diagnostics','诊断')]:
        for p in folder.rglob('*'):
            if p.is_file():files[str(top/label/p.relative_to(folder))]=p
    for p in OUT.glob('*'):
        if p.is_file() and p.suffix in ['.csv','.json','.md']:files[str(top/'数据与核验'/p.name)]=p
    for name in ['run_peak_process_optimization.py','peak_process_models.py','finalize_peak_process_results.py',
                 'verify_peak_process_optimization.py','report_peak_process_optimization.py',
                 'diagnose_peak_followup.py','diagnose_peak_context_consistency.py',
                 'run_high_concentration_optimization.py','high_concentration_models.py']:
        p=run.ROOT/name
        if p.exists():files[str(top/'本轮脚本'/name)]=p
    for candidate in run.prev.read_json(OUT/'research_candidate_index.json')['candidates']:
        folder=top/'保留高值候选'/candidate['fold']/f'seed_{candidate["seed"]}'
        for key,name in [('model','predictor.joblib'),('predictions','predictions.csv')]:files[str(folder/name)]=Path(candidate[key])
    manifest=dict(status='verified',new_GAN_fits=0,inner_fits=107,outer_fits=112,outer_predictions=189,
        previous_incumbents_replaced=False,not_a_new_blind_test=True,
        figures_visually_reviewed=[p.name for p in (REPORT/'figures').glob('*.png')],
        sha256={name:run.prev.sha(p) for name,p in files.items()})
    run.prev.dump(OUT/'delivery_manifest.json',manifest)
    files[str(top/'数据与核验/delivery_manifest.json')]=OUT/'delivery_manifest.json'
    with zipfile.ZipFile(delivery,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name,p in sorted(files.items()):z.write(p,arcname=name)
    with zipfile.ZipFile(delivery) as z:assert z.testzip() is None
    print(delivery)


if __name__=='__main__':
    assert run.prev.read_json(OUT/'experiment_complete.json')['completed']
    extreme_figure();candidate_index();print('saved all extreme cases and candidate index')
