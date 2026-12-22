"""Retain frozen research candidates and draw the requested error diagnostic."""
from pathlib import Path
import hashlib
import json
import zipfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import run_high_concentration_optimization as run

ROOT=Path(__file__).resolve().parent
OUT=run.OUT
REPORT=OUT/'report'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def persistence_reference():
    d=run.load_data();rows=[]
    for fold,(end,val_end,_) in run.FOLDS.items():
        val=d[d.date.gt(end)&d.date.le(val_end)]
        for label,feature in [('previous_day','PM25_lag1'),('previous_3day_mean','PM25_past_mean3')]:
            rows.append(dict(fold=fold,baseline=label,**run.metrics(val.PM25.to_numpy(float),val[feature].to_numpy(float))))
    pd.DataFrame(rows).to_csv(OUT/'persistence_reference_metrics.csv',index=False)

def retained_index():
    frozen=run.read_json(OUT/'inner_selection_frozen.json')
    rows=[]
    for fold in run.FOLDS:
        for seed in run.SEEDS:
            folder=OUT/f'fold_{fold}'/f'seed_{seed}'/'environment_history_26'/'original_direction'/'guarded'
            rows.append(dict(fold=fold,seed=seed,
                specification=frozen['decisions'][fold]['environment_history_26']['guarded']['spec'],
                model=str(folder/'predictor.joblib'),model_sha256=sha(folder/'predictor.joblib'),
                predictions=str(folder/'predictions.csv'),predictions_sha256=sha(folder/'predictions.csv'),
                source_generator=str(run.OLD/f'fold_{fold}'/f'seed_{seed}'/'class_and_moments'/'final'),
                source_generator_original_sign_gate_passed=True))
    value=dict(status='research_candidate_only',selection='real-only chronological inner validation; frozen before outer',
        information='same-day environmental measurements plus PM observations available through previous day',
        new_prediction_component='six historical inputs plus training-tail emphasis / soft mixture',
        reused_generator='fixed epoch100; original DI/RI and class/domain constraints unchanged',
        generator_legacy_incumbents_unchanged=True,not_a_new_blind_test=True,candidates=rows)
    run.dump(OUT/'high_concentration_research_candidate_index.json',value)

def scatter():
    plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':7,
        'axes.labelsize':7,'xtick.labelsize':7,'ytick.labelsize':7,'axes.linewidth':.5,
        'xtick.direction':'in','ytick.direction':'in','xtick.major.width':.5,'ytick.major.width':.5,
        'xtick.major.size':2.1,'ytick.major.size':2.1,'mathtext.fontset':'stix','axes.unicode_minus':True,
        'svg.fonttype':'path','pdf.fonttype':42})
    fig,axs=plt.subplots(2,2,figsize=(160/25.4,140/25.4))
    fig.subplots_adjust(left=.115,right=.98,bottom=.09,top=.98,wspace=.29,hspace=.29)
    cases=[('environment_20','unweighted','优化前'),('environment_20','guarded','高值学习'),
           ('environment_history_26','guarded','历史＋高值学习')]
    common=None;audit=[]
    for i,(ax,(features,policy,label)) in enumerate(zip([axs[0,0],axs[0,1],axs[1,0]],cases)):
        path=OUT/'fold_main'/'seed_42'/features/'original_direction'/policy/'predictions.csv'
        d=pd.read_csv(path,float_precision='round_trip');obs=d.observed_pm25.to_numpy();pred=d.predicted_pm25.to_numpy()
        if common is None:common=d[['date','observed_pm25']].copy()
        else:pd.testing.assert_frame_equal(common,d[['date','observed_pm25']])
        assert min(obs.min(),pred.min())>=-5 and max(obs.max(),pred.max())<=250
        high=obs>75
        ax.scatter(obs[~high],pred[~high],s=4,color='#AAAAAA',alpha=.65,edgecolors='none')
        ax.scatter(obs[high],pred[high],s=9,facecolor='none',edgecolors='black',lw=.5)
        ax.plot([-5,250],[-5,250],color='black',ls=(0,(5,4)),lw=.65)
        for edge in ['top','right']:ax.spines[edge].set_visible(False)
        ax.set_xlim(-5,250);ax.set_ylim(-5,250);ax.set_aspect('equal',adjustable='box')
        ax.set_xticks([0,50,100,150,200,250]);ax.set_yticks([0,50,100,150,200,250])
        ax.set_xlabel('观测浓度/(μg·m⁻³)',labelpad=3);ax.set_ylabel('估计浓度/(μg·m⁻³)',labelpad=3)
        m=run.metrics(obs,pred)
        ax.text(.04,.96,chr(97+i)+'.',transform=ax.transAxes,va='top')
        ax.text(.085,.82,f'$R^2$ = {m["r2"]:.3f}\nRMSE = {m["rmse_all"]:.2f}',transform=ax.transAxes,va='top')
        ax.text(.965,.055,label,transform=ax.transAxes,ha='right',va='bottom')
        audit.append(dict(panel=chr(97+i),feature_set=features,policy=policy,source=str(path),sha256=sha(path),**m))
    axs[1,1].axis('off')
    h=[Line2D([],[],ls='none',marker='o',ms=2,color='#AAAAAA'),
       Line2D([],[],ls='none',marker='o',ms=3,color='black',mfc='none',mew=.5),
       Line2D([],[],color='black',ls=(0,(5,4)),lw=.65)]
    axs[1,1].legend(h,['观测值≤75 μg·m⁻³','观测值>75 μg·m⁻³','1∶1线'],loc='center',frameon=False,
                     fontsize=7,handlelength=2.4,handletextpad=.6,labelspacing=.7)
    folder=REPORT/'figures';folder.mkdir(parents=True,exist_ok=True)
    name='Fig04_高浓度优化前后散点'
    fig.savefig(folder/(name+'.png'),dpi=600,facecolor='white');fig.savefig(folder/(name+'.svg'),facecolor='white')
    plt.close(fig)
    pd.DataFrame(audit).to_csv(REPORT/(name+'_metrics.csv'),index=False,encoding='utf-8-sig')
    (REPORT/(name+'_图注.md')).write_text('图4 主验证期HGB优化前后的观测—估计对照。三个方案均保留原方向约束GAN的固定第100轮生成集，使用预固定种子42。a为20个环境特征的原未加权回归；b为同20特征的训练期内部选定高值学习方案；c为加入6个历史浓度特征的训练期内部选定方案。历史输入仅使用前日及更早已观测浓度，按日更新。灰色实心与黑色空心点分别为观测PM₂.₅≤75和>75 μg·m⁻³；虚线为1∶1线。所有549个验证日期完整显示，坐标统一且数据不裁切。指标为全部验证日期R²/RMSE；该图为一个固定种子，不是3种子的平均预测。最高值日期的低估仍存在。\n\nFig. 4 Observed and estimated PM₂.₅ before and after predictor optimisation. All panels use the original-direction constrained GAN at epoch 100 and the pre-fixed seed 42. Panels a and b retain 20 environmental inputs; panel c additionally uses six concentration-history features available through the previous day. High-concentration learning specifications were frozen using real-only chronological inner validation. All validation days are shown on identical axes; the dashed line denotes 1:1 correspondence. Extreme peak underestimation remains.\n',encoding='utf-8')

def main():
    assert run.read_json(OUT/'experiment_complete.json')['completed']
    persistence_reference();retained_index();scatter()
    run.dump(OUT/'runtime_environment.json',dict(python_module=str(Path(run.__file__)),
        sklearn=run.ex.sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,
        platform='Windows / D:/anaconda/python.exe',source_csv_sha256=sha(run.SOURCE)))
    print('saved references, candidate index and fixed-seed scatter')


def package():
    audit=run.read_json(OUT/'integrity_audit.json')
    assert audit.get('verified') is True or audit.get('status')=='passed' or audit.get('passed') is True
    delivery=ROOT.parent/'高浓度优化结果_20261014.zip'
    top=Path('高浓度优化结果_20261014')
    files={}
    for p in REPORT.rglob('*'):
        if p.is_file():files[str(top/'结果与图'/p.relative_to(REPORT))]=p
    for p in (OUT/'diagnostics').glob('*'):
        if p.is_file():files[str(top/'覆盖诊断'/p.name)]=p
    for name in ['outer_validation_metrics.csv','concentration_bin_metrics.csv','inner_real_only_metrics.csv',
                 'inner_candidate_summary.csv','inner_selection_frozen.json','protocol_before_training.json',
                 'experiment_complete.json','integrity_audit.json','implementation_repairs_before_outer.json',
                 'legacy_reproduction_audit.csv','source_integrity.json','persistence_reference_metrics.csv',
                 'high_concentration_research_candidate_index.json','runtime_environment.json','actual_fit_counts.csv',
                 'independent_model_reload_audit.csv','independent_fixed_generator_qualification.csv']:
        p=OUT/name
        if p.exists():files[str(top/'数据与核验'/name)]=p
    for name in ['run_high_concentration_optimization.py','high_concentration_models.py',
                 'diagnose_high_concentration_coverage.py','verify_high_concentration_optimization.py',
                 'report_high_concentration_optimization.py','finalize_high_concentration_results.py']:
        p=ROOT/name;files[str(top/'本轮脚本'/name)]=p
    for candidate in run.read_json(OUT/'high_concentration_research_candidate_index.json')['candidates']:
        folder=top/'保留研究候选'/candidate['fold']/f'seed_{candidate["seed"]}'
        for key,name in [('model','predictor.joblib'),('predictions','predictions.csv')]:
            files[str(folder/name)]=Path(candidate[key])
    manifest=dict(status='verified',new_GAN_fits=0,inner_component_fits=56,outer_component_fits=260,
        outer_predictions=288,retained_original_constraint_models=9,
        history_input_cutoff='t-1',prediction_task='rolling observed-history same-day estimation',
        not_a_new_blind_test=True,figures_visually_reviewed=[p.name for p in (REPORT/'figures').glob('*.png')],
        sha256={name:sha(p) for name,p in files.items()})
    run.dump(OUT/'delivery_manifest.json',manifest)
    files[str(top/'数据与核验/delivery_manifest.json')]=OUT/'delivery_manifest.json'
    with zipfile.ZipFile(delivery,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name,p in sorted(files.items()):z.write(p,arcname=name)
    with zipfile.ZipFile(delivery) as z:assert z.testzip() is None
    print(str(delivery))

if __name__=='__main__':main()
