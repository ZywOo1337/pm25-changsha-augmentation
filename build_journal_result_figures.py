"""Publication-size figures drawn solely from archived validation experiments.

The only new calculations are paired changes and diagnostic summaries of saved
validation predictions. No model is loaded, fitted, selected, or test-scored.
"""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

import build_journal_prediction_diagnostics as diagnostics
import build_journal_chemistry_panels as chemistry

ROOT = Path(__file__).resolve().parent
AUDIT = ROOT / 'outputs/clean_figures_20261014/data_audit'
STAGING = ROOT / 'outputs/journal_figures_20261014'
OUT = ROOT.parent / '论文图_环境科学学报风格_20261014'
DATA = OUT / '数据'
MM = 1 / 25.4
FOLDS = ['main', 'historical_2020', 'historical_2021']
FOLD_LABELS = ['主验证期', '2020验证期', '2021验证期']
KINDS = ['rf', 'hgb', 'svr']
PROFILES = ['real_only', 'bootstrap_0.30', 'original_direction_baseline',
            'natural_reference_ri', 'natural_reference_ri_sparse_means']
LABELS = ['未增强', '配额重采样', '原方向约束', '自然RI', '自然RI＋稀疏均值']
COLORS = ['#666666', '#A0A5AB', '#3B6D9A', '#8DA6A7', '#3D8B75']
MARKERS = ['o', 'D', 's', 'v', '^']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def style():
    diagnostics.style()
    plt.rcParams.update({'svg.fonttype': 'path', 'axes.unicode_minus': True,
                         'font.size': 8.5, 'xtick.labelsize': 8, 'ytick.labelsize': 8})


def clean_axes(ax):
    for edge in ['top', 'right']:
        ax.spines[edge].set_visible(False)
    for edge in ['bottom', 'left']:
        ax.spines[edge].set_linewidth(.6)
    ax.tick_params(direction='in', width=.6, length=2.7, pad=3)


def fig_performance(summary):
    selected = summary.loc[summary.profile.isin(PROFILES)].copy()
    assert len(selected) == 45 and selected.seed_count.eq(3).all()
    assert not selected.duplicated(['fold', 'profile', 'kind']).any()
    selected.to_csv(DATA / 'Fig01_误差对比.csv', index=False, encoding='utf-8-sig')
    fig, axs = plt.subplots(2, 3, figsize=(180*MM, 125*MM))
    fig.subplots_adjust(left=.104, right=.987, bottom=.08, top=.855, wspace=.24, hspace=.37)
    handles = [Line2D([], [], marker=m, linestyle='none', color=c,
                      markerfacecolor='white' if p.startswith('bootstrap') else c,
                      markersize=4.1, markeredgewidth=.65, label=l)
               for p, c, m, l in zip(PROFILES, COLORS, MARKERS, LABELS)]
    fig.legend(handles, LABELS, ncol=3, loc='upper center', bbox_to_anchor=(.54,.995),
               frameon=False, handletextpad=.35, columnspacing=1.5, labelspacing=.6)
    for row, metric in enumerate(['rmse_all', 'rmse_pollution']):
        low = float((selected[metric+'_mean'] - selected[metric+'_std']).min())
        high = float((selected[metric+'_mean'] + selected[metric+'_std']).max())
        pad = (high-low)*.12
        ylim = (low-pad, high+pad)
        for col, (fold, flabel) in enumerate(zip(FOLDS, FOLD_LABELS)):
            ax = axs[row, col]
            part = selected[selected.fold.eq(fold)]
            for j, (profile, color, marker) in enumerate(zip(PROFILES, COLORS, MARKERS)):
                s = part[part.profile.eq(profile)].set_index('kind').loc[KINDS]
                ax.errorbar(np.arange(3)+(j-2)*.115, s[metric+'_mean'],
                            yerr=s[metric+'_std'], fmt=marker, color=color,
                            markerfacecolor='white' if profile.startswith('bootstrap') else color,
                            markeredgewidth=.55, markersize=3.9,
                            elinewidth=.65, capsize=1.7, capthick=.65, zorder=3)
            count = int(part.iloc[0]['n' if row == 0 else 'n_pollution'])
            ax.set_title(f'({chr(97+row*3+col)})  {flabel}  n={count}', loc='left', pad=7)
            clean_axes(ax)
            ax.set_xticks(np.arange(3), ['RF', 'HGB', 'SVR'])
            ax.set_xlim(-.55,2.55)
            ax.set_ylim(*ylim)
            if row == 0:
                ax.set_yticks([16,18,20,22])
            else:
                ax.set_yticks([40,45,50,55,60])
            if col == 0:
                ax.set_ylabel(('整体' if row == 0 else 'PM₂.₅>75')+' RMSE/(μg·m⁻³)', labelpad=4)
    return fig


def threshold_data():
    folder = ROOT / 'outputs/correlation_threshold_gan_20261014'
    pair_source = folder / 'paired_fixed100_threshold_comparisons.csv'
    gan_source = folder / 'validation_metrics.csv'
    ref_source = folder / 'reference_metrics.csv'
    paired = pd.read_csv(pair_source, float_precision='round_trip')
    assert len(paired) == 27
    assert paired.checkpoint_strategy_before.eq('final').all()
    assert paired.checkpoint_strategy_after.eq('final').all()
    assert paired.n_before.eq(paired.n_after).all()
    assert paired.n_pollution_before.eq(paired.n_pollution_after).all()
    rows = []
    for _, r in paired.iterrows():
        for metric in ['rmse_all', 'rmse_pollution']:
            before, after = float(r[metric+'_before']), float(r[metric+'_after'])
            delta = 100*(after-before)/before
            assert np.isclose(delta, r['delta_'+metric+'_pct'], atol=1e-11, rtol=0)
            rows.append(dict(fold=r.fold, seed=int(r.seed), kind=r.kind, metric=metric,
                             comparison='threshold_0.20_vs_0.30', reference_value=before,
                             threshold_0_20_value=after, change_pct=delta))
    gan = pd.read_csv(gan_source, float_precision='round_trip')
    gan = gan.loc[gan.checkpoint_strategy.eq('final')].copy()
    ref = pd.read_csv(ref_source, float_precision='round_trip')
    ref = ref.loc[ref.role.eq('bootstrap')].copy()
    assert len(gan) == len(ref) == 27
    paired_boot = gan.merge(ref, on=['fold','seed','kind'], suffixes=('_gan','_bootstrap'),
                            validate='one_to_one')
    assert paired_boot.n_gan.eq(paired_boot.n_bootstrap).all()
    assert paired_boot.n_pollution_gan.eq(paired_boot.n_pollution_bootstrap).all()
    assert paired_boot.n_generated_gan.eq(paired_boot.n_generated_bootstrap).all()
    for _, r in paired_boot.iterrows():
        for metric in ['rmse_all', 'rmse_pollution']:
            before, after = float(r[metric+'_bootstrap']), float(r[metric+'_gan'])
            rows.append(dict(fold=r.fold, seed=int(r.seed), kind=r.kind, metric=metric,
                             comparison='threshold_0.20_vs_matched_bootstrap', reference_value=before,
                             threshold_0_20_value=after, change_pct=100*(after-before)/before))
    perseed = pd.DataFrame(rows)
    result = perseed.groupby(['fold','kind','metric','comparison'], as_index=False).change_pct.agg(
        mean='mean', std='std', count='count')
    assert len(perseed) == 108 and len(result) == 36 and result['count'].eq(3).all()
    perseed.to_csv(DATA / 'FigS1_阈值配对变化_逐种子.csv', index=False, encoding='utf-8-sig')
    result.to_csv(DATA / 'FigS1_阈值配对变化_均值标准差.csv', index=False, encoding='utf-8-sig')
    return result, [pair_source, gan_source, ref_source]


def fig_threshold(summary):
    fig, axs = plt.subplots(2, 3, figsize=(180*MM,120*MM))
    fig.subplots_adjust(left=.104,right=.987,bottom=.08,top=.865,wspace=.25,hspace=.36)
    comparisons = ['threshold_0.20_vs_0.30','threshold_0.20_vs_matched_bootstrap']
    colors = ['#C07F42','#666666']
    markers = ['o','s']
    labels = ['0.20相对0.30 GAN','0.20 GAN相对配额重采样']
    for row, metric in enumerate(['rmse_all','rmse_pollution']):
        sub = summary[summary.metric.eq(metric)]
        low = float((sub['mean']-sub['std']).min())
        high = float((sub['mean']+sub['std']).max())
        radius = max(abs(low),abs(high))*1.14
        for col,(fold,flabel) in enumerate(zip(FOLDS,FOLD_LABELS)):
            ax=axs[row,col]
            for j,(comparison,color,marker) in enumerate(zip(comparisons,colors,markers)):
                s=sub[sub.fold.eq(fold)&sub.comparison.eq(comparison)].set_index('kind').loc[KINDS]
                ax.errorbar(np.arange(3)+(j-.5)*.16,s['mean'],yerr=s['std'],fmt=marker,
                            color=color,markersize=4.1,elinewidth=.65,capsize=1.8,capthick=.65,
                            markerfacecolor=color if j==0 else 'white',markeredgewidth=.65,zorder=3)
            ax.axhline(0,color='#888888',lw=.6,ls=(0,(4,3)),zorder=1)
            ax.set_title(f'({chr(97+row*3+col)})  {flabel}',loc='left',pad=7)
            ax.set_xticks(np.arange(3),['RF','HGB','SVR'])
            ax.set_xlim(-.45,2.45); ax.set_ylim(-radius,radius)
            clean_axes(ax)
            if col==0:
                ax.set_ylabel(('整体' if row==0 else 'PM₂.₅>75')+' RMSE变化/%',labelpad=4)
    handles=[Line2D([],[],linestyle='none',marker=m,color=c,
                    markerfacecolor=c if j==0 else 'white',markersize=4.1,markeredgewidth=.65)
             for j,(m,c) in enumerate(zip(markers,colors))]
    fig.legend(handles,labels,ncol=2,loc='upper center',bbox_to_anchor=(.54,.98),frameon=False,
               handletextpad=.35,columnspacing=1.6)
    return fig


def write_captions():
    first = '''图1 不同数据扩充及RI约束方案的PM₂.₅估计误差。上、下两行分别表示全验证期与观测PM₂.₅>75 μg·m⁻³日期的RMSE；三列为主、2020和2021验证期，n为相应日期数。符号和误差线分别为3个随机种子（42、2026、3407）的均值与样本标准差（ddof=1），不代表预测置信区间。所有GAN使用第100轮生成器，AP特征筛选阈值为0.30，生成配额上限约为训练端点的5%，生成样本在估计器中的权重为0.25。配额重采样采用相同类别配额。未增强指使用用户提供的最终CTGAN插补数据直接训练，不能解释为插补前的原始数据。RF、HGB和SVR使用相同验证日期与观测值，全部数值来自保存的验证结果。\n\nFig. 1 RMSE of PM₂.₅ estimation under different augmentation and RI-constraint schemes. Rows show the full-period and observed-concentration >75 μg·m⁻³ results; columns show the main, 2020 and 2021 validation periods. Symbols and error bars represent the mean and sample standard deviation over three seeds, not prediction confidence intervals. All GANs use epoch 100, an AP feature-screening threshold of 0.30, and the same capped augmentation quotas. Quota resampling uses matching class quotas. The unaugmented baseline uses the supplied final CTGAN-imputed dataset.\n\n'''
    prediction = (STAGING/'figure_data/prediction_diagnostics/figure_captions.md').read_text(encoding='utf-8')
    chem_cn = (STAGING/'staging/chemistry_journal_captions.md').read_text(encoding='utf-8')
    # Put English captions immediately after each corresponding Chinese caption.
    chem_parts = chem_cn.strip().split('\n\n')
    assert len(chem_parts) == 2
    chem_en = [
        'Fig. 4 Chemical fidelity and within-class dispersion under different RI constraints. Panels (a–c) show quota-weighted absolute class-mean shifts in NO₂, ozone MDA8, and RI_proxy for sparse classes with fewer than 10 real training endpoints. Each variable is evaluated separately, with RI_proxy = NO₂ + MDA8. Panel (d) shows the ratio of quota-weighted within-class standard-deviation RMS, sqrt(Σp_c σ²_gen,c)/sqrt(Σp_c σ²_real,c), for PM₂.₅ across positive-quota classes; p_c=q_c/Σq_c and the dashed line denotes unity. This is not the weighted mean of classwise standard-deviation ratios. Symbols and error bars show the mean and sample standard deviation across three generator seeds at epoch 100. The AP screening threshold is 0.30. Finite quotas affect estimates of within-class dispersion.',
        'Fig. 5 RI-constraint qualification and moment feasibility under the quota distribution. (a) Pass rates at epoch 100 under the original and natural-reference gates, based on nine runs per scheme (three validation folds × three seeds). The original gate evaluates RI under generated quotas; the natural-reference gate reweights generated rows by training class frequency, with weights proportional to N_c/q_c. Both retain the common DI, quota, class, and domain checks. Hatched blocks and dashes indicate an inapplicable natural-reference gate. (b) Upper bound U on PM₂.₅–RI covariance when real per-class means and standard deviations are held exact. A negative U rules out a nonnegative quota-population covariance under exact moment preservation; a nonnegative U alone does not prove feasibility. Both historical folds have three zero-quota AP classes at thresholds 0.20 and 0.25; their real samples remain in estimator training.',
    ]
    last = '''图S1 相关特征筛选阈值0.20的配对误差变化。橙色圆点比较0.20与0.30原方向约束GAN，空心方点比较0.20 GAN与按0.20类别配额匹配的重采样。上、下两行分别为整体及PM₂.₅>75日期的RMSE变化；负值表示0.20 GAN误差较低。每个种子先计算100×(RMSE₀.₂₀−RMSE参考)/RMSE参考，再对3个种子求均值和样本标准差。该统计方式与“均值RMSE之比”略有不同。生成器固定第100轮，两个GAN采用同一原方向门槛。改变阈值同时改变AP类别及配额，本图不属于保持类别不变的单项消融。0.25仅做训练数据聚类及协方差审计，没有对应估计实验。\n\nFig. S1 Paired relative RMSE changes for the feature-screening threshold of 0.20. Filled circles compare the 0.20 and 0.30 GANs with the original directional gate; open squares compare the 0.20 GAN with class-quota-matched resampling. Rows show overall and >75 μg·m⁻³ RMSE. Relative changes are calculated within each seed and then summarized as mean ± sample standard deviation across three seeds; negative values favor the 0.20 GAN. All generators use epoch 100. Changing the threshold also changes AP classes and quotas. Threshold 0.25 has no corresponding estimation experiment.\n\n'''
    first = first.replace('不代表预测置信区间。', '不代表预测置信区间。确定性HGB/SVR基准拟合在跨种子比较中复用；不意味着3次独立基准试验。')
    prediction = prediction.replace('数据基准指用户提供的最终数据', '未增强基准指用户提供的最终数据')
    prediction = prediction.replace('该浓度段RMSE', '未增强HGB为同一确定性拟合在跨种子比较中的复用，标准差为0，并非三个独立基准试验。该浓度段RMSE')
    prediction = prediction.replace('Counts above the panels', 'The deterministic unaugmented HGB fit is reused across seed comparisons; its zero SD does not imply three independent baseline fits. Counts above the panels')
    full = first + prediction.strip()+'\n\n'
    for cn,en in zip(chem_parts,chem_en):
        full += cn+'\n\n'+en+'\n\n'
    full += last
    full += '''统计口径与缩写\n\n| 项目 | 定义 |\n|---|---|\n| 主验证期 | 2022-03-01—2023-08-31；549天，其中PM₂.₅>75为33天 |\n| 2020验证期 | 2020-03-01—2021-02-28；365天，其中PM₂.₅>75为47天 |\n| 2021验证期 | 2021-03-01—2022-02-28；365天，其中PM₂.₅>75为39天 |\n| 未增强 | 最终数据直接训练，不额外增加样本 |\n| 原方向约束 | 限额配额GAN＋原配额总体DI/RI方向约束＋类别与类内矩约束 |\n| 自然RI | 训练类别自然频率参考下的RI约束；DI仍按配额总体判定 |\n| 自然RI＋稀疏均值 | 自然RI方案＋稀疏类NO₂和MDA8均值约束 |\n| RI代理 | NO₂＋MDA8；交底书未给出O₃时间聚合口径，因此使用代理标记 |\n| DI | 边界层高度×10 m水平风速；采用数据原单位计算 |\n| RF / HGB / SVR | 随机森林／直方图梯度提升／支持向量回归 |\n| RMSE / MAE / Bias | 均方根误差／平均绝对误差／估计减观测的平均偏差 |\n\n这些图展示同日环境输入下的浓度估计，采用已有时间向前划分的验证结果。验证数据已用于迭代比较，不能作为独立盲测证据；本次没有重新拟合或评价旧测试时段。种子标准差只表示运行间变化。DI/RI总体方向约束属于训练统计先验，不构成化学守恒或反应动力学的验证。强制扩充、限额配额及自然频率RI等是对交底书路线的实现扩展。\n\n图版采用180 mm宽、宋体与Times New Roman、规范单位、多面板和共享图例；宽度是本次排版选择，并非已核实的期刊投稿规定。参考文献及参考图号见《期刊图版参考.md》。\n'''
    (OUT/'图注_中英文.md').write_text(full,encoding='utf-8')


def main():
    for d in [OUT,DATA,OUT/'PNG',OUT/'TIFF',OUT/'SVG']:
        d.mkdir(parents=True,exist_ok=True)
    summary_path = AUDIT/'prediction_summary.csv'
    summary = pd.read_csv(summary_path,float_precision='round_trip')
    assert len(summary)==63 and summary.seed_count.eq(3).all()
    style()
    figures = [('Fig01_模型误差对比',fig_performance(summary))]
    figures.extend(diagnostics.build_figures())
    figures.extend(chemistry.build_figures())
    style()
    threshold,threshold_sources=threshold_data()
    figures.append(('FigS1_筛选阈值的配对效应',fig_threshold(threshold)))
    chemistry.export_data()
    # Keep editable SVG geometry and embedded text outlines independent of fonts.
    plt.rcParams['svg.fonttype']='path'
    for name,_ in figures:
        assert name.startswith('Fig')
    for src in sorted((STAGING/'figure_data/prediction_diagnostics').glob('*')):
        if src.is_file() and src.suffix in ['.csv','.json']:
            shutil.copyfile(src,DATA/src.name)
    scientific_audit = STAGING/'figure_data/independent_scientific_audit.json'
    if scientific_audit.exists():
        shutil.copyfile(scientific_audit,DATA/scientific_audit.name)
    root_audit = STAGING/'figure_data/root_plot_independent_audit.json'
    if root_audit.exists():
        shutil.copyfile(root_audit,DATA/root_audit.name)
    for src in sorted((STAGING/'staging').glob('Fig0[45]*.csv')):
        shutil.copyfile(src,DATA/src.name)
    shutil.copyfile(STAGING/'staging/chemistry_journal_manifest.json',DATA/'化学图表审计.json')
    shutil.copyfile(STAGING/'reference_audit/期刊图版参考.md',OUT/'期刊图版参考.md')
    write_captions()
    source_paths=[summary_path,chemistry.FIDELITY,chemistry.QUALIFICATION,chemistry.THRESHOLDS]+threshold_sources
    input_hashes={str(p):sha(p) for p in source_paths}
    pdf=OUT/'论文图.pdf'
    figure_info=[]
    with PdfPages(pdf,metadata={'Title':'PM2.5实验论文图','Subject':'Saved validation results; paper-size figures','Author':''}) as book:
        for name,fig in figures:
            fig.savefig(OUT/'PNG'/f'{name}.png',dpi=600,facecolor='white')
            fig.savefig(OUT/'TIFF'/f'{name}.tiff',dpi=600,facecolor='white',
                        pil_kwargs={'compression':'tiff_lzw'})
            fig.savefig(OUT/'SVG'/f'{name}.svg',facecolor='white')
            book.savefig(fig,facecolor='white')
            figure_info.append(dict(name=name,width_mm=float(fig.get_figwidth()*25.4),
                                    height_mm=float(fig.get_figheight()*25.4)))
            plt.close(fig)
    assert all(sha(p)==input_hashes[str(p)] for p in source_paths)
    hashes={str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*'))
            if p.is_file() and p.name!='图包核验.json'}
    manifest=dict(figures=figure_info,pages=len(figures),fonts=['SimSun','Times New Roman','STIX'],
                  raster_dpi=600,svg_text='outlines for portable rendering',sources=input_hashes,
                  checkpoint='final_epoch_100',scatter_seed=42,other_seed_summary='42, 2026, 3407; sample SD',
                  baseline='supplied final CTGAN-imputed dataset; no augmentation',
                  no_training=True,no_test_scoring=True,no_model_reselection=True,
                  no_copied_reference_images=True,source_files_unchanged=True,output_hashes=hashes)
    (OUT/'图包核验.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    archive=OUT.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file():
                z.write(p,arcname=str(Path(OUT.name)/p.relative_to(OUT)))
    print(json.dumps(dict(output=str(OUT),pdf=str(pdf),zip=str(archive),figures=figure_info),
                     ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
