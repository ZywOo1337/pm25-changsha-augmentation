"""Re-layout archived results to match proportions of published ASC figures."""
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
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
STAGING=ROOT/'outputs/journal_figures_20261014'
OUT=ROOT.parent/'论文图_发表论文版式_20261014'
DATA=OUT/'数据'
MM=1/25.4
FOLDS=['main','historical_2020','historical_2021']
FLABELS=['主验证期','2020验证期','2021验证期']
KINDS=['rf','hgb','svr']
PROFILES=['real_only','bootstrap_0.30','original_direction_baseline','natural_reference_ri',
          'natural_reference_ri_sparse_means']
LABELS=['未增强','配额重采样','原方向约束','自然 RI','自然 RI＋稀疏均值']
MARKERS=['o','s','^','D','v']
COLORS=['#000000','#777777','#000000','#777777','#000000']


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def style():
    plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':7,
        'axes.labelsize':7,'axes.titlesize':7,'xtick.labelsize':7,'ytick.labelsize':7,
        'legend.fontsize':7,'axes.linewidth':.5,'lines.linewidth':.65,
        'xtick.major.width':.5,'ytick.major.width':.5,'xtick.major.size':2.1,
        'ytick.major.size':2.1,'xtick.direction':'in','ytick.direction':'in',
        'axes.unicode_minus':True,'mathtext.fontset':'stix','pdf.fonttype':42,
        'svg.fonttype':'path','figure.facecolor':'white','savefig.facecolor':'white'})


def axes_style(ax):
    ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
    ax.tick_params(direction='in',length=2.1,width=.5,pad=2)


def performance(summary,metric,name):
    style()
    fig,axs=plt.subplots(2,2,figsize=(160*MM,140*MM))
    fig.subplots_adjust(left=.105,right=.982,top=.98,bottom=.09,wspace=.27,hspace=.28)
    part=summary[summary.profile.isin(PROFILES)]
    for i,(ax,fold,flabel) in enumerate(zip([axs[0,0],axs[0,1],axs[1,0]],FOLDS,FLABELS)):
        sub=part[part.fold.eq(fold)]
        lo=float((sub[metric+'_mean']-sub[metric+'_std']).min())
        hi=float((sub[metric+'_mean']+sub[metric+'_std']).max())
        span=hi-lo
        limits=(lo-.12*span,hi+.22*span)
        for j,(profile,color,marker) in enumerate(zip(PROFILES,COLORS,MARKERS)):
            s=sub[sub.profile.eq(profile)].set_index('kind').loc[KINDS]
            ax.errorbar(np.arange(3)+(j-2)*.105,s[metric+'_mean'],yerr=s[metric+'_std'],
                fmt=marker,markersize=3,markerfacecolor=color if j==0 else 'white',
                markeredgewidth=.6,color=color,elinewidth=.55,capsize=1.5,capthick=.55)
        axes_style(ax)
        ax.set_xlim(-.48,2.48);ax.set_ylim(*limits)
        ax.set_xticks(np.arange(3),['RF','HGB','SVR'])
        ax.set_ylabel('RMSE/(μg·m⁻³)',labelpad=3)
        ax.set_xlabel('估计模型',labelpad=3)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.text(.07,.955,f'{chr(97+i)}.',transform=ax.transAxes,ha='left',va='top')
        ax.text(.97,.955,flabel,transform=ax.transAxes,ha='right',va='top')
    legend_ax=axs[1,1];legend_ax.axis('off')
    handles=[Line2D([],[],linestyle='none',marker=m,color=c,markersize=3,
                     markerfacecolor=c if i==0 else 'white',markeredgewidth=.6)
             for i,(m,c) in enumerate(zip(MARKERS,COLORS))]
    legend_ax.legend(handles,LABELS,loc='center',bbox_to_anchor=(.47,.55),frameon=False,
                     handlelength=1.5,handletextpad=.7,labelspacing=.7)
    part.to_csv(DATA/(name+'_data.csv'),index=False,encoding='utf-8-sig')
    return fig


def u_bound():
    style()
    source=ROOT/'outputs/correlation_threshold_sensitivity_20261014/threshold_sensitivity_summary.csv'
    d=pd.read_csv(source,float_precision='round_trip')
    fig,ax=plt.subplots(figsize=(90*MM,71.55*MM))
    fig.subplots_adjust(left=.20,right=.98,bottom=.18,top=.975)
    for j,(t,color,hatch) in enumerate(zip([.30,.25,.20],['#000000','#FFFFFF','#AAAAAA'],['','///','..'])):
        s=d[np.isclose(d.correlation_threshold,t)].set_index('fold').loc[FOLDS]
        x=np.arange(3)+(j-1)*.22;y=s.quota_exact_class_moments_U.to_numpy()
        ax.bar(x,y,width=.205,color=color,edgecolor='black',linewidth=.45,hatch=hatch,label=f'{t:.2f}')
        if j==0:
            for xi,yi in zip(x,y):
                if yi<0:ax.text(xi,yi-9,f'{yi:.1f}'.replace('-','−'),ha='center',va='top',fontsize=6)
    axes_style(ax);ax.axhline(0,color='black',lw=.5)
    ax.set_xlim(-.52,2.52);ax.set_ylim(-325,215)
    ax.set_xticks(np.arange(3),['主验证期','2020','2021'])
    ax.set_yticks([-300,-200,-100,0,100,200])
    ax.set_xlabel('验证期',labelpad=3)
    ax.set_ylabel('U/(μg·m⁻³)²',labelpad=2)
    ax.legend(loc='upper center',ncol=3,frameon=False,fontsize=6.3,
              handlelength=1.0,handletextpad=.4,columnspacing=.7,borderpad=.2)
    d.to_csv(DATA/'FigS4_协方差上界_data.csv',index=False,encoding='utf-8-sig')
    return fig,source


def threshold_effect():
    style()
    src=ROOT.parent/'论文图_环境科学学报风格_20261014/数据/FigS1_阈值配对变化_均值标准差.csv'
    d=pd.read_csv(src,float_precision='round_trip')
    assert len(d)==36 and d['count'].eq(3).all()
    fig,axs=plt.subplots(2,1,figsize=(160*MM,159*MM))
    fig.subplots_adjust(left=.105,right=.98,top=.985,bottom=.1,hspace=.18)
    comparisons=['threshold_0.20_vs_0.30','threshold_0.20_vs_matched_bootstrap']
    labels=['0.20 GAN / 0.30 GAN','0.20 GAN / 配额重采样']
    for row,metric in enumerate(['rmse_all','rmse_pollution']):
        ax=axs[row];sub=d[d.metric.eq(metric)]
        for j,(comparison,marker) in enumerate(zip(comparisons,['o','s'])):
            s=sub[sub.comparison.eq(comparison)].set_index(['fold','kind']).loc[
                [(f,k) for f in FOLDS for k in KINDS]]
            ax.errorbar(np.arange(9)+(j-.5)*.13,s['mean'],yerr=s['std'],fmt=marker,
                color='black' if j==0 else '#777777',markerfacecolor='white',
                markersize=3.1,markeredgewidth=.6,elinewidth=.55,capsize=1.5,capthick=.55,label=labels[j])
        low=float((sub['mean']-sub['std']).min());high=float((sub['mean']+sub['std']).max())
        radius=max(abs(low),abs(high))
        ax.set_ylim(-radius*1.20,radius*1.43)
        ax.axhline(0,lw=.5,color='black',ls='--')
        axes_style(ax);ax.set_xlim(-.5,8.5)
        ax.set_xticks(np.arange(9),['RF','HGB','SVR']*3)
        ax.set_ylabel(('整体' if row==0 else 'PM₂.₅>75')+' RMSE变化/%',labelpad=3)
        ax.text(.04,.96,f'{chr(97+row)}.',transform=ax.transAxes,va='top')
        for x,fold_label in zip([1,4,7],['主验证期','2020验证期','2021验证期']):
            ax.text(x,.03,fold_label,transform=ax.get_xaxis_transform(),ha='center',va='bottom',fontsize=6.5)
        for x in [2.5,5.5]:ax.axvline(x,color='#BBBBBB',lw=.35,ls=':')
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    axs[0].legend(loc='upper right',frameon=False,fontsize=6.5,ncol=2,columnspacing=1.3,
                  handlelength=1.2,handletextpad=.4)
    d.to_csv(DATA/'FigS5_阈值配对误差_data.csv',index=False,encoding='utf-8-sig')
    perseed=src.with_name('FigS1_阈值配对变化_逐种子.csv')
    shutil.copyfile(perseed,DATA/'FigS5_阈值配对误差_逐种子.csv')
    return fig,[src,perseed]


def qualification_table():
    src=ROOT/'outputs/clean_figures_20261014/data_audit/qualification_summary.csv'
    q=pd.read_csv(src).set_index('profile').loc[PROFILES[2:]+['threshold_0.20']].reset_index()
    labels=['原方向约束','自然RI','自然RI＋稀疏均值','阈值0.20原方向约束']
    table=[]
    for label,(_,r) in zip(labels,q.iterrows()):
        total=int(r.generation_count)
        original=f'{int(r.original_constraint_count)}/{total}'
        natural=f'{int(r.reference_constraint_count)}/{total}' if r.reference_constraint_applicable_count else '—'
        table.append(dict(方案=label,原方向门槛=original,自然参考门槛=natural))
    pd.DataFrame(table).to_csv(DATA/'表1_约束资格.csv',index=False,encoding='utf-8-sig')
    md='表1 不同方案的RI约束资格\n\nTable 1 Qualification under original and natural-reference RI gates\n\n| 方案 | 原方向门槛 | 自然参考门槛 |\n|---|---:|---:|\n'
    for r in table:md+='| '+ ' | '.join(r.values())+' |\n'
    md+='\n数字为通过次数/生成次数，固定epoch100；每方案3验证折×3随机种子。—表示不适用。原门槛在生成配额分布计算RI方向，自然参考门槛按训练端点类别频率重加权（单行权重∝N_c/q_c）计算RI方向；两者仍保留DI、配额、类别和值域等共同检查。\n'
    (OUT/'表1_约束资格.md').write_text(md,encoding='utf-8')
    return src


def write_captions():
    old=(ROOT.parent/'论文图_环境科学学报风格_20261014/图注_中英文.md').read_text(encoding='utf-8')
    performance='''图1 不同方案在全验证期的PM₂.₅估计RMSE。a、b、c分别为主、2020及2021验证期。符号和误差线为三个种子对应指标的均值与样本标准差；确定性HGB/SVR未增强拟合在种子比较中复用。GAN均采用固定第100轮，AP特征筛选阈值0.30，生成样本限额及估计器权重保持一致，重采样采用匹配的类别配额。未增强基准为用户提供的最终CTGAN插补数据直接训练。\n\nFig. 1 Overall validation RMSE of PM₂.₅ estimation. Panels a–c show the main, 2020 and 2021 validation periods. Symbols and error bars represent the mean and sample standard deviation across three seed comparisons. Deterministic unaugmented HGB/SVR fits are reused. All GANs use epoch 100 and a screening threshold of 0.30; resampling uses matching class quotas.\n\n图2 不同方案在观测PM₂.₅>75 μg·m⁻³日期的估计RMSE。a、b、c的验证日数分别为33、47及39；其它设置和统计口径同图1。\n\nFig. 2 RMSE for days with observed PM₂.₅ >75 μg·m⁻³. The corresponding day counts are 33, 47 and 39. Other settings and summary definitions follow Fig. 1.\n\n'''
    diag=(STAGING/'figure_data/published_prediction_diagnostics/figure_captions.md').read_text(encoding='utf-8').strip().split('\n\n')
    assert len(diag)==10
    hgb='\n\n'.join(diag[:2]).replace('图2','图3').replace('Fig. 2','Fig. 3')
    svr='\n\n'.join(diag[2:4]).replace('图3','图S1').replace('Fig. 3','Fig. S1').replace('图2','图3').replace('Fig. 2','Fig. 3')
    bins='\n\n'.join(diag[4:6]).replace('图4','图5').replace('Fig. 4','Fig. 5')
    history='\n\n'.join(diag[6:]).replace('图4','图5').replace('Fig. 4','Fig. 5')
    chem=(STAGING/'staging_published_style/published_chemistry_caption.md').read_text(encoding='utf-8').strip()
    chem+='连接线仅用于辨识离散验证期中的方案，不表示连续时间演变。\n\nFig. 4 Chemical fidelity and within-class dispersion under different RI-constraint schemes. Panels a–c show quota-weighted absolute class-mean shifts in sparse classes with fewer than 10 real training endpoints. Each chemical variable is evaluated separately; RI_proxy = NO₂ + MDA8. Panel d shows the ratio of quota-weighted within-class standard-deviation RMS: sqrt(Σp_c σ²_gen,c)/sqrt(Σp_c σ²_real,c), where p_c is the normalized positive quota and classwise σ uses ddof=0. Symbols and error bars show the mean and sample standard deviation (ddof=1) across three generator seeds at epoch 100. Finite quotas affect dispersion estimates; connecting lines identify schemes across discrete validation periods rather than a continuous temporal process.'
    extra='''图S4 不同AP特征筛选阈值下的PM₂.₅–RI配额总体协方差上界U。真实类均值与标准差固定不变时，U<0排除配额总体协方差≥0的可行性；U≥0并不证明联合生成可行。0.20和0.25下两个历史验证折均各有3个零配额类别，其真实样本仍用于估计器训练。单位为(μg·m⁻³)²。图内图例为筛选阈值|r|。\n\nFig. S4 Upper bound U on quota-population PM₂.₅–RI covariance under exact preservation of real class means and standard deviations. A negative bound rules out nonnegative covariance, whereas a nonnegative bound alone does not establish joint feasibility. Both historical folds have three zero-quota classes at thresholds 0.20 and 0.25.\n\n图S5 筛选阈值0.20的配对RMSE变化。a、b分别为整体及PM₂.₅>75日期的变化。圆点比较0.20与0.30 GAN，方点比较0.20 GAN与匹配类别配额的重采样。每个种子先计算100×(RMSE₀.₂₀−RMSE参考)/RMSE参考，再求均值和样本标准差；负值表示0.20 GAN的误差较低。两种GAN均固定第100轮并使用原方向门槛。改变筛选阈值同时改变AP类别和配额，不能解释成类别固定的单变量消融。0.25没有对应的估计实验。\n\nFig. S5 Paired relative RMSE changes for the screening threshold of 0.20. Panels a and b show overall and >75 μg·m⁻³ results. Circles compare the 0.20 and 0.30 GANs; squares compare the 0.20 GAN and quota-matched resampling. Changes are calculated within each seed and summarized as mean ± sample standard deviation. Negative changes favor the 0.20 GAN.\n\n'''
    common=old[old.index('统计口径与缩写'):]
    common=common[:common.index('图版采用180')]
    performance=performance.replace('重采样采用匹配的类别配额。','重采样采用匹配的类别配额。各子图使用独立纵轴范围，跨验证期比较应按实际刻度读取。')
    performance=performance.replace('resampling uses matching class quotas.','resampling uses matching class quotas. Each panel has its own explicit vertical scale.')
    (OUT/'图注_中英文.md').write_text(performance+hgb+'\n\n'+chem+'\n\n'+bins+'\n\n'+svr+'\n\n'+history+'\n\n'+extra+common,encoding='utf-8')


def main():
    import build_published_style_diagnostics as diagnostics
    import build_published_style_chemistry as chemistry
    for d in [OUT,DATA,OUT/'PNG',OUT/'TIFF',OUT/'SVG']:d.mkdir(parents=True,exist_ok=True)
    src=ROOT/'outputs/clean_figures_20261014/data_audit/prediction_summary.csv'
    summary=pd.read_csv(src,float_precision='round_trip')
    own=[('Fig01_整体估计误差',performance(summary,'rmse_all','Fig01_整体估计误差')),
         ('Fig02_高浓度日期误差',performance(summary,'rmse_pollution','Fig02_高浓度日期误差'))]
    diag=dict(diagnostics.build_figures());chem=dict(chemistry.build_figures())
    own.append(('Fig03_HGB观测估计',diag['Fig02_HGB观测估计']))
    own.append(('Fig04_化学保真度',chem['Fig04_化学保真度与类内离散度']))
    own.append(('Fig05_主验证期浓度段误差',diag['Fig04_主验证期浓度段误差']))
    own.append(('FigS1_SVR观测估计',diag['Fig03_SVR观测估计']))
    for n in ['FigS2_2020浓度段误差','FigS3_2021浓度段误差']:own.append((n,diag[n]))
    f,u_src=u_bound();own.append(('FigS4_协方差上界',f))
    f,t_src=threshold_effect();own.append(('FigS5_阈值配对变化',f))
    q_src=qualification_table()
    for p in (STAGING/'figure_data/prediction_diagnostics').glob('*'):
        if p.suffix in ['.csv','.json']:shutil.copyfile(p,DATA/p.name)
    for p in (STAGING/'figure_data/published_prediction_diagnostics').glob('*'):
        if p.suffix in ['.csv','.json']:shutil.copyfile(p,DATA/p.name)
    for p in (STAGING/'staging_published_style').glob('*.csv'):shutil.copyfile(p,DATA/p.name)
    for p in (STAGING/'figure_data').glob('*.json'):shutil.copyfile(p,DATA/p.name)
    write_captions()
    shutil.copyfile(STAGING/'reference_audit/期刊图版参考.md',OUT/'期刊图版参考.md')
    reference_note=OUT/'期刊图版参考.md'
    with reference_note.open('a',encoding='utf-8') as f:
        f.write('\n\n新版散点另参考：王茜、吴剑斌、林燕芬，2015，《CMAQ模式及其修正技术在上海市PM₂.₅预报中的应用检验》，环境科学学报35(6)：1651–1656，图4：[官方全文](https://html.rhhz.net/hjkxxb/html/20140723006.htm)。\n\n修订版直接采用已发表图版的比例：RF图9为631×554，对应三面板与四面板160×140 mm；SVR图4为684×679，对应上下双面板160×159 mm；SVR图7为361×287，对应单面板90×71.55 mm。7 pt字号、0.5 pt轴线、图内小字母与图例、黑白线型为本次参照选择，不是官方投稿规范。\n')
    for p in (STAGING/'staging_published_style').glob('*manifest.json'):shutil.copyfile(p,DATA/p.name)
    sources=[src,u_src,q_src]+t_src
    source_hashes={str(p):sha(p) for p in sources}
    plt.rcParams['svg.fonttype']='path'
    pdf=OUT/'论文图.pdf'
    info=[]
    with PdfPages(pdf,metadata={'Title':'PM2.5实验论文图','Author':'','Subject':'Published-paper layout; archived validation results'}) as book:
        for name,fig in own:
            fig.savefig(OUT/'PNG'/f'{name}.png',dpi=600,facecolor='white')
            fig.savefig(OUT/'TIFF'/f'{name}.tiff',dpi=600,facecolor='white',pil_kwargs={'compression':'tiff_lzw'})
            fig.savefig(OUT/'SVG'/f'{name}.svg',facecolor='white')
            book.savefig(fig,facecolor='white')
            info.append(dict(name=name,width_mm=fig.get_figwidth()*25.4,height_mm=fig.get_figheight()*25.4))
            plt.close(fig)
    assert all(sha(p)==source_hashes[str(p)] for p in sources)
    manifest=dict(figures=info,pages=len(info),main_figures=5,supplementary_figures=5,
        raster_dpi=600,style='published ASC paper proportions; monochrome; 7 pt',
        reference_aspect_ratios={'Yao2021_Fig9':631/554,'Yin2018_Fig4':684/679,'Yin2018_Fig7':361/287},
        sources=source_hashes,no_model_training=True,no_test_scoring=True,source_files_unchanged=True)
    (OUT/'图包核验.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    archive=OUT.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file():z.write(p,arcname=str(Path(OUT.name)/p.relative_to(OUT)))
    print(json.dumps(manifest,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
