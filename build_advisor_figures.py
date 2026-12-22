"""Scientific advisor figures from frozen saved outcomes. No model fitting."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parent
STUDY=ROOT/'outputs'/'class_consistency_20261013'
CAP=ROOT/'outputs'/'capped_recon2_physics_20261013'
PREV=ROOT/'outputs'/'gan_checkpoint_reconstruction_20261013'
OUT=ROOT/'outputs'/'advisor_figures_20261013'
FIG=OUT/'figures';DATA=OUT/'source_data'
SEEDS=[42,2026,3407];FOLDS=['main','historical_2020','historical_2021']
LABEL={'main':'主验证期','historical_2020':'2020 前向期','historical_2021':'2021 前向期'}
COLOR={'real':'#263746','bootstrap':'#D99338','baseline':'#A0ADB8','class_only':'#4D79B6','class_and_moments':'#008C82','incumbent':'#8A5AA5'}
NAME={'real':'真实数据基线','bootstrap':'同配额真实重采样','baseline':'原限额 GAN','class_only':'GAN + 类别一致性','class_and_moments':'GAN + 类别 + 类内矩','incumbent':'保留候选：原逆频 + 训练选模'}
INK='#172B4D';GRID='#E4EAF0'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def csv(path):return pd.read_csv(path,float_precision='round_trip')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def theme():
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],
        'axes.unicode_minus':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
        'font.size':15,'axes.labelsize':16,'axes.titlesize':18,'xtick.labelsize':14,'ytick.labelsize':15,
        'axes.edgecolor':'#B7C3CF','axes.labelcolor':INK,'text.color':INK,
        'xtick.color':INK,'ytick.color':INK,'figure.facecolor':'white','axes.facecolor':'white'})


def heading(fig,title,subtitle):
    fig.text(.055,.958,title,fontsize=25,fontweight='bold',va='top')
    fig.text(.055,.908,subtitle,fontsize=14,color='#526375',va='top')


def footer(fig,text):fig.text(.055,.035,text,fontsize=12,color='#526375',va='bottom')


def clean(ax,grid='x'):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis=grid,color=GRID,linewidth=.8)
    ax.set_axisbelow(True)


def save(fig,name,table,sources,caption):
    for fmt in ['png','pdf','svg']:
        fig.savefig(FIG/f'{name}.{fmt}',dpi=300,facecolor='white')
    plt.close(fig)
    table.to_csv(DATA/f'{name}.csv',index=False,encoding='utf-8-sig')
    metadata=dict(name=name,caption=caption,sources=[dict(path=str(p),sha256=sha(p)) for p in sources],
        created_from_existing_outputs=True,new_fitting=False,new_test_scoring=False,
        seed_scope='42,2026,3407 where stated; standard deviation across seeds is not a confidence interval')
    (DATA/f'{name}.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    return dict(name=name,caption=caption)


def cohorts():
    ref=csv(STUDY/'reference_metrics.csv')
    real=ref[ref.role=='no_augmentation'].copy();real['profile']='real'
    boot=ref[ref.role=='bootstrap'].copy();boot['profile']='bootstrap'
    old=csv(STUDY/'reference_gan_metrics.csv');old=old[old.checkpoint_strategy=='final'].copy()
    new=csv(STUDY/'validation_metrics.csv');new=new[new.checkpoint_strategy=='final'].copy()
    allrows=pd.concat([real,boot,old,new],ignore_index=True,sort=False)
    assert not allrows.duplicated(['fold','seed','kind','profile']).any()
    return allrows


def agg(frame,metric):
    if len(frame)!=3 or set(frame.seed)!=set(SEEDS):return None
    values=frame[metric].to_numpy(float)
    assert np.isfinite(values).all()
    return values.mean(),values.std(ddof=1),values


def fig01():
    fig,ax=plt.subplots(figsize=(16,9));ax.set_position([0,0,1,1]);ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
    heading(fig,'实验流程已完整实现，当前重点是生成质量与预测收益','长沙日尺度数据 | 7天历史窗口 | 同日PM25估计 | 三个时间折 × 三个随机种子')
    boxes=[('数据与时序划分','原始数据核查\n按时间拟合预处理'),('指标与特征筛选','DI / RI代理\nPearson + VIF'),('AP聚类与配额','高斯PM差 × 环境余弦\n限额逆频扩充5%'),('LSTM + WGAN-GP','20轮共同预训练\n80轮对抗训练'),('预测与评估','RF / HGB / SVR\n整体与污染日RMSE')]
    starts=np.linspace(.055,.785,5);w=.16
    for i,((title,text),x) in enumerate(zip(boxes,starts)):
        ax.add_patch(FancyBboxPatch((x,.625),w,.18,boxstyle='round,pad=.01,rounding_size=.016',facecolor='#F2F6FA',edgecolor='#C7D4E0',linewidth=1.3))
        ax.text(x+w/2,.755,title,ha='center',fontsize=17,fontweight='bold')
        ax.text(x+w/2,.68,text,ha='center',va='center',fontsize=14,linespacing=1.6)
        if i<4:ax.add_patch(FancyArrowPatch((x+w+.009,.715),(starts[i+1]-.01,.715),arrowstyle='-|>',mutation_scale=20,color='#688098',linewidth=1.3))
    panels=[(.055,.36,.53,.19,'物理约束进入生成训练','DI = BLH × WS；RI代理 = NO2 + MDA8\n非负与范围、历史峰值、派生关系；DI/RI软系数0.2',COLOR['real']),
            (.625,.36,.32,.19,'本轮新增生成改进','类别一致性：约束请求类别\n类内矩匹配：缓解分布收缩',COLOR['class_and_moments'])]
    for x,y,width,height,title,text,col in panels:
        ax.add_patch(FancyBboxPatch((x,y),width,height,boxstyle='round,pad=.01,rounding_size=.016',facecolor='#F5FAFA' if x>.6 else '#F5F7FA',edgecolor=col,linewidth=1.5))
        ax.text(x+.02,y+height-.055,title,fontsize=19,fontweight='bold',color=col)
        ax.text(x+.02,y+.04,text,fontsize=16,va='bottom',linespacing=1.5)
    ax.text(.055,.265,'固定对照：不扩充 / 同配额真实重采样 / 原GAN / +类别一致性 / +类别与类内矩',fontsize=18,fontweight='bold')
    ax.text(.055,.195,'主比较固定100轮；次要检查点只由训练探针A选择，B仅审计。预测器参数保持固定。',fontsize=17)
    ax.text(.055,.151,'筛选特征用于AP分群；GAN联合生成18个原始量，预测器使用全部20个环境变量。',fontsize=15,color='#526375')
    ax.text(.055,.109,'已保存：模型、生成样本、逐种子预测、冻结配置与独立复核记录。',fontsize=17,color=COLOR['class_and_moments'])
    footer(fig,'当前属于交底书路线扩展：原B≥0.6未触发扩充；RI使用MDA8代理，全局协方差是统计先验。')
    table=pd.DataFrame([dict(step=i+1,title=t,details=d) for i,(t,d) in enumerate(boxes)])
    return save(fig,'Fig01_experiment_workflow',table,[STUDY/'protocol_before_training.json'],
        '交代实验路线与固定对照；类别一致性、类内矩和强制扩充均明确标为扩展。')


def fig02():
    raw=csv(ROOT/'data'/'supplied_data.csv');raw['date']=pd.to_datetime(raw.Date.astype(str),format='%Y%m%d')
    assert len(raw)==3653
    fig=plt.figure(figsize=(16,9));heading(fig,'日尺度长序列已建立前向验证，污染日样本占比约13%','2015.03 - 2025.02，共3653日；污染日按本实验 PM25 > 75 划分，共475日')
    gs=fig.add_gridspec(2,1,left=.09,right=.955,bottom=.14,top=.855,height_ratios=[1.1,1.],hspace=.42)
    ax=fig.add_subplot(gs[0]);ax.plot(raw.date,raw.PM25,color=COLOR['real'],lw=.65,alpha=.85)
    ax.axhline(75,color=COLOR['bootstrap'],ls='--',lw=1.3,label='本实验污染日阈值75')
    ax.axvspan(pd.Timestamp('2022-03-01'),pd.Timestamp('2023-08-31'),color=COLOR['class_and_moments'],alpha=.10,label='主验证时段')
    ax.axvspan(pd.Timestamp('2023-09-01'),raw.date.max(),color='#ADB7C2',alpha=.14,label='旧评估时段：本轮未重评分')
    ax.set_ylabel('PM25 (μg/m³)');ax.set_ylim(0,float(raw.PM25.max())*1.12);ax.set_xlim(raw.date.min(),raw.date.max())
    ax.xaxis.set_major_locator(mdates.YearLocator(2));ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'));clean(ax,'y')
    ax.legend(loc='upper right',ncol=3,fontsize=12,frameon=False)
    ax=fig.add_subplot(gs[1]);table=[]
    for i,fold in enumerate(FOLDS):
        prep=read(STUDY/f'fold_{fold}'/'fold_preprocessing.json');start=raw.date.min();end=pd.Timestamp(prep['train_end']);vend=pd.Timestamp(prep['validation_end']);vstart=end+pd.Timedelta(days=1);y=2-i
        train=raw[raw.date<=end];valid=raw[(raw.date>end)&(raw.date<=vend)]
        ax.broken_barh([(mdates.date2num(start),(end+pd.Timedelta(days=1)-start).days)],(y-.23,.46),facecolors=COLOR['class_only'],alpha=.88)
        ax.broken_barh([(mdates.date2num(vstart),(vend+pd.Timedelta(days=1)-vstart).days)],(y-.23,.46),facecolors=COLOR['class_and_moments'])
        ax.text(mdates.date2num(start+(end-start)/2),y,f'训练 {len(train)}日 / 污染 {(train.PM25>75).sum()}日',ha='center',va='center',fontsize=15,color='white')
        ax.text(mdates.date2num(vstart+(vend-vstart)/2),y,f'验证 {len(valid)}日\n污染 {(valid.PM25>75).sum()}日',ha='center',va='center',fontsize=13,color='white',linespacing=1.3)
        table.append(dict(fold=fold,train_start=str(start.date()),train_end=str(end.date()),validation_start=str(vstart.date()),validation_end=str(vend.date()),n_train=len(train),n_eligible=prep['n_eligible'],n_train_pollution=int((train.PM25>75).sum()),n_validation=len(valid),n_validation_pollution=int((valid.PM25>75).sum())))
    ax.set_yticks([2,1,0],[LABEL[f] for f in FOLDS]);ax.set_ylim(-.6,2.6);ax.set_xlim(mdates.date2num(raw.date.min()),mdates.date2num(raw.date.max()))
    ax.xaxis.set_major_locator(mdates.YearLocator(2));ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'));clean(ax)
    footer(fig,'这些验证时段已用于多轮探索；最新轮未评价2023.09之后的旧评估期。浓度单位沿用现有实验解释。')
    return save(fig,'Fig02_data_and_time_splits',pd.DataFrame(table),[ROOT/'data'/'supplied_data.csv']+[STUDY/f'fold_{f}'/'fold_preprocessing.json' for f in FOLDS],
        '全序列数据描述与三个前向划分。训练日数含前7日，GAN可用端点另记n_eligible。')


def fig03(rows):
    profiles=['real','bootstrap','baseline','class_only','class_and_moments'];markers=['X','s','o','^','D'];offsets=np.linspace(-.29,.29,5)
    fig,axes=plt.subplots(2,3,figsize=(16,9));fig.subplots_adjust(left=.08,right=.965,top=.84,bottom=.18,wspace=.31,hspace=.37)
    heading(fig,'污染日误差普遍小幅下降，整体收益仍存在年度差异','固定第100轮；全部20个同日环境输入；相同RF/HGB/SVR参数和扩充权重')
    table=[]
    for col,kind in enumerate(['rf','hgb','svr']):
        for rr,metric in enumerate(['rmse_all','rmse_pollution']):
            ax=axes[rr,col]
            for fold_i,fold in enumerate(FOLDS):
                for j,profile in enumerate(profiles):
                    subset=rows[(rows.fold==fold)&(rows.kind==kind)&(rows.profile==profile)]
                    result=agg(subset,metric);y=2-fold_i+offsets[j]
                    table.append(dict(fold=fold,kind=kind,profile=profile,metric=metric,n_available=len(subset),mean=None if result is None else float(result[0]),seed_std=None if result is None else float(result[1])))
                    if result is None:continue
                    mean,std,values=result
                    ax.scatter(values,np.repeat(y,3)+np.array([-.025,0,.025]),s=13,color=COLOR[profile],alpha=.45,zorder=3)
                    ax.errorbar(mean,y,xerr=std,fmt=markers[j],color=COLOR[profile],markersize=7,capsize=3,lw=1.3,zorder=4)
            ax.set_yticks([2,1,0],[LABEL[f] for f in FOLDS] if col==0 else ['主验证','2020','2021']);ax.set_ylim(-.47,2.47)
            ax.set_title(kind.upper()+(' / 整体' if rr==0 else ' / 污染日'),fontweight='bold');ax.set_xlabel('RMSE (μg/m³)');clean(ax)
    handles=[Line2D([0],[0],marker=m,color=COLOR[p],linestyle='none',markersize=8,label=NAME[p]) for p,m in zip(profiles,markers)]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.51,.083),ncol=5,fontsize=12,frameon=False)
    footer(fig,'点为三种子均值，横线为种子标准差（非置信区间）。原GAN主验证只有2/3完整种子，其均值留空；污染日为观测PM25>75。')
    return save(fig,'Fig03_model_prediction_comparison',pd.DataFrame(table),[STUDY/'reference_metrics.csv',STUDY/'reference_gan_metrics.csv',STUDY/'validation_metrics.csv'],
        '全部模型和固定100轮配置完整展示；不从单个时段挑最好模型，原GAN失败种子不被删除后汇总。')


def fig04(rows):
    ref=rows[(rows.profile=='real')&(rows.kind=='svr')][['fold','seed','rmse_all','rmse_pollution']]
    ctx=csv(STUDY/'incumbent_inverse_R2_context.csv');ctx=ctx[(ctx.kind=='svr')&(ctx.checkpoint_strategy=='training_selected')].copy();ctx['profile']='incumbent'
    other=rows[(rows.kind=='svr')&rows.profile.isin(['bootstrap','class_only','class_and_moments'])]
    combined=pd.concat([ctx,other],ignore_index=True,sort=False).merge(ref,on=['fold','seed'],suffixes=('','_real'),validate='many_to_one')
    fig,axes=plt.subplots(1,2,figsize=(16,9));fig.subplots_adjust(left=.10,right=.96,top=.82,bottom=.24,wspace=.30)
    heading(fig,'最新生成方案尚未全面替代现有预测候选','SVR完整流程对比；负值表示相对真实数据基线RMSE下降；全部组为三种子')
    profiles=['bootstrap','incumbent','class_only','class_and_moments'];offsets=[-.25,-.08,.08,.25];table=[]
    for ax,metric,title in zip(axes,['rmse_all','rmse_pollution'],['整体RMSE变化','污染日RMSE变化']):
        for i,fold in enumerate(FOLDS):
            for j,p in enumerate(profiles):
                g=combined[(combined.fold==fold)&(combined.profile==p)];assert len(g)==3
                changes=(g[metric].to_numpy()/g[metric+'_real'].to_numpy()-1)*100
                mean,std=changes.mean(),changes.std(ddof=1);y=2-i+offsets[j]
                ax.errorbar(mean,y,xerr=std,fmt='o',color=COLOR[p],ms=9,lw=1.5,capsize=4)
                table.extend(dict(fold=fold,profile=p,metric=metric,seed=int(s),relative_percent=float(c)) for s,c in zip(g.seed,changes))
        ax.axvline(0,color=INK,lw=1.2);ax.set_ylim(-.48,2.48);ax.set_yticks([2,1,0],[LABEL[f] for f in FOLDS]);ax.set_xlabel('相对RMSE变化 (%)');ax.set_title(title,fontweight='bold');clean(ax)
        left,right=ax.get_xlim();ax.axvspan(left,0,color='#EAF7F2',zorder=0);ax.set_xlim(left,right)
    handles=[Line2D([0],[0],marker='o',color=COLOR[p],ls='none',ms=9,label=NAME[p]+('（100轮）' if p.startswith('class') else '')) for p in profiles]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.10),ncol=2,fontsize=13,frameon=False)
    footer(fig,'保留候选采用原逆频配额与训练选模；最新方案采用限额配额与固定100轮。本图比较完整流程，不作单项损失因果归因。')
    return save(fig,'Fig04_svr_candidate_context',pd.DataFrame(table),[STUDY/'incumbent_inverse_R2_context.csv',STUDY/'reference_metrics.csv',STUDY/'validation_metrics.csv'],
        '最新方案预测增益有限。保留候选与新增生成器流程不同，应把其对比作为研究背景。')


def fig08():
    q=csv(CAP/'accepted_quality.csv');q=q[q.checkpoint_strategy=='final']
    current=csv(STUDY/'accepted_quality.csv');current=current[current.checkpoint_strategy=='final']
    groups=[('无DI/RI\n软损失',q[q.physics_weight==0.],COLOR['baseline']),('有DI/RI\n软损失',q[q.physics_weight==.2],COLOR['class_only']),
            ('+ 类别\n一致性',current[current.profile=='class_only'],COLOR['class_only']),('+ 类别\n与类内矩',current[current.profile=='class_and_moments'],COLOR['class_and_moments'])]
    fig,axes=plt.subplots(1,2,figsize=(16,9));fig.subplots_adjust(left=.07,right=.96,top=.82,bottom=.22,wspace=.30)
    heading(fig,'约定物理检查的通过率改善，仍需核对真实分布','全部固定100轮模型；每组为三个时间折 × 三种子，共9个模型')
    ax=axes[0];counts=[];table=[]
    for label,g,color in groups:
        assert len(g)==9
        count=int(g.passed.astype(str).str.lower().eq('true').sum());counts.append(count)
        table.append(dict(group=label.replace('\n',''),n_planned=9,n_passed=count))
    bars=ax.bar(np.arange(4),counts,width=.64,color=[g[2] for g in groups]);ax.set_xticks(range(4),[g[0] for g in groups],fontsize=15)
    for b,count in zip(bars,counts):ax.text(b.get_x()+b.get_width()/2,count+.28,f'{count}/9',ha='center',fontsize=20,fontweight='bold')
    ax.set_ylim(0,10.5);ax.set_yticks([0,3,6,9]);ax.set_ylabel('全部约定检查通过的模型数');ax.set_title('实际生成集：完成配额 + 物理门槛',fontsize=18);clean(ax,'y')
    ax=axes[1];latest=current[current.profile=='class_and_moments'];symbols=['o','^','s']
    for i,fold in enumerate(FOLDS):
        g=latest[latest.fold==fold].sort_values('seed');assert len(g)==3
        for x,col in [(0,'corr_pm_di'),(1,'corr_pm_ri_proxy')]:
            ax.scatter(x+np.array([-.12,0,.12]),g[col].to_numpy(float),marker=symbols[i],s=105,facecolors=COLOR['class_and_moments'],edgecolors='white',lw=.9,label=LABEL[fold] if x==0 else None,zorder=3)
    ax.axhline(0,color=INK,lw=1.2);ax.set_xlim(-.45,1.45);ax.set_xticks([0,1],['corr(PM25, DI)\n要求≤0','corr(PM25, RI代理)\n要求≥0'],fontsize=15)
    ax.set_ylabel('实际生成集的相关系数');ax.set_title('最新方案的9个生成集',fontsize=18);clean(ax,'y');ax.legend(frameon=False,fontsize=12,loc='lower right')
    fig.text(.07,.135,'共享硬约束：非负、RH/TCC范围、历史PM峰值上限，以及WS/DI/RI代数关系。',fontsize=16)
    footer(fig,'无软损失组仍具有共同硬约束。共同峰值硬界使峰值软罚为0；全局协方差门槛是统计先验，不等于化学动力学。')
    table=pd.concat([pd.DataFrame(table),latest.assign(group='latest_per_seed')],ignore_index=True,sort=False)
    return save(fig,'Fig08_physical_constraint_ablation',table,[CAP/'accepted_quality.csv',STUDY/'accepted_quality.csv'],
        '2/9与8/9来自相同限额R2的软损失消融；新增类别与类内损失配置各9/9。生成质量与预测收益分别判断。')


def fig09():
    arrays=[];sources=[];date=truth=None
    for profile in ['real','incumbent','class_and_moments']:
        preds=[]
        for seed in SEEDS:
            if profile=='real':path=PREV/'fold_main'/f'seed_{seed}'/'none'/'baseline'/'none'/'predictions_no_augmentation_svr.csv'
            elif profile=='incumbent':path=PREV/'fold_main'/f'seed_{seed}'/'patent_inverse'/'recon_2'/'training_selected'/'predictions_covariance_gan_svr.csv'
            else:path=STUDY/'fold_main'/f'seed_{seed}'/'class_and_moments'/'final'/'predictions_svr.csv'
            data=csv(path);sources.append(path)
            if truth is None:truth=data.observed_pm25.to_numpy();date=data.date.to_numpy()
            else:np.testing.assert_array_equal(truth,data.observed_pm25);np.testing.assert_array_equal(date,data.date)
            preds.append(data.predicted_pm25.to_numpy())
        arrays.append(np.mean(preds,axis=0))
    assert len(truth)==549 and int((truth>75).sum())==33
    fig,axes=plt.subplots(1,3,figsize=(16,9));fig.subplots_adjust(left=.07,right=.96,top=.80,bottom=.21,wspace=.24)
    heading(fig,'高污染日仍普遍低估，是当前预测瓶颈','主验证：2022.03 - 2023.08，共549日，其中污染日33；三种子逐日预测均值仅用于绘图')
    limit=np.ceil(max(truth.max(),max(a.max() for a in arrays))/25)*25
    for i,(ax,pred,title) in enumerate(zip(axes,arrays,['真实数据SVR','保留GAN + SVR候选','最新生成方案 + SVR'])):
        normal=truth<=75;ax.scatter(truth[normal],pred[normal],s=15,color=COLOR['class_only'],alpha=.38,edgecolors='none')
        ax.scatter(truth[~normal],pred[~normal],s=43,color='#C56A21',alpha=.85,edgecolors='white',lw=.4)
        ax.plot([0,limit],[0,limit],ls='--',color='#66798A',lw=1.3);ax.axvline(75,color='#D1D9E1',ls=':',lw=1.1);ax.axhline(75,color='#D1D9E1',ls=':',lw=1.1)
        ax.set_xlim(0,limit);ax.set_ylim(0,limit);ax.set_aspect('equal');ax.set_title(title,fontsize=18,fontweight='bold');ax.set_xlabel('观测PM25 (μg/m³)')
        if i==0:ax.set_ylabel('绘图平均预测PM25 (μg/m³)')
        clean(ax,'both')
    handles=[Line2D([0],[0],marker='o',ls='none',color=COLOR['class_only'],label='观测PM25≤75'),Line2D([0],[0],marker='o',ls='none',color='#C56A21',label='观测PM25>75'),Line2D([0],[0],ls='--',color='#66798A',label='预测=观测')]
    fig.legend(handles=handles,ncol=3,frameon=False,loc='lower center',bbox_to_anchor=(.5,.11),fontsize=14)
    footer(fig,'完整549日均展示，未挑选事件。绘图均值不作为新增集成候选；主表仍报告逐种子RMSE的均值。该时段已重复用于验证。')
    table=pd.DataFrame(dict(date=date,observed_pm25=truth,baseline_mean_prediction=arrays[0],incumbent_mean_prediction=arrays[1],latest_mean_prediction=arrays[2],pollution_observed=truth>75))
    return save(fig,'Fig09_pollution_underestimation',table,sources,
        '所有主验证观测与预测的诊断。高浓度样本的低估仍明显，生成质量改善并未完全解决预测问题。')


def main():
    FIG.mkdir(parents=True,exist_ok=True);DATA.mkdir(exist_ok=True);theme()
    assert read(STUDY/'class_consistency_integrity_audit.json')['completed']
    rows=cohorts();cards=[fig01(),fig02(),fig03(rows),fig04(rows),fig08(),fig09()]
    (OUT/'root_figure_manifest.json').write_text(json.dumps(cards,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Created six primary advisor figures, PNG/PDF/SVG and traceable source data.')


if __name__=='__main__':main()
