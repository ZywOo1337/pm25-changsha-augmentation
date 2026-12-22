"""Independent zero-fit report of the frozen five-cell composition experiment.

Run explicitly only after completed fits, independent audit and fixed intervals.
No model loading, fitting, generation, draws, selection or new data reads.
"""
from pathlib import Path
import argparse
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import report_rise_balanced_kde_20261016 as common
import report_rise_capacity_factorial_20261016 as paper

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/affine_composition_20261016'
REPORT=OUT/'report'
Q75=ROOT/'outputs/peak_rise_process_20261016'
MSE=ROOT/'outputs/rise_balanced_kde_20261016'
FEASIBILITY=ROOT/'diagnostics/composition_target_feasibility_20261016'
FOLDS=('main','historical_2020','historical_2021')
ARMS=('real_only','bootstrap','parent_epoch100')
SEEDS=(42,2026,3407)
CELLS=('delta_q75','affine_q75','delta_mse','affine_mse','tail_only_q75')
PRIMARY=(('affine_q75','delta_q75'),('affine_mse','delta_mse'),('tail_only_q75','delta_q75'))
EVENT_PAIRS=(*PRIMARY,('delta_mse','delta_q75'),('affine_mse','delta_q75'))
KEYS=['fold','seed','arm','mode']
LABEL={'delta_q75':'Δ-q75','affine_q75':'Affine-q75','delta_mse':'Δ-MSE',
       'affine_mse':'Affine-MSE','tail_only_q75':'Tail-q75'}
ALABEL={'real_only':'真实数据','bootstrap':'配额重采样','parent_epoch100':'物化约束GAN'}
FLABEL={'main':'主期','historical_2020':'2020期','historical_2021':'2021期'}
ADDITIONAL=('mae_high','below_fraction_high','bias_clean','rise_delta_rmse_high_rise',
            'rise_delta_bias_high_rise','mean_phase_score_high_rise',
            'raw_up_floor_count_all','raw_up_floor_count_high','raw_up_floor_count_high_rise',
            'raw_up_floor_count_clean','floor_final_change_mean_all','floor_final_change_max_all',
            'floor_final_change_mean_high','affine_unclipped_rmse_all',
            'affine_unclipped_rmse_high','base_bias_component_high_rise',
            'p_weighted_amplitude_bias_component_high_rise','phase_bias_component_high_rise')
METRICS=tuple(dict.fromkeys((*common.METRICS,*ADDITIONAL)))
HASHES={}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path=Path(path).resolve()
    assert path.suffix.lower()!='.xlsx' and path.name!='supplied_data.csv'
    digest=sha(path);assert str(path) not in HASHES or HASHES[str(path)]==digest
    HASHES[str(path)]=digest
    return path


def csv(path):return pd.read_csv(track(path),float_precision='round_trip')
def js(path):return json.loads(track(path).read_text(encoding='utf-8-sig'))
def dump(path,obj):Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def save(name,table):table.to_csv(REPORT/name,index=False,encoding='utf-8-sig')


def target_and_floor_metrics(frame):
    y,lag,raw,up,p,m,b,d=[frame[k].to_numpy(float) for k in
        ('observed_pm25','observed_lag1','raw_rise_magnitude','rise_magnitude',
         'rise_probability','mixing_fraction','base_prediction','nonrise_magnitude')]
    delta=y-lag;high=y>75;rise=delta>0;subset=high&rise
    assert subset.any()
    assert ((p>=0)&(p<=1)).all() and ((m>=0)&(m<=1)).all() and ((d>=0)&(d<=lag)).all()
    np.testing.assert_array_equal(up,np.maximum(0.,raw))
    a=(1.-m)*b+m*(lag-(1.-p)*d);k=m*p
    clipped=a+k*up;unclipped=a+k*raw
    common.error(clipped,frame.predicted_pm25.to_numpy(float))
    result=dict(rise_delta_rmse_high_rise=common.rmse(up[subset]-delta[subset]),
        rise_delta_bias_high_rise=float((up[subset]-delta[subset]).mean()),
        mean_phase_score_high_rise=float(p[subset].mean()),
        n_validation_high_rise=int(subset.sum()),
        n_raw_negative_where_k_positive=int(((raw<0)&(k>0)).sum()))
    for name,mask in [('all',np.ones(len(y),bool)),('high',high),('high_rise',subset),('clean',~high)]:
        result['raw_up_floor_count_'+name]=int(((raw<0)&mask).sum())
        result['raw_up_floor_fraction_'+name]=float((raw[mask]<0).mean())
        result['floor_final_change_mean_'+name]=float((clipped[mask]-unclipped[mask]).mean())
        result['floor_final_change_max_'+name]=float((clipped[mask]-unclipped[mask]).max())
        result['affine_unclipped_rmse_'+name]=common.rmse(unclipped[mask]-y[mask])
        result['deployed_minus_unclipped_MSE_'+name]=float(np.mean((clipped[mask]-y[mask])**2-(unclipped[mask]-y[mask])**2))
        e=y[mask]-clipped[mask];eu=y[mask]-unclipped[mask]
        result['deployed_minus_unclipped_q75_pinball_'+name]=float(np.mean(np.maximum(.75*e,-.25*e)-np.maximum(.75*eu,-.25*eu)))
    components={'base_bias_component':(1.-m)*(b-y),
                'p_weighted_amplitude_bias_component':m*p*(up-delta),
                'phase_bias_component':-m*(1.-p)*(delta+d)}
    common.error(sum(components.values()),clipped-y)
    for name,value in components.items():result[name+'_high_rise']=float(value[subset].mean())
    return result


def verify_formula(frame):
    lag=frame.observed_lag1.to_numpy(float);raw=frame.raw_rise_magnitude.to_numpy(float)
    up=np.maximum(0.,raw);p=frame.rise_probability.to_numpy(float)
    down=np.clip(frame.raw_nonrise_magnitude.to_numpy(float),0.,lag)
    tail=lag+p*up-(1.-p)*down
    assert (tail>=-1e-12).all()
    prediction=frame.base_prediction.to_numpy(float)+frame.mixing_fraction.to_numpy(float)*(np.maximum(0.,tail)-frame.base_prediction.to_numpy(float))
    maximum=max(common.error(frame.rise_magnitude,up),common.error(frame.nonrise_magnitude,down),
                common.error(frame.predicted_pm25,prediction))
    np.testing.assert_array_equal(frame.rise_floor_applied.to_numpy(bool),raw<0)
    return maximum


def comparisons(metrics):
    rows,interaction,arms=[],[],[]
    for (fold,seed,arm),part in metrics.groupby(['fold','seed','arm'],sort=False):
        t=part.set_index('mode')
        for new,reference in PRIMARY:
            rows.append(dict(fold=fold,seed=seed,arm=arm,mode=new,reference=reference,
                **{'difference_'+key:float(t.loc[new,key]-t.loc[reference,key]) for key in METRICS}))
        interaction.append(dict(fold=fold,seed=seed,arm=arm,
            **{'interaction_'+key:float(t.loc['affine_mse',key]-t.loc['delta_mse',key]-t.loc['affine_q75',key]+t.loc['delta_q75',key]) for key in METRICS}))
    for (fold,seed,mode),part in metrics.groupby(['fold','seed','mode'],sort=False):
        t=part.set_index('arm')
        for reference in ('real_only','bootstrap'):
            arms.append(dict(fold=fold,seed=seed,mode=mode,arm='parent_epoch100',reference_arm=reference,
                **{'difference_'+key:float(t.loc['parent_epoch100',key]-t.loc[reference,key]) for key in METRICS}))
    assert (len(rows),len(interaction),len(arms))==(81,27,90)
    return pd.DataFrame(rows),pd.DataFrame(interaction),pd.DataFrame(arms)


def audit_intervals(metrics):
    audit=js(OUT/'event_audit/integrity_audit.json')
    assert audit['verified'] and audit['new_fits']==0 and audit['new_random_draws']==0
    table=csv(OUT/'event_audit/all45_event_intervals.csv')
    assert len(table)==45 and not table.duplicated(['fold','arm','method','reference']).any()
    assert set(zip(table.method,table.reference))==set(EVENT_PAIRS)
    for r in table.itertuples(index=False):
        t=metrics[metrics.fold.eq(r.fold)&metrics.arm.eq(r.arm)].pivot(index='seed',columns='mode',values='rmse_high')
        common.error(float((t[r.method]-t[r.reference]).mean()),r.difference_high_rmse)
        assert r.conditional_95pct_lower<=r.conditional_95pct_upper
    return table


def training_diagnostics(fits,protocol):
    """Definition-only NPZ rebuild and all105 saved training CSV loss checks."""
    rows,pseudo,fit_rows=[],[],[]
    for model_folder in dict.fromkeys(Path(p).parent for p in fits.model_path):
        audit=js(model_folder/'training_audit.json')
        source=track(model_folder/'source_fit_arrays.npz')
        assert sha(source)==audit['source_npz_sha256']==sha(track(audit['source_npz_path']))
        with np.load(source,allow_pickle=False) as z:a={key:z[key].copy() for key in z.files}
        assert {key:common.array_sha(value) for key,value in a.items()}==audit['full_array_sha256']
        with np.load(track(model_folder/'affine_arrays.npz'),allow_pickle=False) as z:t={key:z[key].copy() for key in z.files}
        assert {key:common.array_sha(value) for key,value in t.items()}==audit['affine_array_sha256']
        mask=a['rise_mask'];x=a['full_x38'];y=a['full_y'][mask];delta=a['full_delta'][mask]
        np.testing.assert_array_equal(a['full_delta'],a['full_y']-x[:,20])
        np.testing.assert_array_equal(mask,a['full_delta']>0)
        lag=x[mask,20];w=a['changed_full_weights'][mask]
        p,m,b,d=(t[name] for name in ('full_p','full_m','full_base','full_down'))
        aa=(1.-m)*b+m*(x[:,20]-(1.-p)*d);kk=m*p
        assert (kk>0).all()
        expected={'full_a':aa,'full_k':kk,'target_affine':(y-aa[mask])/kk[mask],
            'risk_weight_rise':w,'effective_weight_q75':w*kk[mask],
            'effective_weight_mse':w*kk[mask]**2}
        for name,value in expected.items():np.testing.assert_array_equal(t[name],value)
        fold,arm,seed=audit['fold'],audit['arm'],int(audit['fit_seed'])
        feasibility=FEASIBILITY/f'fold_{fold}/seed_{seed}/{arm}/in_sample_composition_arrays.npz'
        with np.load(track(feasibility),allow_pickle=False) as prior:
            for name,new in [('p',p),('m',m),('base',b),('down',d),('a',aa),('k',kk)]:
                np.testing.assert_array_equal(prior[name],new)
        z=t['target_affine'];negative=z<0;wq=t['effective_weight_q75'];wm=t['effective_weight_mse']
        pseudo.append(dict(fold=fold,arm=arm,fit_seed=seed,n_rise=len(y),n_real=audit['n_real'],
            n_generated=audit['n_generated'],n_negative_z=int(negative.sum()),negative_z_fraction=float(negative.mean()),
            z_min=float(z.min()),z_max=float(z.max()),minimum_k=float(kk[mask].min()),
            original_negative_weight_share=float(w[negative].sum()/w.sum()),
            q75_negative_weight_share=float(wq[negative].sum()/wq.sum()),
            MSE_negative_weight_share=float(wm[negative].sum()/wm.sum()),
            original_weight_sum=float(w.sum()),q75_weight_sum=float(wq.sum()),MSE_weight_sum=float(wm.sum()),
            nuisance_in_sample_not_OOF=True))
        same_folder=fits[fits.model_path.map(lambda path:Path(path).parent==model_folder)]
        assert set(same_folder['mode'])=={'affine_q75','affine_mse'} and len(same_folder)==2
        for fit in same_folder.itertuples(index=False):
            track(fit.model_path);detail=js(model_folder/f'{fit.mode}_fit_audit.json')
            ew=wq if fit.mode=='affine_q75' else wm
            assert detail['fit_X_sha256']==common.array_sha(x[mask])
            assert detail['fit_y_sha256']==common.array_sha(z)
            assert detail['fit_weight_sha256']==common.array_sha(ew)
            params=dict(protocol['q75_parameters' if fit.mode=='affine_q75' else 'mse_parameters'],random_state=seed)
            assert detail['parameters']==params and detail['feature_names']==protocol['input_names']
            common.error(detail['fit_weight_sum'],ew.sum())
            fit_rows.append(dict(fold=fold,arm=arm,fit_seed=seed,mode=fit.mode,n_train=len(y),
                fit_X_sha256=common.array_sha(x[mask]),fit_y_sha256=common.array_sha(z),
                fit_weight_sha256=common.array_sha(ew),fit_weight_sum=float(ew.sum()),
                n_negative_pseudo_target=int(negative.sum()),model_path=str(fit.model_path)))
        saved_risk=csv(model_folder/'training_risk_summary.csv').set_index('mode')
        assert set(saved_risk.index)==set(CELLS)
        for mode in CELLS:
            train=csv(model_folder/f'{mode}_training_predictions.csv')
            np.testing.assert_array_equal(train.row_id,np.flatnonzero(mask))
            np.testing.assert_array_equal(train.context_id,a['context_id'][mask])
            np.testing.assert_array_equal(train.observed_y,y);np.testing.assert_array_equal(train.observed_delta,delta)
            np.testing.assert_array_equal(train.original_risk_weight,w)
            mm=np.ones(len(y)) if mode=='tail_only_q75' else m[mask]
            ca=(1.-mm)*b[mask]+mm*(lag-(1.-p[mask])*d[mask]);ck=mm*p[mask];cz=(y-ca)/ck
            common.error(train.affine_a,ca);common.error(train.affine_k,ck);common.error(train.pseudo_z,cz)
            raw=train.raw_u.to_numpy(float);up=np.maximum(0.,raw)
            np.testing.assert_array_equal(train.clipped_u,up)
            raw_final=ca+ck*raw;deployed=ca+ck*up
            common.error(train.raw_affine_final,raw_final);common.error(train.deployed_final,deployed)
            q_direct=w*np.maximum(.75*(y-raw_final),-.25*(y-raw_final))
            q_pseudo=w*ck*np.maximum(.75*(cz-raw),-.25*(cz-raw))
            mse_direct=w*.5*(y-raw_final)**2;mse_pseudo=w*ck**2*.5*(cz-raw)**2
            common.error(q_direct,q_pseudo);common.error(mse_direct,mse_pseudo)
            computed=dict(n_positive=len(y),negative_raw_u=int((raw<0).sum()),negative_pseudo_target=int((cz<0).sum()),
                original_risk_weight_sum=float(w.sum()),
                mean_unweighted_up_delta_squared_error=float(np.mean((up-delta)**2)),
                raw_affine_weighted_q75=float(q_direct.sum()),
                deployed_weighted_q75=float(np.sum(w*np.maximum(.75*(y-deployed),-.25*(y-deployed)))),
                raw_affine_weighted_half_squared=float(mse_direct.sum()),
                deployed_weighted_half_squared=float(np.sum(w*.5*(y-deployed)**2)),
                q75_identity_max_abs_error=float(np.max(abs(q_direct-q_pseudo))),
                mse_identity_max_abs_error=float(np.max(abs(mse_direct-mse_pseudo))),
                clip_final_max_change=float(np.max(abs(deployed-raw_final))))
            for name,value in computed.items():
                if name in ('q75_identity_max_abs_error','mse_identity_max_abs_error'):
                    # Last-bit evaluation order changes the maximum roundoff,
                    # not the two losses. Both full vectors were checked above.
                    assert np.isfinite(saved_risk.loc[mode,name]) and saved_risk.loc[mode,name]>=0
                else:common.error(saved_risk.loc[mode,name],value)
            rows.append(dict(fold=fold,arm=arm,fit_seed=seed,mode=mode,**computed,
                raw_up_floor_fraction=float((raw<0).mean()),
                clipping_changed_weighted_q75=computed['deployed_weighted_q75']-computed['raw_affine_weighted_q75'],
                clipping_changed_weighted_half_squared=computed['deployed_weighted_half_squared']-computed['raw_affine_weighted_half_squared'],
                training_pseudo_uses_m1=mode=='tail_only_q75'))
    assert (len(rows),len(pseudo),len(fit_rows))==(105,21,42)
    return pd.DataFrame(rows),pd.DataFrame(pseudo),pd.DataFrame(fit_rows)


def expanded_figure(frames,folder,styles):
    """Retrospective Jan1-15 process plot; usable for tick-only visual repair."""
    paper.style();mm=1/25.4;artifacts=[];display=[]
    base=frames['main',42,'parent_epoch100','delta_q75'];dates=pd.to_datetime(base.date)
    extended=dates.between('2023-01-01','2023-01-15');assert int(extended.sum())==15
    jan1=base[base.date.eq('2023-01-01')];assert len(jan1)==1 and float(jan1.observed_pm25.iloc[0])==140.5
    fig,axes=plt.subplots(1,2,figsize=(160*mm,88*mm),sharex=True,sharey=True)
    fig.subplots_adjust(left=.105,right=.985,bottom=.19,top=.78,wspace=.14)
    for ax,modes,title in zip(axes,[('delta_q75','affine_q75','tail_only_q75'),('delta_mse','affine_mse')],
                              ['(a) q75 配对与结构对照','(b) MSE 配对']):
        ax.plot(dates[extended],base.observed_pm25.to_numpy(float)[extended],color='black',marker='o',ms=2.5,lw=1.05,label='观测',zorder=4)
        for mode in modes:
            values=np.stack([frames['main',s,'parent_epoch100',mode].predicted_pm25.to_numpy(float) for s in SEEDS])
            mean=values.mean(0);color,mark,ls=styles[mode]
            ax.plot(dates[extended],mean[extended],color=color,marker=mark,ms=2.3,lw=.9,ls=ls,label=LABEL[mode])
            for i in np.flatnonzero(extended):display.append(dict(figure='Fig03',mode=mode,date=str(dates.iloc[i].date()),
                observed=float(base.observed_pm25.iloc[i]),display_seed_mean=float(mean[i]),
                minimum_seed=float(values[:,i].min()),maximum_seed=float(values[:,i].max())))
        paper.axes_style(ax);ax.set_title(title,pad=5);ax.set_xlabel('日期（2023年）')
        ax.set_xticks(pd.to_datetime(['2023-01-01','2023-01-05','2023-01-10','2023-01-15']))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'));ax.yaxis.set_major_locator(MaxNLocator(5))
    extended_max=max(float(f.predicted_pm25.to_numpy(float)[extended].max()) for key,f in frames.items()
                     if key[0]=='main' and key[2]=='parent_epoch100')
    axes[0].set_ylim(0,max(250.,np.ceil(extended_max/50.)*50.));axes[0].set_ylabel('PM₂.₅/(μg·m⁻³)')
    h0,l0=axes[0].get_legend_handles_labels();h1,l1=axes[1].get_legend_handles_labels()
    fig.legend(h0+h1[1:],l0+l1[1:],loc='upper center',bbox_to_anchor=(.54,.99),ncol=3,columnspacing=1.8,handlelength=2.1)
    for ext in ('png','svg'):
        path=folder/f'Fig03_回顾性扩窗显示新全期最高预测.{ext}';fig.savefig(path,dpi=600);artifacts.append(path)
    plt.close(fig)
    return artifacts,display


def figures(frames,summary):
    paper.style();folder=REPORT/'figures';folder.mkdir();mm=1/25.4
    artifacts,display=[],[]
    fig,axes=plt.subplots(1,2,figsize=(160*mm,88*mm),sharex=True,sharey=True)
    fig.subplots_adjust(left=.105,right=.985,bottom=.19,top=.78,wspace=.14)
    base=frames['main',42,'parent_epoch100','delta_q75'];dates=pd.to_datetime(base.date)
    mask=dates.between('2023-01-05','2023-01-15');assert int(mask.sum())==11
    styles={'delta_q75':('#666666','s','--'),'affine_q75':('#D55E00','^','-'),
            'tail_only_q75':('#009E73','D',':'),'delta_mse':('#666666','s','--'),
            'affine_mse':('#0072B2','^','-')}
    for ax,modes,title in zip(axes,[('delta_q75','affine_q75','tail_only_q75'),('delta_mse','affine_mse')],
                              ['(a) q75 配对与结构对照','(b) MSE 配对']):
        ax.plot(dates[mask],base.observed_pm25.to_numpy(float)[mask],color='black',marker='o',ms=2.5,lw=1.05,label='观测',zorder=4)
        for mode in modes:
            values=np.stack([frames['main',s,'parent_epoch100',mode].predicted_pm25.to_numpy(float) for s in SEEDS])
            mean=values.mean(0);color,mark,ls=styles[mode]
            ax.plot(dates[mask],mean[mask],color=color,marker=mark,ms=2.3,lw=.9,ls=ls,label=LABEL[mode])
            for i in np.flatnonzero(mask):display.append(dict(figure='Fig01',mode=mode,date=str(dates.iloc[i].date()),
                observed=float(base.observed_pm25.iloc[i]),display_seed_mean=float(mean[i]),
                minimum_seed=float(values[:,i].min()),maximum_seed=float(values[:,i].max())))
        paper.axes_style(ax);ax.set_title(title,pad=5);ax.set_xlabel('日期（2023年）')
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=3));ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
        ax.yaxis.set_major_locator(MaxNLocator(5))
    all_values=[float(f.predicted_pm25.to_numpy(float)[mask].max()) for key,f in frames.items()
                if key[0]=='main' and key[2]=='parent_epoch100']
    axes[0].set_ylim(0,max(250.,np.ceil(max(all_values)/50.)*50.))
    axes[0].set_ylabel('PM₂.₅/(μg·m⁻³)')
    h0,l0=axes[0].get_legend_handles_labels();h1,l1=axes[1].get_legend_handles_labels()
    fig.legend(h0+h1[1:],l0+l1[1:],loc='upper center',bbox_to_anchor=(.54,.99),ncol=3,columnspacing=1.8,handlelength=2.1)
    for ext in ('png','svg'):
        path=folder/f'Fig01_主期GAN组合目标配对峰值过程.{ext}';fig.savefig(path,dpi=600);artifacts.append(path)
    plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(170*mm,110*mm),sharey=True)
    fig.subplots_adjust(left=.18,right=.985,bottom=.16,top=.92,wspace=.17,hspace=.25)
    colors={'real_only':'#4A4A4A','bootstrap':'#0072B2','parent_epoch100':'#D55E00'}
    marks={'real_only':'o','bootstrap':'s','parent_epoch100':'^'}
    for ri,metric in enumerate(('rmse_high','rmse_clean')):
        v=summary[metric+'_mean'];s=summary[metric+'_sd']
        left=max(0.,float((v-s).min())-.7);right=float((v+s).max())+.7
        for ci,fold in enumerate(FOLDS):
            ax=axes[ri,ci]
            for ai,arm in enumerate(ARMS):
                part=summary[summary.fold.eq(fold)&summary.arm.eq(arm)].set_index('mode').loc[list(CELLS)]
                ax.errorbar(part[metric+'_mean'],np.arange(5)+(ai-1)*.18,xerr=part[metric+'_sd'],
                    fmt=marks[arm],color=colors[arm],ms=2.6,lw=.55,capsize=1.3)
            ax.set_yticks(np.arange(5),[LABEL[m] for m in CELLS]);ax.set_ylim(4.5,-.5);ax.set_xlim(left,right)
            ax.xaxis.set_major_locator(MaxNLocator(3));paper.axes_style(ax)
            if ri==0:ax.set_title(FLABEL[fold])
            if ci==0:ax.set_ylabel('高值日' if ri==0 else '普通日',labelpad=8)
            if ri==1:ax.set_xlabel('RMSE/(μg·m⁻³)')
    handles=[Line2D([],[],color=colors[a],marker=marks[a],ls='none',ms=3,label=ALABEL[a]) for a in ARMS]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.57,.015),ncol=3,columnspacing=1.7)
    for ext in ('png','svg'):
        path=folder/f'Fig02_三期三数据臂五组误差.{ext}';fig.savefig(path,dpi=600);artifacts.append(path)
    plt.close(fig)
    # Keep the prespecified Fig01 and add an explicit retrospective window.
    extra,more=expanded_figure(frames,folder,styles);artifacts.extend(extra);display.extend(more)
    save('figure_peak_display_values.csv',pd.DataFrame(display))
    return artifacts


def report_text(summary,intervals,pseudo,metrics):
    gan=summary[summary.arm.eq('parent_epoch100')];main=gan[gan.fold.eq('main')].set_index('mode')
    leads=[]
    for new,old in PRIMARY[:2]:
        directions=[]
        for fold in FOLDS:
            t=gan[gan.fold.eq(fold)].set_index('mode')
            directions.append(f'{FLABEL[fold]} {t.loc[old,"rmse_high_mean"]:.2f}→{t.loc[new,"rmse_high_mean"]:.2f}')
        leads.append(f'{LABEL[new]}相对匹配{LABEL[old]}的高值RMSE：'+ '；'.join(directions)+'。')
    rows=[]
    for fold in FOLDS:
        for arm in ARMS:
            for mode in CELLS:
                r=summary[summary.fold.eq(fold)&summary.arm.eq(arm)&summary['mode'].eq(mode)].iloc[0]
                rows.append({'时期':FLABEL[fold],'数据臂':ALABEL[arm],'设置':LABEL[mode],
                    '高值RMSE':f'{r.rmse_high_mean:.2f}±{r.rmse_high_sd:.2f}',
                    '普通日RMSE':f'{r.rmse_clean_mean:.2f}±{r.rmse_clean_sd:.2f}',
                    '高值Bias':f'{r.bias_high_mean:.2f}','峰日估计':f'{r.peak_prediction_mean:.2f}',
                    '峰日偏移/d':f'{r.global_peak_date_offset_days_mean:.1f}',
                    '误报数':f'{r.false_alarm_count_mean:.2f}'})
    peak='；'.join(f'{LABEL[m]} {main.loc[m,"peak_prediction_mean"]:.2f}' for m in CELLS)
    floor_rows=[]
    for fold in FOLDS:
        for mode in CELLS:
            r=gan[gan.fold.eq(fold)&gan['mode'].eq(mode)].iloc[0]
            floor_rows.append({'时期':FLABEL[fold],'设置':LABEL[mode],
                'raw_u<0日数':f'{r.raw_up_floor_count_all_mean:.2f}',
                'floor平均终点改变量':f'{r.floor_final_change_mean_all_mean:.4f}',
                'floor最大终点改变量':f'{r.floor_final_change_max_all_mean:.4f}',
                '上涨幅度RMSE':f'{r.rise_delta_rmse_high_rise_mean:.2f}',
                '高值上涨最终RMSE':f'{r.rmse_high_rise_mean:.2f}'})
    maxima=[]
    selected=metrics[metrics.fold.eq('main')&metrics.arm.eq('parent_epoch100')&metrics['mode'].isin(('affine_q75','affine_mse'))]
    for r in selected.itertuples(index=False):
        maxima.append({'设置':LABEL[r.mode],'seed':r.seed,'全期最高预测日':r.maximum_prediction_date,
            '当日估计':f'{r.maximum_prediction:.2f}','当日实测':f'{r.observed_at_maximum_prediction:.2f}'})
    ev=intervals.copy();ev['时期']=ev.fold.map(FLABEL);ev['数据臂']=ev.arm.map(ALABEL)
    ev['对照']=ev.apply(lambda r:LABEL[r.method]+'−'+LABEL[r.reference],axis=1)
    ev['高值RMSE差']=ev.difference_high_rmse.map(lambda x:f'{x:.3f}')
    ev['条件事件95%区间']=ev.apply(lambda r:f'[{r.conditional_95pct_lower:.3f}, {r.conditional_95pct_upper:.3f}]',axis=1)
    body=[*leads,
        '固定五格、42次新上涨头拟合、135组预测，全部保留。两种新目标分别与同损失的旧delta目标配对；Tail-q75只在所有推理行令m=1，p仍为原分数，是结构对照。没有新增GAN、生成行、随机抽样、阈值搜索或自动采用。',
        '主期真实最高浓度为231.2 μg·m⁻³，固定峰日各组预测：'+peak+'。不把误差下降视为峰值问题已经解决。峰高、峰日、普通日和误报必须同时判断，不能只以一张峰图或1:1两侧比例认定达标。',
        '下表为各seed先算指标，再取均值±样本SD；真实数据臂三个展示seed复用实际seed42模型。图1三seed均值曲线只展示，不作为新集成模型计算指标。',
        paper.md_table(pd.DataFrame(rows),list(rows[0])),
        '全期最高预测日是全期argmax，可能切换到其他污染事件；日期偏移均值不能解释为同一主峰提前。下面保留两个新头在主期GAN的全部seed日期。图1预先固定为01-05至01-15，只展示原主峰过程；为显露漏出该窗口的最大预测，图3回顾性扩展至01-01至01-15。01-01实测140.5，本身是高值日，不能把该日全期argmax错误叫普通日误报；完整全期普通日误报另计入上表。',
        paper.md_table(pd.DataFrame(maxima),list(maxima[0])),
        '组合目标使用同一训练来源内拟合的nuisance：a=(1−m)b+m[L−(1−p)d]、k=mp、z=(y−a)/k；保留原X38、正增量掩码和风险w，q75用w·k、MSE用w·k²，不归一。它们是same-source的未floor仿射风险surrogate，不是OOF或自然概率校准；只在上涨子集拟合也不等于优化全样本浓度风险。',
        '21个来源的负伪目标分布及有效权重占比完整保存于training_pseudo_target_summaries.csv与training_negative_target_weight_shares.csv。伪目标是补偿量，不是真实污染增量，不赋予新的物化意义。负z表示固定a已高于y，非负u无法在该行完全修正；不clip z。',
        '部署仍令u=max(0,raw_u)。因此仿射loss恒等式不涵盖raw_u<0后的部署截断；下表明确给出GAN验证的floor影响。幅度u对Δ的RMSE与最终浓度对y的RMSE分别列出，不能混用作训练—验证比较。',
        paper.md_table(pd.DataFrame(floor_rows),list(floor_rows[0])),
        '自然验证上的phase分数未经校准，固定base/mix/phase可能产生目标与终点误差的不一致。本报告保存高值上涨组的三项精确偏差分解；这是公式归账，不是因果定位。仅对m=1结构对照也保留全样本回落及普通日代价。',
        '全部45个固定事件对照如下，负差表示RMSE较低。区间复用既有5000次整事件抽样，是固定模型在反复查看的探索性验证上的条件区间，不含重新训练不确定性，不是新盲测证据，不据区间选择新方法。',
        paper.md_table(ev,['时期','数据臂','对照','高值RMSE差','条件事件95%区间']),
        '原9个GAN池及物化代理验收不变。目标补偿不新增独立极端事件，也不建立新的物理定律。后续若做事件阻断OOF，原GAN已见完整训练前缀，不能仅按context_id拆池就称全流程无泄漏。',
        '[135个逐seed指标](all135_per_seed_metrics.csv) · [45组均值与SD](all45_groups_mean_sd.csv) · [主要配对](primary_matched_contrasts_mean_sd.csv) · [135组幅度与截断诊断](all135_target_floor_diagnostics.csv) · [完整事件区间](all45_conditional_event_intervals.csv) · [核验收据](report_integrity.json)']
    (REPORT/'完整结果.md').write_text('\n\n'.join(body)+'\n',encoding='utf-8')
    argmax_notes=[]
    for mode in ('affine_q75','affine_mse'):
        part=metrics[metrics.fold.eq('main')&metrics.arm.eq('parent_epoch100')&metrics['mode'].eq(mode)].set_index('seed')
        argmax_notes.append(LABEL[mode]+'：'+ '、'.join(f'{seed}为{part.loc[seed,"maximum_prediction_date"]}' for seed in SEEDS))
    (REPORT/'图注.md').write_text(
        '图1 主期GAN固定2023-01-05至01-15的观测与估计过程。左：q75 delta/组合目标及m=1结构对照；右：MSE delta/组合目标。曲线为三个固定seed的预测均值，仅用于展示，未评价为新集成模型。相同坐标范围，不截去偏高结果。\n\n'
        '图2 全部三期、三数据臂、五种固定设置的高值日（观测>75）及普通日RMSE。点为逐seed指标均值，线为样本SD，不是置信区间；真实数据臂复用实际seed42拟合。Tail-q75只令m=1，不使用真实阶段标签。\n\n'
        '图3 为显露漏出原图1窗口的新全期最大预测，回顾性扩展到2023-01-01至01-15，未替换预定图1。两面板、固定方法和全部seed均保留；曲线仍为seed预测均值，仅展示。01-01实测140.5，为高值日。各模型自身的全期argmax日期为：'+ '；'.join(argmax_notes)+
        '。这些逐seed日期不能从均值曲线的argmax反推，也不等于均值曲线峰位。\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');args=parser.parse_args()
    if not args.run:parser.error('Explicit --run required after completion, independent audit and event notice')
    assert not REPORT.exists(),'Refusing overwrite'
    complete=js(OUT/'experiment_complete.json')
    assert complete['completed'] and complete['actual_new_fits']==42 and complete['prediction_collections']==135
    assert js(OUT/'integrity_audit.json')['verified']
    protocol=js(OUT/'protocol_before_fitting.json')
    receipt=js(OUT/'source_integrity_after.json');assert receipt['unchanged']
    protected=receipt['source_sha256'];assert all(sha(p)==h for p,h in protected.items())
    table=csv(OUT/'validation_metrics.csv');fits=csv(OUT/'fit_counts.csv')
    expected={(f,s,a,m) for f in FOLDS for s in SEEDS for a in ARMS for m in CELLS}
    assert len(table)==135 and set(map(tuple,table[KEYS].to_numpy()))==expected and not table.duplicated(KEYS).any()
    assert len(fits)==42 and fits.groupby('mode').size().to_dict()=={'affine_q75':21,'affine_mse':21}
    fast,thresholds=common.training_thresholds()
    for path,value in common.HASHES.items():track(path);assert HASHES[str(Path(path).resolve())]==value
    frames={};rows=[];floor_rows=[];peaks=[];metric_max=formula_max=0.
    for r in table.itertuples(index=False):
        key=(r.fold,r.seed,r.arm,r.mode);frame=csv(r.predictions_path);frames[key]=frame
        result=common.recompute(frame,fast[r.fold]);extra=target_and_floor_metrics(frame)
        formula_max=max(formula_max,verify_formula(frame))
        for name,value in result.items():
            if name in table.columns:
                if isinstance(value,str):assert getattr(r,name)==value
                else:metric_max=max(metric_max,common.error(getattr(r,name),value))
        rows.append(dict(zip(KEYS,key),**result,**extra));floor_rows.append(dict(zip(KEYS,key),**extra))
        i=int(np.argmax(frame.observed_pm25.to_numpy(float)));peak=frame.iloc[i]
        peaks.append(dict(zip(KEYS,key),date=str(peak.date),observed=float(peak.observed_pm25),
            predicted=float(peak.predicted_pm25),lag=float(peak.observed_lag1),p=float(peak.rise_probability),
            raw_up=float(peak.raw_rise_magnitude),up=float(peak.rise_magnitude),down=float(peak.nonrise_magnitude),
            base=float(peak.base_prediction),mix=float(peak.mixing_fraction)))
    old_count=0
    for fold in FOLDS:
        for seed in SEEDS:
            for arm in ARMS:
                base=frames[fold,seed,arm,'delta_q75']
                old=csv(Q75/f'fold_{fold}/seed_{seed}/{arm}/rise_q75_38_soft/predictions.csv')
                old_mse=csv(MSE/f'fold_{fold}/seed_{seed}/{arm}/mse38/predictions.csv')
                for mode,original in [('delta_q75',old),('delta_mse',old_mse)]:
                    frame=frames[fold,seed,arm,mode]
                    for field in ('date','observed_pm25','predicted_pm25','raw_rise_magnitude'):
                        np.testing.assert_array_equal(frame[field],original[field])
                    old_count+=1
                for mode in CELLS:
                    frame=frames[fold,seed,arm,mode]
                    for field in ('date','observed_pm25','observed_lag1','rise_probability','nonrise_magnitude',
                                  'base_prediction','gate_probability','original_prediction'):
                        np.testing.assert_array_equal(frame[field],base[field])
                    if mode=='tail_only_q75':
                        np.testing.assert_array_equal(frame.mixing_fraction,np.ones(len(frame)))
                        np.testing.assert_array_equal(frame.raw_rise_magnitude,base.raw_rise_magnitude)
                    else:np.testing.assert_array_equal(frame.mixing_fraction,base.mixing_fraction)
        for mode in CELLS:
            for seed in SEEDS[1:]:
                pd.testing.assert_frame_equal(frames[fold,42,'real_only',mode],frames[fold,seed,'real_only',mode],check_exact=True)
    assert old_count==54
    metrics=pd.DataFrame(rows);summary=common.summarize(metrics,['fold','arm','mode'],METRICS)
    assert len(summary)==45
    primary,interaction,arms=comparisons(metrics);intervals=audit_intervals(metrics)
    assert js(FEASIBILITY/'integrity_audit.json')['verified']
    training,pseudo,fit_diagnostics=training_diagnostics(fits,protocol)
    negative=csv(FEASIBILITY/'all21_negative_target_weight_shares.csv')
    assert len(pseudo)==len(negative)==21
    REPORT.mkdir();track(__file__);track(common.__file__);track(paper.__file__)
    save('all135_per_seed_metrics.csv',metrics);save('all45_groups_mean_sd.csv',summary)
    save('all135_target_floor_diagnostics.csv',pd.DataFrame(floor_rows));save('all135_peak_components.csv',pd.DataFrame(peaks))
    save('training_thresholds.csv',thresholds);save('training_pseudo_target_summaries.csv',pseudo)
    save('training_negative_target_weight_shares.csv',negative)
    save('all105_training_risk_and_floor_audit.csv',training)
    save('all42_fit_array_audit.csv',fit_diagnostics)
    save('primary_matched_contrasts_per_seed.csv',primary)
    dm=['difference_'+m for m in METRICS]
    save('primary_matched_contrasts_mean_sd.csv',common.summarize(primary,['fold','arm','mode','reference'],dm))
    save('loss_target_interaction_per_seed.csv',interaction)
    save('loss_target_interaction_mean_sd.csv',common.summarize(interaction,['fold','arm'],['interaction_'+m for m in METRICS]))
    save('data_arm_descriptive_contrasts_per_seed.csv',arms)
    save('data_arm_descriptive_contrasts_mean_sd.csv',common.summarize(arms,['fold','mode','arm','reference_arm'],dm))
    save('all45_conditional_event_intervals.csv',intervals)
    artifacts=figures(frames,summary);report_text(summary,intervals,pseudo,metrics)
    assert all(sha(path)==h for path,h in HASHES.items()) and all(sha(path)==h for path,h in protected.items())
    dump(REPORT/'report_integrity.json',dict(verified=True,new_fits=0,new_GAN_calls=0,new_draws=0,
        prediction_collections=135,mean_groups=45,exact_old_prediction_reproductions=54,
        training_risk_collections_independently_recomputed=105,fit_arrays_independently_recomputed=42,
        independent_metric_max_difference=metric_max,independent_formula_max_difference=formula_max,
        primary_contrast_seed_rows=81,event_interval_rows=45,no_model_loading=True,
        both_rise_target_and_final_concentration_metrics_reported=True,
        training_pseudo_targets_are_same_source_not_OOF=True,negative_z_and_weight_mass_preserved=True,
        final_rise_floor_effects_all135_independently_recomputed=True,
        no_constrained_loss_optimum_or_natural_calibration_claim=True,
        all5_cells_all_folds_all_arms_all_seeds_kept=True,no_selection_or_adoption=True,
        conditional_event_intervals_not_blind_test=True,figure_seed_means_display_only=True,
        PNG_dpi=600,figure_dimensions_mm={'Fig01':[160,88],'Fig02':[170,110],'Fig03':[160,88]},
        original_Fig01_prespecified_window_retained=True,Fig03_explicitly_retrospective_window_expansion=True,
        Fig03_window=['2023-01-01','2023-01-15'],Jan1_observed_140p5_high_day_not_clean_false_alarm=True,
        figures=[str(p) for p in artifacts],runner_protected_sources_unchanged=True,source_sha256=HASHES,
        output_sha256={str(p.relative_to(REPORT)):sha(p) for p in REPORT.rglob('*') if p.is_file()}))
    print(json.dumps(dict(completed=True,new_fits=0,report=str(REPORT),metric_max=metric_max,formula_max=formula_max),ensure_ascii=False))


if __name__=='__main__':main()
