"""Zero-fit fixed all-row geometry diagnosis after the failed representation screen.

Leverage is a ridge-design diagnostic, not fitted regression or a certified
influence function for simplex/soft-sign constraints. No optimizer is called.
"""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import json,hashlib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/context_pair_correction_20261019_repaired'
DEST=ROOT/'diagnostics/context_pair_support_20261019'
REVIEW=ROOT/'diagnostics/context_pair_repaired_review_20261019'
SEEDS=[42,2026,3407];FOLDS=['2018','2019','2020']
ARMS=['S_scale','I_context','K_pair_context','KP_pair_context_soft']
NAMES=['dD','dR','intercept','b_z','zNO2','zDI','zRI','b_z_zNO2','b_z_zDI','b_z_zRI','kappa_z_NO2','kappa_z_DI','kappa_z_RI']
SOURCES={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def track(p):
    p=Path(p).resolve();h=sha(p);assert str(p) not in SOURCES or SOURCES[str(p)]==h,p
    SOURCES[str(p)]=h;return p
def read(p):return json.loads(track(p).read_text(encoding='utf-8-sig'))
def bank(p):
    with np.load(track(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def csv(p):return pd.read_csv(track(p),float_precision='round_trip')
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def distances(q,t):
    d2=((q[:,None,:]-t[None,:,:])**2).sum(2)/q.shape[1]
    return np.sqrt(np.maximum(d2,0))
def desc(x):
    q=np.quantile(x,[0,.01,.5,.95,.99,1]);return dict(zip(['min','q01','median','q95','q99','max'],map(float,q)))
def main():
    assert not DEST.exists();DEST.mkdir()
    protocol=dict(time=datetime.now(timezone(timedelta(hours=8))).isoformat(),fixed_before_diagnostic_values=True,
      audit_fits=0,optimizer_calls=0,regression_coefficients_fitted=0,numeric_cap='2021-02-21',
      scope='All three frozen past-OOF train banks and all1089 evaluation days, all3seeds; no chosen peak or feature threshold.',
      geometry='10observed basis columnsH[:,3:] excluding experts/intercept, frozen trainingOOF units, Euclidean/sqrt10; KNNk20 fixed. Training NN leaveoneout.',
      leverage='h^T(Htrain^THtrain+n*.01diag(0,0,0,1,...,1))^+h; pinv rcond1e-12. No y used. Geometric only: ignores simplex face/softsign Hessian.',
      range='Each frozenH13 column train/eval empirical min/q01/median/q95/q99/max, train-mean/std shift and outside_train_minmax counts. Fixed allcolumns.',
      labels='Observedlabels only final high/ordinary and residual groups for descriptive tables; no source/threshold/feature/model chosen from them.',
      negative_inputs='Enumerate every negativecurrentXT PM in capped pairbank and every affected OOF/eval row; retain originalrawvalues unchanged.',
      caution='Repeatedfolds/seeds not independent replication; OOFexpert training-age/covariate shift descriptive, cannot prove error causation or Bayes ceiling.')
    write(DEST/'protocol_before_diagnostic.json',protocol)
    assert read(REVIEW/'audit_receipt.json')['verified'];pair=bank(OUT/'pair_feature_bank.npz')
    raw=bank(ROOT/'outputs/oof_spatial_correction_20261019/training_features.npz');assert pair['dates'][-1]=='2021-02-21'
    rows=[];ranges=[];leverage=[];stats=[];negative=[];negative_predictions=[]
    negids=np.flatnonzero(pair['peer_PM'][:,0]<0)
    for i in negids:
        item=dict(date=str(pair['dates'][i]),XT_PM=float(pair['peer_PM'][i,0]),ZZ_PM=float(pair['peer_PM'][i,1]),b0=float(pair['b0'][i]),
          observed_CS=float(raw['y'][i,0]),residual=float(raw['y'][i,0]-pair['b0'][i]))
        for j,c in enumerate(['NO2','DI','RI']):
            item['kappa_'+c]=float(pair['kappa'][i,j]);item['XT_'+c]=float(pair['peer_chemistry'][i,0,j]);item['ZZ_'+c]=float(pair['peer_chemistry'][i,1,j])
        negative.append(item)
    for seed in SEEDS:
        for fold in FOLDS:
            folder=OUT/f'inputs/seed_{seed}/fold_{fold}';f=bank(folder/'fit_arrays.npz');e=bank(folder/'evaluation_inputs_NO_LABELS.npz')
            H=f['H_K_pair_context'];E=e['H_K_pair_context'];n=len(H)
            ids=np.searchsorted(pair['dates'],e['dates']);truth=raw['y'][ids,0];residual=truth-e['base']
            gram=H.T@H+n*.01*np.diag(np.r_[np.zeros(3),np.ones(10)])
            eigen=np.linalg.eigvalsh(gram);inverse=np.linalg.pinv(gram,rcond=1e-12)
            tl=np.einsum('ij,jk,ik->i',H,inverse,H);el=np.einsum('ij,jk,ik->i',E,inverse,E)
            regularization_trace=float(np.trace(inverse@(H.T@H)))
            stats.append(dict(seed=seed,fold=fold,n_meta=n,n_eval=len(E),gram_rank=int(np.linalg.matrix_rank(gram,tol=max(eigen)*1e-12)),
                gram_min_eigenvalue=float(eigen[0]),gram_condition=float(np.linalg.cond(gram)),effective_ridge_data_df=regularization_trace,
                train_leverage_max=float(tl.max()),eval_leverage_max=float(el.max()),train_leverage_q95=float(np.quantile(tl,.95)),
                eval_above_train_leverage_max=int((el>tl.max()).sum()),meta_negative_XT=int(np.isin(f['dates'],pair['dates'][negids]).sum()),
                eval_negative_XT=int(np.isin(e['dates'],pair['dates'][negids]).sum())))
            for j,name in enumerate(NAMES):
                tr=H[:,j];ev=E[:,j];sd=float(tr.std(ddof=0))
                item=dict(seed=seed,fold=fold,feature=name,training_n=n,evaluation_n=len(E),train_mean=float(tr.mean()),train_sd=sd,
                  evaluation_mean=float(ev.mean()),evaluation_sd=float(ev.std(ddof=0)),evaluation_below_train_min=int((ev<tr.min()).sum()),
                  evaluation_above_train_max=int((ev>tr.max()).sum()),evaluation_mean_shift_in_train_sd=float((ev.mean()-tr.mean())/sd) if sd>1e-14 else None,
                  evaluation_SD_div_train_SD=float(ev.std(ddof=0)/sd) if sd>1e-14 else None)
                item.update({'train_'+k:v for k,v in desc(tr).items()});item.update({'evaluation_'+k:v for k,v in desc(ev).items()});ranges.append(item)
            # Full H ridge geometry varies by seed because cached experts vary.
            for j,date in enumerate(e['dates']):
                leverage.append(dict(seed=seed,fold=fold,date=str(date),observed_PM25=float(truth[j]),residual=float(residual[j]),
                    geometric_ridge_leverage=float(el[j]),above_training_max=bool(el[j]>tl.max()),
                    above_training_q95=bool(el[j]>np.quantile(tl,.95)),training_max=float(tl.max()),training_q95=float(np.quantile(tl,.95))))
            if seed==42:
                T=H[:,3:];Q=E[:,3:];dm=distances(Q,T);train_dm=distances(T,T);np.fill_diagonal(train_dm,np.inf)
                nearest_training=np.min(train_dm,axis=1);nearest=np.argsort(dm,axis=1,kind='stable')[:,:20]
                for j,date in enumerate(e['dates']):
                    kz=E[j,10:13];out=(Q[j]<T.min(0))|(Q[j]>T.max(0))
                    item=dict(fold=fold,date=str(date),observed_PM25=float(truth[j]),residual=float(residual[j]),
                      nearest_meta_date=str(f['dates'][nearest[j,0]]),NN1=float(dm[j,nearest[j,0]]),NN20=float(dm[j,nearest[j,-1]]),
                      NN1_above_training_leaveoneout_q95=bool(dm[j,nearest[j,0]]>np.quantile(nearest_training,.95)),
                      NN1_training_leaveoneout_q95=float(np.quantile(nearest_training,.95)),any_basis_outside_train_range=bool(out.any()),
                      n_basis_outside_train_range=int(out.sum()),kappa_z_squared_norm=float(kz@kz),kappa_z_maxabs=float(abs(kz).max()),
                      negative_current_XT=bool(pair['peer_PM'][ids[j],0]<0))
                    for k,c in enumerate(['NO2','DI','RI']):
                        item['kappa_z_'+c]=float(kz[k]);item['kappa_'+c]=float(e['kappa'][j,k]);item['kappa_outside_meta_range_'+c]=bool(kz[k]<T[:,7+k].min() or kz[k]>T[:,7+k].max())
                    rows.append(item)
            for arm in ARMS:
                predictions=csv(OUT/f'fits/seed_{seed}/fold_{fold}/{arm}/predictions_NO_LABELS.csv')
                for j in np.flatnonzero(np.isin(e['dates'],pair['dates'][negids])):
                    item=predictions.iloc[j].to_dict();item.update(seed=seed,fold=fold,arm=arm,observed_PM25=float(truth[j]),residual=float(residual[j]))
                    negative_predictions.append(item)
    geom=pd.DataFrame(rows);lev=pd.DataFrame(leverage);ran=pd.DataFrame(ranges);st=pd.DataFrame(stats)
    assert len(geom)==1089 and len(lev)==3267 and len(ran)==117 and len(st)==9
    geom.to_csv(DEST/'all1089days_observed_basis_support.csv',index=False);lev.to_csv(DEST/'all3267seed_days_ridge_geometry.csv',index=False)
    ran.to_csv(DEST/'all117feature_range_shift_rows.csv',index=False);st.to_csv(DEST/'all9fold_seed_geometry_summary.csv',index=False)
    pd.DataFrame(negative).to_csv(DEST/'all_capped_negative_XT_inputs.csv',index=False)
    pd.DataFrame(negative_predictions).to_csv(DEST/'all_affected_negative_XT_predictions.csv',index=False)
    summaries=[]
    for fold in FOLDS+['pooled']:
        part=geom if fold=='pooled' else geom[geom.fold.eq(fold)]
        for group,mask in [('all',np.ones(len(part),bool)),('high',part.observed_PM25.to_numpy()>75),('ordinary',part.observed_PM25.to_numpy()<=75),
            ('residual_gt25',part.residual.to_numpy()>25),('residual_gt50',part.residual.to_numpy()>50),('residual_lt_minus25',part.residual.to_numpy()<-25),
            ('negative_XT',part.negative_current_XT.to_numpy(bool))]:
            ss=part[mask];row=dict(fold=fold,group=group,n=len(ss))
            if len(ss):
                for key in ['NN1','NN20','kappa_z_squared_norm','kappa_z_maxabs']:row[key+'_median']=float(ss[key].median());row[key+'_max']=float(ss[key].max())
                for key in ['NN1_above_training_leaveoneout_q95','any_basis_outside_train_range','negative_current_XT']:row[key+'_count']=int(ss[key].sum())
            summaries.append(row)
    summary=pd.DataFrame(summaries);summary.to_csv(DEST/'fixed_groups_support_summary_DIAGNOSTIC_ONLY.csv',index=False)
    for p,h in SOURCES.items():assert sha(p)==h,p
    write(DEST/'source_hashes.json',SOURCES)
    receipt=dict(verified=True,audit_fits=0,optimizer_calls=0,regression_coefficients_fitted=0,read_only_training_outputs=True,
      numeric_cap='2021-02-21',all_observed_basis_days=1089,all_seed_geometry_days=3267,all_feature_range_rows=117,
      all_negative_XT_dates=len(negids),negative_XT_evaluation_dates=int(geom.negative_current_XT.sum()),
      all_negative_XT_newarm_seed_predictions=len(negative_predictions),old_internal_validation_read=False,outer_evaluation=False,
      source_files_unchanged=len(SOURCES),script_sha256=sha(__file__))
    write(DEST/'completion_receipt.json',receipt)
    lines=['# 冻结表示的支持范围（零拟合诊断）','',
      '全部固定折与全部评价日均纳入，没有按峰日选择阈值或剔除数据。所有新均值/尺度仍来自原合法 OOF 行；此处只计算几何量，不更新模型。','',
      'κ 是两邻城 PM 与化学代理的配对协方差；它的标准化幅度和交互项范围可能在评价年份移位。岭设计杠杆仅描述冻结设计矩阵，未计 simplex 活跃面和物化软罚的 Hessian，不是实际参数影响函数或异常判定。','',
      f'原始前缀有 {len(negids)} 个湘潭当前 PM 负值日期；其中 {int(geom.negative_current_XT.sum())} 天进入本轮 1089 日评价。原输入全部保留，未以负值或误差为依据删除。','',
      '完整范围见 all117feature_range_shift_rows.csv；全部日期支持距离见 all1089days_observed_basis_support.csv；三 seed 几何杠杆见 all3267seed_days_ridge_geometry.csv。逐日分组是事后描述，不能用于宣称盲验证或从中挑选新阈值。','',
      summary.to_markdown(index=False),'',st.to_markdown(index=False)]
    (DEST/'零拟合支持诊断.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(receipt,ensure_ascii=False,indent=2));print(st.to_string(index=False));print(summary[summary.fold.eq('pooled')].to_string(index=False))

if __name__=='__main__':main()
