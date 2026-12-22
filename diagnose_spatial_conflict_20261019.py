"""Frozen 2019-fold tree paths and input-only spatial perturbations, zero fits.

No future-period data or target concentration enters a counterfactual input.
Path decompositions are order dependent model diagnostics, not causal effects.
"""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
STUDY=ROOT/'outputs/spatial_information_pilot_20261018'
OUT=ROOT/'diagnostics/spatial_conflict_design_20261019'
SCENARIOS=['original','XT_to_own_lag1','ZZ_to_own_lag1','both_to_own_lag1',
           'XT_to_neighbour_mean','ZZ_to_neighbour_mean','both_to_neighbour_mean']
SOURCES={}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def track(path):
    path=Path(path).resolve();h=sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)]==h,path
    SOURCES[str(path)]=h;return path
def js(path):return json.loads(track(path).read_text(encoding='utf-8-sig'))
def bank(path):
    with np.load(track(path),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def dump(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def model_mapping(model):
    return {f['feature_index']:f['flat_feature_index'] for f in model['features_info']['float_features']}


def indices(tree,mapping,x):
    x=np.asarray(x,dtype=np.float32);ix=np.zeros(len(x),np.int64)
    for depth,split in enumerate(tree.get('splits') or []):
        assert split['split_type']=='FloatFeature'
        col=mapping[split['float_feature_index']]
        ix|=(x[:,col]>np.float32(split['border'])).astype(np.int64)<<depth
    return ix


def predict(model,x):
    mapping=model_mapping(model);value=np.zeros(len(x),float)
    for tree in model['oblivious_trees']:
        value+=np.asarray(tree['leaf_values'])[indices(tree,mapping,x)]
    scale,bias=model['scale_and_bias'];assert len(bias)==1
    return scale*value+bias[0]


def prefix_expectations(leaf,weight,depth):
    """Saved-cover weighted leaf expectations, unweighted fallback if no cover."""
    leaf_ids=np.arange(len(leaf));values=[];weights=[]
    for d in range(depth+1):
        e=np.empty(2**d);w=np.empty(2**d)
        for prefix in range(2**d):
            mask=(leaf_ids&((1<<d)-1))==prefix
            denom=weight[mask].sum();w[prefix]=denom
            e[prefix]=np.dot(leaf[mask],weight[mask])/denom if denom else leaf[mask].mean()
        values.append(e);weights.append(w)
    return values,weights


def decompose(model,train_x,train_y,x,names,query_index):
    mapping=model_mapping(model);scale,bias=model['scale_and_bias']
    contribution=np.zeros((len(x),len(names)));base=float(bias[0]);tree_rows=[];path_rows=[]
    raw=np.zeros(len(x));covers=[]
    for number,tree in enumerate(model['oblivious_trees']):
        splits=tree.get('splits') or [];depth=len(splits)
        leaf=np.asarray(tree['leaf_values'],float)
        weight=np.asarray(tree['leaf_weights'],float)
        values,weights=prefix_expectations(leaf,weight,depth)
        txidx=indices(tree,mapping,train_x);xidx=indices(tree,mapping,x)
        truecounts=np.bincount(txidx,minlength=len(leaf))
        base+=float(scale*values[0][0]);raw+=scale*leaf[xidx]
        covers.append(truecounts[xidx])
        for d,split in enumerate(splits):
            col=mapping[split['float_feature_index']]
            parent=xidx&((1<<d)-1);child=xidx&((1<<(d+1))-1)
            delta=scale*(values[d+1][child]-values[d][parent])
            contribution[:,col]+=delta
            q=query_index;qp=int(parent[q]);qc=int(child[q])
            path_rows.append(dict(tree=number,depth=d,feature=names[col],flat_column=col,
                query_value=float(x[q,col]),float32_threshold=float(np.float32(split['border'])),
                went_greater_than_threshold=bool(np.float32(x[q,col])>np.float32(split['border'])),
                saved_cover_parent=float(weights[d][qp]),saved_cover_child=float(weights[d+1][qc]),
                path_contribution_raw=float(delta[q]),empty_cover_fallback=bool(weights[d+1][qc]==0)))
        qleaf=int(xidx[query_index]);members=txidx==qleaf
        tree_rows.append(dict(tree=number,query_leaf=qleaf,training_rows_in_query_leaf=int(members.sum()),
             saved_leaf_weight=float(weight[qleaf]),tree_leaf_value_raw=float(scale*leaf[qleaf]),
             train_target_mean_in_query_leaf=float(train_y[members].mean()) if members.any() else None,
             train_target_max_in_query_leaf=float(train_y[members].max()) if members.any() else None,
             train_high_rows_in_query_leaf=int((train_y[members]>75).sum()),
             splits_on_XT_same_day=int(sum(mapping[s['float_feature_index']]==54 for s in splits)),
             splits_on_ZZ_same_day=int(sum(mapping[s['float_feature_index']]==55 for s in splits))))
    raw+=bias[0]
    residual=np.abs(base+contribution.sum(axis=1)-raw)
    assert residual.max()<2e-10
    np.testing.assert_allclose(raw,predict(model,x),atol=2e-10,rtol=0)
    return contribution,base,pd.DataFrame(path_rows),pd.DataFrame(tree_rows),np.stack(covers,axis=1),float(residual.max())


def main():
    if OUT.exists():raise FileExistsError('Existing diagnostic preserved.')
    OUT.mkdir(parents=True);track(__file__)
    dump(OUT/'protocol_before_diagnosis.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),
        new_fits=0,new_GAN_fits=0,numeric_cap='2021-02-21',fold='2019-03-01..2020-02-29',fixed_review_date='2019-09-21',
        scenarios=SCENARIOS,changed_columns_only=['XT_PM25_same_day','ZZ_PM25_same_day'],
        mean_definition='(original XT_same_day + original ZZ_same_day)/2, not involving Changsha target',
        unavailable_input_used=False,target_use='Only after prediction for high-day stratification, errors and support descriptions',
        inference_scope='Frozen same-day estimation only; not forecast repair or causal evidence',
        tree_path='Saved-leaf-cover conditional path expectations in actual tree split order; zero-cover nodes use leaf-value simple mean; not SHAP or causal attribution',
        perturbation_limit='Other features fixed; altered joint inputs can be off empirical support, not a data repair or chosen deployment output',
        no_tuning_or_selection=True,no_old_internal_validation_read=True))
    bundle=bank(STUDY/'training_features.npz');names=js(STUDY/'feature_names.json')
    assert bundle['dates'][0]=='2015-03-08' and bundle['dates'][-1]=='2021-02-21'
    split=bank(STUDY/'oof/fold_2019/split.npz');ti,vi=split['train_positions'],split['validation_positions']
    assert bundle['dates'][ti][-1]=='2019-02-21'
    assert bundle['dates'][vi][0]=='2019-03-01' and bundle['dates'][vi][-1]=='2020-02-29'
    X=bundle['S56_neighbour_same_day'][vi];TX=bundle['S56_neighbour_same_day'][ti]
    y=bundle['y'][vi];ty=bundle['y'][ti];dates=bundle['dates'][vi]
    q=int(np.flatnonzero(dates=='2019-09-21')[0]);n=len(X)
    assert names['S56_neighbour_same_day'][54:]==['XT_PM25_same_day','ZZ_PM25_same_day']
    models={};baseline=[];replay_errors=[]
    for arm in ['L46_local','P54_neighbour_past','S56_neighbour_same_day']:
        folder=STUDY/'oof/fold_2019'/arm
        model=js(folder/'model.json');models[arm]=model
        raw=predict(model,bundle[arm][vi]);saved=pd.read_csv(track(folder/'predictions.csv'),float_precision='round_trip')
        np.testing.assert_array_equal(saved.date.to_numpy(str),dates)
        np.testing.assert_array_equal(saved.observed_pm25.to_numpy(),y)
        error=float(abs(raw-saved.unclipped_prediction.to_numpy()).max());replay_errors.append(error)
        np.testing.assert_allclose(raw,saved.unclipped_prediction.to_numpy(),atol=1e-9,rtol=1e-12)
        baseline.append(dict(arm=arm,date=dates[q],observed_pm25=float(y[q]),prediction_raw=float(raw[q]),
                             prediction_nonnegative=float(max(raw[q],0)),error=float(max(raw[q],0)-y[q])))
    pd.DataFrame(baseline).to_csv(OUT/'highest_day_all_frozen_heads.csv',index=False)
    model=models['S56_neighbour_same_day'];original=predict(model,X)
    matrices={};predictions={};daily=[];summaries=[];query=[]
    mean=X[:,54:56].mean(axis=1)
    for scenario in SCENARIOS:
        altered=X.copy()
        if scenario in ['XT_to_own_lag1','both_to_own_lag1']:altered[:,54]=X[:,46]
        if scenario in ['ZZ_to_own_lag1','both_to_own_lag1']:altered[:,55]=X[:,50]
        if scenario in ['XT_to_neighbour_mean','both_to_neighbour_mean']:altered[:,54]=mean
        if scenario in ['ZZ_to_neighbour_mean','both_to_neighbour_mean']:altered[:,55]=mean
        np.testing.assert_array_equal(altered[:,:54],X[:,:54])
        pred_raw=predict(model,altered);pred=np.maximum(pred_raw,0)
        matrices[scenario]=altered;predictions[scenario]=pred_raw
        query.append(dict(scenario=scenario,date=dates[q],observed_pm25=float(y[q]),
            XT_same_day_input=float(altered[q,54]),ZZ_same_day_input=float(altered[q,55]),
            prediction_raw=float(pred_raw[q]),prediction_nonnegative=float(pred[q]),
            prediction_change_from_original=float(pred_raw[q]-original[q]),
            absolute_error_DIAGNOSTIC_ONLY=float(abs(pred[q]-y[q]))))
        for i,date in enumerate(dates):
            daily.append(dict(date=date,scenario=scenario,observed_pm25=float(y[i]),true_high_day=bool(y[i]>75),
                original_XT_same_day=float(X[i,54]),original_ZZ_same_day=float(X[i,55]),
                XT_same_day_input=float(altered[i,54]),ZZ_same_day_input=float(altered[i,55]),
                prediction_raw=float(pred_raw[i]),prediction_change_from_original=float(pred_raw[i]-original[i])))
        for subgroup,mask in [('all_days',np.ones(n,bool)),('true_high_days',y>75),
                              ('true_high_and_neighbour_gap_gt75',(y>75)&(abs(X[:,54]-X[:,55])>75))]:
            if not mask.any():continue
            summaries.append(dict(scenario=scenario,subgroup=subgroup,n=int(mask.sum()),
                mean_prediction=float(pred[mask].mean()),RMSE_DIAGNOSTIC_ONLY=float(np.sqrt(np.mean((pred[mask]-y[mask])**2))),
                mean_error=float((pred[mask]-y[mask]).mean()),
                mean_change_from_original=float((pred_raw[mask]-original[mask]).mean()),
                fraction_raised_vs_original=float((pred_raw[mask]>original[mask]).mean())))
    pd.DataFrame(query).to_csv(OUT/'highest_day_counterfactuals_DIAGNOSTIC_ONLY.csv',index=False)
    pd.DataFrame(daily).to_csv(OUT/'all_fold_counterfactual_predictions_DIAGNOSTIC_ONLY.csv',index=False)
    pd.DataFrame(summaries).to_csv(OUT/'counterfactual_subgroup_summaries_DIAGNOSTIC_ONLY.csv',index=False)
    contribution,base,path_rows,tree_rows,covers,decomp_error=decompose(model,TX,ty,X,names['S56_neighbour_same_day'],q)
    path_rows.to_csv(OUT/'highest_day_original_tree_paths.csv',index=False)
    tree_rows.to_csv(OUT/'highest_day_original_tree_leaf_support.csv',index=False)
    features=[]
    for i,date in enumerate(dates):
        if y[i]<=75 and i!=q:continue
        for j,name in enumerate(names['S56_neighbour_same_day']):
            features.append(dict(date=date,feature=name,feature_value=float(X[i,j]),
                path_contribution=float(contribution[i,j]),global_path_base=base,raw_prediction=float(original[i])))
    pd.DataFrame(features).to_csv(OUT/'high_day_feature_path_contributions.csv',index=False)
    groups={'local_ENV20':np.arange(20),'local_PM6':np.arange(20,26),'local_ENV_change20':np.arange(26,46),
            'XT_history4':np.arange(46,50),'ZZ_history4':np.arange(50,54),'XT_same_day':np.array([54]),'ZZ_same_day':np.array([55])}
    grouped=[]
    for label,mask in [('all_days',np.ones(n,bool)),('true_high_days',y>75),('highest_day',np.arange(n)==q)]:
        for group,cols in groups.items():
            z=contribution[mask][:,cols].sum(axis=1)
            grouped.append(dict(subgroup=label,feature_group=group,n=int(mask.sum()),mean_path_contribution=float(z.mean()),
                                mean_absolute_group_path_contribution=float(abs(z).mean()),global_path_base=base))
    pd.DataFrame(grouped).to_csv(OUT/'feature_group_path_summary.csv',index=False)
    support=[];mapping=model_mapping(model)
    for scenario in SCENARIOS:
        altered=matrices[scenario];counts=[];changed=0;zero=0
        for tree in model['oblivious_trees']:
            train_ix=indices(tree,mapping,TX);counts_by_leaf=np.bincount(train_ix,minlength=len(tree['leaf_values']))
            orig_ix=int(indices(tree,mapping,X[q:q+1])[0]);ix=int(indices(tree,mapping,altered[q:q+1])[0])
            counts.append(int(counts_by_leaf[ix]));changed+=ix!=orig_ix;zero+=counts_by_leaf[ix]==0
        support.append(dict(scenario=scenario,trees=len(counts),changed_tree_leaves=int(changed),
            zero_training_row_leaves=int(zero),median_training_rows_in_selected_leaf=float(np.median(counts)),
            fraction_selected_leaves_with_lt5_training_rows=float((np.asarray(counts)<5).mean())))
    pd.DataFrame(support).to_csv(OUT/'highest_day_counterfactual_leaf_support.csv',index=False)
    gap=np.abs(TX[:,54]-TX[:,55]);qgap=float(abs(X[q,54]-X[q,55]))
    masks={
        'XT_at_most_query_and_ZZ_at_least_query':(TX[:,54]<=X[q,54])&(TX[:,55]>=X[q,55]),
        'neighbour_gap_at_least_query':gap>=qgap,
        'one_neighbour_above75_other_below35':((TX[:,54]>75)&(TX[:,55]<35))|((TX[:,55]>75)&(TX[:,54]<35)),
        'one_above75_other_below35_and_CS_lag1_below50':(((TX[:,54]>75)&(TX[:,55]<35))|((TX[:,55]>75)&(TX[:,54]<35)))&(TX[:,20]<50)}
    joint=[]
    for name,mask in masks.items():
        joint.append(dict(configuration=name,training_rows=int(mask.sum()),
            train_target_mean=float(ty[mask].mean()) if mask.any() else None,
            train_target_max=float(ty[mask].max()) if mask.any() else None,
            train_target_high_rows=int((ty[mask]>75).sum())))
    dump(OUT/'highest_day_joint_training_support.json',dict(train_rows=len(TX),training_end='2019-02-21',
        query_XT=float(X[q,54]),query_ZZ=float(X[q,55]),query_CS_lag1=float(X[q,20]),query_neighbour_gap=qgap,
        query_gap_train_empirical_CDF_percentile=float(100*(gap<=qgap).mean()),configurations=joint,
        targets_only_used_for_retrospective_description=True))
    neighbours=[]
    for name,cols in [('local46',np.arange(46)),('same_day_pair',np.array([54,55])),('all56',np.arange(56))]:
        scale=TX[:,cols].std(axis=0,ddof=0);scale[scale==0]=1
        dist=np.sqrt(np.mean(((TX[:,cols]-X[q,cols])/scale)**2,axis=1))
        for rank,k in enumerate(np.argsort(dist,kind='stable')[:10],1):
            neighbours.append(dict(coordinates=name,rank=rank,training_date=bundle['dates'][ti[k]],RMS_distance=float(dist[k]),
                training_target_DIAGNOSTIC_ONLY=float(ty[k]),CS_lag1=float(TX[k,20]),XT_same_day=float(TX[k,54]),ZZ_same_day=float(TX[k,55])))
    pd.DataFrame(neighbours).to_csv(OUT/'highest_day_training_neighbours_DIAGNOSTIC_ONLY.csv',index=False)
    for path,h in SOURCES.items():assert sha(path)==h,path
    dump(OUT/'source_hashes.json',SOURCES)
    products={str(p.resolve()):sha(p) for p in OUT.rglob('*') if p.is_file()}
    dump(OUT/'completion_receipt.json',dict(completed=True,passed=True,new_fits=0,optimizer_steps=0,
        maximum_numeric_date='2021-02-21',fold_training_end='2019-02-21',fold_evaluation_end='2020-02-29',
        replayed_original_models=3,maximum_original_prediction_replay_error=max(replay_errors),
        maximum_path_decomposition_closure_error=decomp_error,all_original_sources_unchanged=True,
        target_used_as_input=False,no_model_or_counterfactual_output_selected=True,no_old_internal_validation_read=True,products=products))
    print(pd.DataFrame(baseline).to_string(index=False));print(pd.DataFrame(query).to_string(index=False))
    print(pd.DataFrame(grouped).query('subgroup=="highest_day"').to_string(index=False))
    print(json.dumps(joint,ensure_ascii=False))


if __name__=='__main__':main()
