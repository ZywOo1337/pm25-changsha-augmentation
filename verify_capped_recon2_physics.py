"""Independent saved-artifact audit for the capped R=2 covariance experiment.

Recompute all saved predictions and physical/quota gates without fitting any
model or evaluating the previously exposed test dates. Probe choices are checked
from the frozen A records; B remains an audit and cannot change a choice.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

# Import the established sklearn runtime before importing torch.
import run_experiment as ex
import full_environment_gan as joint
import optimize_experiment as opt
from optimization_utils import allocate_with_caps
import numpy as np
import pandas as pd
import joblib
import torch

ROOT = Path(__file__).resolve().parent
SPARSE = [40, 60, 80, 100]
DENSE = [25, 30, 35, 40, 60, 80, 100]
BOOK = Path('E:/Wechatfiles/xwechat_files/LOCAL_USER/msg/file/2026-10/cities_长株潭_长沙_ctgan_imputed_anomaly.xlsx')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def flag(value):
    if isinstance(value, str):
        assert value.lower() in ('true', 'false'), value
        return value.lower() == 'true'
    assert pd.notna(value), value
    return bool(value)


def equivalent(actual, expected, tolerance=1e-10):
    if actual is None or (isinstance(actual, float) and np.isnan(actual)):
        assert expected is None or pd.isna(expected), (actual, expected)
        return 0.
    if isinstance(actual, (bool, np.bool_)):
        assert bool(actual) == flag(expected), (actual, expected)
        return 0.
    assert pd.notna(expected), (actual, expected)
    difference = abs(float(actual)-float(expected))
    assert difference <= tolerance, (actual, expected, difference)
    return difference


def checkpoint_choice(records, candidates):
    """Reimplement the frozen choice instead of calling the trainer selector."""
    accepted = [r for r in records if r['epoch'] in candidates and r.get('qualified')
                and r.get('score') is not None and np.isfinite(r['score'])]
    return min(accepted, key=lambda r: (r['score'], r['epoch']))['epoch'] if accepted else None


def physical_checks(frame, train, quotas):
    """Double-precision algebra/domain/sign audit from actual accepted rows."""
    if not len(frame):
        return dict(passed=False, quota_complete=False, n_generated=0)
    values = frame[joint.FULL_NAMES].to_numpy(dtype=np.float64)
    y = frame.PM25.to_numpy(dtype=np.float64)
    ws = frame.WS.to_numpy(dtype=np.float64)
    di = frame.DI.to_numpy(dtype=np.float64)
    ri = frame.RI_proxy.to_numpy(dtype=np.float64)
    expected_ws = np.hypot(frame.U10.to_numpy(dtype=np.float64), frame.V10.to_numpy(dtype=np.float64))
    expected_di = frame.BLH.to_numpy(dtype=np.float64)*expected_ws
    expected_ri = frame.NO2.to_numpy(dtype=np.float64)+frame.MDA8.to_numpy(dtype=np.float64)
    domain = bool((frame[['PM25','MDA8','NO2','BLH','SLP','SSR','T2m','TP']].to_numpy(dtype=np.float64)>=0).all()
                  and frame.RH.between(0,100).all() and frame.TCC.between(0,1).all())
    result = dict(n_generated=len(frame), quota_complete=len(frame)==int(quotas.sum()),
        finite=bool(np.isfinite(values).all()), corr_pm_di=float(np.corrcoef(y,di)[0,1]),
        corr_pm_ri_proxy=float(np.corrcoef(y,ri)[0,1]),
        peak_exceedance_rate=float((y>float(train.PM25.max())).mean()), generated_peak=float(y.max()),
        generated_pm_mean=float(y.mean()), generated_pm_std=float(y.std()),
        identity_WS_max_abs_error=float(np.max(np.abs(ws-expected_ws))),
        identity_DI_max_abs_error=float(np.max(np.abs(di-expected_di))),
        identity_RI_max_abs_error=float(np.max(np.abs(ri-expected_ri))),
        class_mismatch_rate=float((frame.requested_cluster!=frame.assigned_cluster).mean()),
        upper_saturation_rate=float((y>=float(train.PM25.max())*.999).mean()), domain_passed=domain)
    result['passed'] = bool(result['quota_complete'] and result['finite'] and domain
        and result['corr_pm_di']<=0 and result['corr_pm_ri_proxy']>=0
        and result['peak_exceedance_rate']==0 and result['class_mismatch_rate']==0
        and result['identity_WS_max_abs_error']<=1e-4 and result['identity_DI_max_abs_error']<=.02
        and result['identity_RI_max_abs_error']<=.001 and result['generated_pm_std']>1e-6)
    return {k: None if isinstance(v,float) and not np.isfinite(v) else v for k,v in result.items()}


def full_metrics(truth, predicted):
    result = ex.metrics(truth, predicted)
    first = np.arange(len(truth))<=(len(truth)-1)//2
    for name, mask in [('a',first),('b',~first)]:
        result.update({f'segment_{name}_{k}':v for k,v in ex.metrics(truth[mask],predicted[mask]).items()})
    return result


def branch_path(out, row):
    return out/f"fold_{row['fold']}"/f"seed_{int(row['seed'])}"/'capped_inverse'/'recon_2'/f"physics_{row['physics_weight']:g}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT/'outputs'/'capped_recon2_physics_20261013')
    args = parser.parse_args(); out = args.output.resolve()
    if not (out/'capped_recon2_physics_complete.json').exists():
        raise RuntimeError('Complete the frozen experiment before its final integrity audit.')
    protocol = opt.read_json(out/'protocol_before_training.json')['protocol']
    complete = opt.read_json(out/'capped_recon2_physics_complete.json')
    source = ROOT/'data'/'supplied_data.csv'
    assert sha(source)==protocol['source_csv_sha256']==complete['source_csv_sha256']
    assert sha(BOOK)==protocol['original_xlsx_sha256']
    assert protocol['no_test_evaluation'] and complete['test_evaluations']==0
    assert protocol['checkpoint_candidates']==DENSE and protocol['secondary_sparse_candidates']==SPARSE
    assert protocol['secondary_dense_candidates']==DENSE and protocol['physics_weights']==[0.,.2]
    assert protocol['reconstruction_weight']==2. and protocol['moment_weight']==5.
    assert protocol['ratio']==.05 and protocol['synthetic_weight']==.25
    code_hashes = opt.read_json(out/'code_sha256.json')
    for name, expected in code_hashes.items():
        assert sha(out/'code_snapshot'/name)==expected, name
    data = pd.read_csv(source,float_precision='round_trip')
    data['date'] = pd.to_datetime(data.Date.astype(str),format='%Y%m%d')
    data = ex.engineer(data[data.date<=pd.Timestamp('2023-08-31')].sort_values('date').reset_index(drop=True))
    metrics = pd.read_csv(out/'validation_metrics.csv',float_precision='round_trip')
    quality = pd.read_csv(out/'accepted_quality.csv',float_precision='round_trip')
    ref = pd.read_csv(out/'reference_metrics.csv',float_precision='round_trip')
    inverse = pd.read_csv(out/'inverse_recon2_reference_metrics.csv',float_precision='round_trip')
    assert not metrics.duplicated(['fold','seed','physics_weight','checkpoint_strategy','kind']).any()
    assert not quality.duplicated(['fold','seed','physics_weight','checkpoint_strategy']).any()
    assert len(quality)==3*3*2*3==complete['generation_sets']
    assert len(metrics)==complete['prediction_rows']
    assert len(ref)==54 and len(inverse)==54
    fits = sum(not flag(v) for v in metrics.fit_reused)
    assert fits==complete['new_prediction_fits']
    assert len(metrics)-fits==complete['prediction_copies']
    metric_differences=[]; model_differences=[]; quality_differences=[]
    audit_rows=[]; configs={}; choices={}; cohort={}; paired=[]
    refroot = ROOT/'outputs'/'full_environment_gan_20261013'
    previous = ROOT/'outputs'/'gan_checkpoint_reconstruction_20261013'
    torch.set_num_threads(4)
    for fold_name,(train_end,val_end) in protocol['folds'].items():
        folder=out/f'fold_{fold_name}'; prep=opt.read_json(folder/'fold_preprocessing.json')
        old_prep=opt.read_json(refroot/f'fold_{fold_name}'/'fold_preprocessing.json')
        train=data[data.date<=pd.Timestamp(train_end)].reset_index(drop=True)
        val=data[(data.date>pd.Timestamp(train_end))&(data.date<=pd.Timestamp(val_end))].reset_index(drop=True)
        assert len(train)==prep['n_train'] and len(val)==prep['n_validation']
        assert prep['train_end']==train_end and prep['validation_end']==val_end
        assert prep['clustering']['B']>=.6 and not prep['clustering']['expansion_triggered']
        for key in ['train_end','validation_end','n_train','n_eligible','n_validation','full_minimum','full_span','selection','clustering','primitives','predictors']:
            assert prep[key]==old_prep[key], (fold_name,key)
        assert prep['predictors']==joint.PREDICTORS and prep['primitives']==joint.PRIMITIVES
        np.testing.assert_array_equal(train[joint.FULL_NAMES].min().to_numpy(),prep['full_minimum'])
        np.testing.assert_array_equal(np.maximum(train[joint.FULL_NAMES].max().to_numpy()-train[joint.FULL_NAMES].min().to_numpy(),1e-8),prep['full_span'])
        for filename in ['eligible_training_clusters.csv','cluster_centers.csv']:
            assert sha(folder/filename)==sha(refroot/f'fold_{fold_name}'/filename), (fold_name,filename)
        inventory=pd.read_csv(folder/'eligible_training_clusters.csv',parse_dates=['date']).set_index('endpoint_id')
        np.testing.assert_array_equal(inventory.index.to_numpy(),np.arange(protocol['generator_base_config']['window'],len(train)))
        np.testing.assert_array_equal(inventory.date.to_numpy(),train.iloc[inventory.index].date.to_numpy())
        quota_info=opt.read_json(folder/'quota_capped_inverse.json')
        quotas=np.asarray(quota_info['quotas'],dtype=int); counts=np.asarray(quota_info['ap_counts'],dtype=int)
        assert len(inventory)==prep['n_eligible'] and quotas.sum()==round(len(inventory)*.05)==quota_info['total']
        assert counts.sum()==len(train) and np.all(quotas<=3*counts)
        np.testing.assert_array_equal(allocate_with_caps(counts,int(quotas.sum()),exponent=1.,cap_multiplier=3.),quotas)
        np.testing.assert_array_equal(quotas,opt.read_json(refroot/f'fold_{fold_name}'/'quota_capped_inverse.json')['quotas'])
        np.testing.assert_array_equal(np.bincount(inventory.cluster.to_numpy()),quota_info['eligible_counts'])
        centers=pd.read_csv(folder/'cluster_centers.csv',float_precision='round_trip')
        cohort[fold_name]=(train,val,prep,quotas,inventory,centers)
        for seed in protocol['seeds']:
            logs={}; probe_meta={}
            for coefficient in protocol['physics_weights']:
                base=folder/f'seed_{seed}'/'capped_inverse'/'recon_2'/f'physics_{coefficient:g}'
                state=opt.read_json(base/'training_complete.json')
                assert state['completed'] and state['seed']==seed and state['epochs']==100 and state['checkpoint_candidates']==DENSE
                logs[coefficient]=pd.read_csv(base/'training_losses.csv',float_precision='round_trip')
                np.testing.assert_array_equal(logs[coefficient].epoch.to_numpy(),np.arange(1,101))
                assert logs[coefficient].phase.tolist()==['pretrain']*20+['adversarial']*80
                assert np.isfinite(logs[coefficient].drop(columns='phase').to_numpy()).all()
                assert logs[coefficient].peak.max()==0, 'Shared hard upper bound should leave zero peak loss.'
                a=opt.read_json(base/'probe_A_scores.json'); b=opt.read_json(base/'probe_B_audit.json')
                assert [r['epoch'] for r in a]==DENSE and [r['epoch'] for r in b]==DENSE
                probe_meta[coefficient]={}
                for bank,records in [('A',a),('B',b)]:
                    meta=opt.read_json(base/f'probe_inventory_{bank}.json'); probe_meta[coefficient][bank]=meta
                    assert meta['bank']==bank and meta['histories_participate_in_training']
                    assert meta['selection_score_reconstruction_weight']==1. and meta['selection_score_moment_weight']==5.
                    ids=np.asarray(meta['endpoint_ids'],dtype=int); labels=np.asarray(meta['labels'],dtype=int)
                    np.testing.assert_array_equal(inventory.cluster.loc[ids].to_numpy(),labels)
                    assert ids.max()==meta['maximum_endpoint_id'] and ids.max()<len(train)
                    assert meta['active_classes']==np.flatnonzero(quotas).tolist()
                    for record in records:
                        assert record['bank']==bank
                        if record.get('score') is not None:
                            assert abs(record['score']-(record['reconstruction']+5.*record['moments']))<1e-6
                            qualified=bool(record['finite'] and record['covered_active_classes']==record['n_active_classes']
                                and record['minimum_class_matching_fraction']>0 and record['domain_passed']
                                and record['peak_exceedance_rate']==0 and np.isfinite(record['score'])
                                and record['corr_pm_di'] is not None and record['corr_pm_di']<=0
                                and record['corr_pm_ri_proxy'] is not None and record['corr_pm_ri_proxy']>=0)
                            assert record['qualified']==qualified
                        else:
                            assert not record['qualified']
                choice=opt.read_json(base/'selection_choices.json')
                expected={'final':100,'sparse_selected':checkpoint_choice(a,SPARSE),'dense_selected':checkpoint_choice(a,DENSE)}
                assert choice['epochs']==expected and choice['sparse_candidates']==SPARSE and choice['dense_candidates']==DENSE
                assert choice['selection_uses_A_only'] and choice['B_does_not_reselect'] and choice['validation_not_used']
                assert choice['primary']=='final'
                assert opt.read_json(base/'checkpoint_choice.json')['selected_epoch']==expected['dense_selected']
                choices[(fold_name,seed,coefficient)]=expected
                branch_cfg=None
                for epoch in DENSE:
                    saved=torch.load(base/'checkpoints'/f'epoch_{epoch:03d}.pt',map_location='cpu',weights_only=True)
                    current=saved['config']; assert saved['epoch']==epoch and saved['primitive_names']==joint.PRIMITIVES
                    assert current['physics_weight']==coefficient and current['reconstruction_weight']==2. and current['moment_weight']==5.
                    assert current['pretrain_epochs']==20 and current['epochs']==80 and current['n_classes']==len(quotas)
                    np.testing.assert_array_equal(current['gan_class_probabilities'],quotas/quotas.sum())
                    assert current['pm_maximum']==train.PM25.max() and current['pm_minimum']==prep['full_minimum'][0]
                    assert current['pm_span']==prep['full_span'][0]
                    expected_cfg=dict(protocol['generator_base_config'],n_classes=len(quotas),
                        pm_minimum=prep['full_minimum'][0],pm_span=prep['full_span'][0],
                        pm_maximum=float(train.PM25.max()),physics_weight=coefficient,
                        reconstruction_weight=2.,gan_class_probabilities=(quotas/quotas.sum()).tolist())
                    assert current==expected_cfg, (fold_name,seed,coefficient,epoch,'frozen config mismatch')
                    np.testing.assert_array_equal(saved['mapping']['full_minimum'].numpy(),np.asarray(prep['full_minimum'],dtype=np.float32))
                    np.testing.assert_array_equal(saved['mapping']['full_span'].numpy(),np.asarray(prep['full_span'],dtype=np.float32))
                    assert saved['mapping']['pm_upper'].item()<=train.PM25.max()
                    assert all(torch.isfinite(v).all().item() for v in saved['generator'].values())
                    if branch_cfg is None: branch_cfg=current
                    else: assert current==branch_cfg
                configs[(fold_name,seed,coefficient)]=branch_cfg
                audit_rows.append(dict(fold=fold_name,seed=seed,physics_weight=coefficient,
                    sparse_selected_epoch=expected['sparse_selected'],dense_selected_epoch=expected['dense_selected'],
                    sparse_A_qualified=sum(r['qualified'] for r in a if r['epoch'] in SPARSE),
                    dense_A_qualified=sum(r['qualified'] for r in a),dense_B_qualified=sum(r['qualified'] for r in b),
                    frozen_config_and_choice_passed=True))
            c0=dict(configs[(fold_name,seed,0.)]); c2=dict(configs[(fold_name,seed,.2)])
            assert c0.pop('physics_weight')==0. and c2.pop('physics_weight')==.2 and c0==c2
            assert probe_meta[0.]==probe_meta[.2]
            assert logs[0.].iloc[:20].equals(logs[.2].iloc[:20]), (fold_name,seed,'warmup differed')
            paired.append(dict(fold=fold_name,seed=seed,configs_only_differ_in_physics_weight=True,
                identical_probe_inventories=True,first20_warmup_logs_identical=True))
    for row in quality.to_dict('records'):
        train,val,prep,quotas,inventory,centers=cohort[row['fold']]
        base=branch_path(out,row); dest=base/row['checkpoint_strategy']
        epoch=choices[(row['fold'],int(row['seed']),row['physics_weight'])][row['checkpoint_strategy']]
        actual_epoch=None if pd.isna(row['checkpoint_epoch']) else int(row['checkpoint_epoch'])
        assert actual_epoch==epoch
        applicable=metrics[(metrics.fold==row['fold'])&(metrics.seed==row['seed'])&(metrics.physics_weight==row['physics_weight'])
                           &(metrics.checkpoint_strategy==row['checkpoint_strategy'])]
        if epoch is None:
            assert not flag(row['selected_checkpoint_available']) and row['n_generated']==0
            assert (dest/'selection_failure.json').exists() and len(applicable)==0
            continue
        assert flag(row['selected_checkpoint_available'])
        frame=pd.read_csv(dest/'synthetic.csv',float_precision='round_trip')
        frame[joint.FULL_NAMES]=frame[joint.FULL_NAMES].astype(np.float32)
        completion=pd.read_csv(dest/'quota_completion.csv')
        got=frame.requested_cluster.value_counts().reindex(range(len(quotas)),fill_value=0).to_numpy()
        assert not completion.cluster.duplicated().any()
        np.testing.assert_array_equal(completion.cluster.to_numpy(int),np.flatnonzero(quotas))
        np.testing.assert_array_equal(completion.requested.to_numpy(int),quotas[completion.cluster.to_numpy(int)])
        logged=np.zeros(len(quotas),dtype=int); logged[completion.cluster.to_numpy(int)]=completion.accepted.to_numpy(int)
        np.testing.assert_array_equal(got,logged); assert np.all(got<=quotas)
        assert np.all(completion.attempted>=completion.accepted)
        np.testing.assert_array_equal(inventory.cluster.loc[frame.context_id.to_numpy(int)].to_numpy(),frame.requested_cluster.to_numpy())
        if len(frame):
            assigned=ex.classify_generated(frame,prep['selection']['selected'],centers,prep['clustering'])
            np.testing.assert_array_equal(assigned,frame.assigned_cluster.to_numpy())
        actual=physical_checks(frame,train,quotas)
        for key,value in actual.items():
            quality_differences.append(equivalent(value,row[key]))
        if len(frame):
            assert actual['peak_exceedance_rate']==0 and actual['domain_passed']
        eligible=actual['quota_complete'] and actual.get('finite',False)
        assert len(applicable)==(3 if eligible else 0)
        if eligible:
            assert set(applicable.kind)=={'rf','hgb','svr'}
            assert all(flag(v)==actual['passed'] for v in applicable.physics_passed)
    for row in metrics.to_dict('records'):
        train,val,prep,quotas,inventory,centers=cohort[row['fold']]
        dest=branch_path(out,row)/row['checkpoint_strategy']
        predicted=pd.read_csv(dest/f"predictions_{row['kind']}.csv",parse_dates=['date'],float_precision='round_trip')
        np.testing.assert_array_equal(predicted.date.to_numpy(),val.date.to_numpy())
        np.testing.assert_array_equal(predicted.observed_pm25.to_numpy(),val.PM25.to_numpy())
        actual=full_metrics(val.PM25.to_numpy(),predicted.predicted_pm25.to_numpy())
        for key,value in actual.items(): metric_differences.append(equivalent(value,row[key]))
        baseline=ref[(ref.fold==row['fold'])&(ref.seed==row['seed'])&(ref.kind==row['kind'])&(ref.role=='no_augmentation')].iloc[0].to_dict()
        equivalent(opt.validation_score(actual,baseline),row['score'])
        assert opt.passes_guard(actual,baseline)==flag(row['prediction_guard'])
        payload=joblib.load(dest/f"predictor_{row['kind']}.joblib")
        assert payload['predictors']==joint.PREDICTORS and payload['task']=='same_day'
        model=payload['model']; expected_model=opt.make_model(opt.model_grid(row['kind'],'same_day')[0],int(row['seed']))
        assert type(model) is type(expected_model) and model.n_features_in_==len(joint.PREDICTORS)
        if row['kind']=='svr':
            assert model.named_steps['svr'].get_params()==expected_model.named_steps['svr'].get_params()
            assert model.named_steps['standardscaler'].get_params()==expected_model.named_steps['standardscaler'].get_params()
            synthetic=pd.read_csv(dest/'synthetic.csv',float_precision='round_trip')
            synthetic[joint.FULL_NAMES]=synthetic[joint.FULL_NAMES].astype(np.float32)
            combined=np.concatenate([train.iloc[inventory.index][joint.PREDICTORS].to_numpy(float),
                                     synthetic[joint.PREDICTORS].to_numpy(float)])
            scaler=model.named_steps['standardscaler']
            assert scaler.n_samples_seen_==len(combined)
            np.testing.assert_allclose(scaler.mean_,combined.mean(0),rtol=1e-12,atol=1e-8)
            standardized=scaler.transform(combined)
            np.testing.assert_allclose(model.named_steps['svr']._gamma,
                1./(standardized.shape[1]*standardized.var()),rtol=1e-12,atol=1e-15)
        else:
            assert model.get_params()==expected_model.get_params()
        prediction=model.predict(val[joint.PREDICTORS].to_numpy(float))
        difference=float(np.max(np.abs(prediction-predicted.predicted_pm25.to_numpy())))
        assert difference<1e-10; model_differences.append(difference)
        if flag(row['fit_reused']):
            other=branch_path(out,row)/row['fit_reused_from_strategy']
            assert sha(dest/f"predictor_{row['kind']}.joblib")==sha(other/f"predictor_{row['kind']}.joblib")
            assert sha(dest/f"predictions_{row['kind']}.csv")==sha(other/f"predictions_{row['kind']}.csv")
    # Reused metrics are references, not newly independent fits; recompute each
    # original saved prediction as well as checking the copied reference table.
    reference_metric_differences=[]
    for table,oldroot,is_inverse in [(ref,refroot,False),(inverse,previous,True)]:
        for row in table.to_dict('records'):
            train,val,prep,quotas,inventory,centers=cohort[row['fold']]
            if is_inverse:
                path=oldroot/f"fold_{row['fold']}"/f"seed_{int(row['seed'])}"/'patent_inverse'/'recon_2'/row['checkpoint_strategy']/f"predictions_covariance_gan_{row['kind']}.csv"
            else:
                path=oldroot/f"fold_{row['fold']}"/f"seed_{int(row['seed'])}"/row['policy']/row['role']/f"weight_{row['synthetic_weight']:g}"/f"predictions_{row['kind']}.csv"
            predicted=pd.read_csv(path,parse_dates=['date'],float_precision='round_trip')
            np.testing.assert_array_equal(predicted.date.to_numpy(),val.date.to_numpy())
            np.testing.assert_array_equal(predicted.observed_pm25.to_numpy(),val.PM25.to_numpy())
            actual=full_metrics(val.PM25.to_numpy(),predicted.predicted_pm25.to_numpy())
            for key,value in actual.items(): reference_metric_differences.append(equivalent(value,row[key]))
    pd.DataFrame(audit_rows).to_csv(out/'independent_checkpoint_choice_audit.csv',index=False)
    pd.DataFrame(paired).to_csv(out/'paired_loss_configuration_and_warmup_audit.csv',index=False)
    maximum=lambda values: max(values,default=0.)
    result=dict(completed=True,new_gans=18,generator_sets=len(quality),prediction_rows=len(metrics),
        actual_new_prediction_fits=fits,prediction_copies=len(metrics)-fits,
        models_reloaded=len(model_differences),reference_prediction_rows=len(ref)+len(inverse),
        maximum_metric_recalculation_difference=maximum(metric_differences),
        maximum_model_prediction_difference=maximum(model_differences),
        maximum_physical_gate_recalculation_difference=maximum(quality_differences),
        maximum_reference_metric_recalculation_difference=maximum(reference_metric_differences),
        paired_loss_configs_only_differ_in_physics_weight=True,all9_paired_first20_warmups_identical=True,
        all18_A_only_selection_choices_verified=True,probe_B_does_not_reselect=True,
        quota_context_and_train_only_cohorts_verified=True,code_snapshots_hash_verified=True,
        original_excel_unchanged=True,original_xlsx_sha256=sha(BOOK),source_csv_sha256=sha(source),
        no_model_fitting=True,no_test_evaluation=True,
        probe_scope='Stored A/B numerical scores and gates checked; training probe outputs were not independently regenerated')
    ex.dump_json(out/'capped_recon2_physics_integrity_audit.json',result)
    print(f"Verified {len(quality)} generator sets, {len(metrics)} saved models and {len(ref)+len(inverse)} reference predictions; max model difference {maximum(model_differences):.3g}.",flush=True)


if __name__=='__main__':
    main()
