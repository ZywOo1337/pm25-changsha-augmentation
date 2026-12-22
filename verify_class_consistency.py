"""Independent audit of the frozen AP-class / within-class-moment experiment.

This program reloads saved artifacts only. It does not fit a model, select a new
checkpoint, change a loss, or evaluate the previously exposed test dates.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

# Initialize sklearn before torch on this Windows runtime.
import run_experiment as ex
import full_environment_gan as joint
import optimize_experiment as opt
import verify_capped_recon2_physics as prior
from optimization_utils import allocate_with_caps
import numpy as np
import pandas as pd
import joblib
import torch

ROOT = Path(__file__).resolve().parent
DENSE = [25, 30, 35, 40, 60, 80, 100]
PROFILES = ['class_only', 'class_and_moments']
OLD = ROOT/'outputs'/'capped_recon2_physics_20261013'
REFERENCES = ROOT/'outputs'/'full_environment_gan_20261013'
BOOK = Path('E:/Wechatfiles/xwechat_files/LOCAL_USER/msg/file/2026-10/cities_长株潭_长沙_ctgan_imputed_anomaly.xlsx')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def branch_path(out, row):
    return out/f"fold_{row['fold']}"/f"seed_{int(row['seed'])}"/row['profile']


def similarities(frame, selected, centers, cluster):
    """Independent NumPy implementation of the Gaussian-PM × cosine rule."""
    env = (frame[selected].to_numpy(dtype=np.float64)-np.asarray(cluster['feature_minimum']))/np.asarray(cluster['feature_span'])
    center_env = (centers[selected].to_numpy(dtype=np.float64)-np.asarray(cluster['feature_minimum']))/np.asarray(cluster['feature_span'])
    env /= np.maximum(np.linalg.norm(env, axis=1, keepdims=True), 1e-8)
    center_env /= np.maximum(np.linalg.norm(center_env, axis=1, keepdims=True), 1e-8)
    pm_distance = (frame.PM25.to_numpy(dtype=np.float64)[:,None]-centers.PM25.to_numpy(dtype=np.float64))/cluster['sigma_y']
    return np.exp(-.5*np.square(pm_distance))*(env@center_env.T)


def expected_calibration(train, inventory, prep, centers, quotas):
    """Recompute all training-only calibration inputs without trainer helpers."""
    endpoint = inventory.index.to_numpy(dtype=int)
    real = train.iloc[endpoint]
    labels = inventory.cluster.to_numpy(dtype=int)
    selected = prep['selection']['selected']
    scores = similarities(real, selected, centers, prep['clustering'])
    target = scores[np.arange(len(scores)), labels]
    other = scores.copy(); other[np.arange(len(scores)), labels] = -np.inf
    gaps = target-other.max(axis=1)
    assert np.all(gaps > 0) and np.array_equal(scores.argmax(axis=1), labels)
    center_scores = similarities(centers, selected, centers, prep['clustering'])
    center_other = center_scores.copy(); np.fill_diagonal(center_other, -np.inf)
    center_gaps = np.maximum(np.diag(center_scores)-center_other.max(axis=1), 0.)
    cap = .5*float(np.quantile(gaps[gaps>0], .1))
    margins = np.minimum(cap, .25*center_gaps)
    normalized = ((real[joint.FULL_NAMES].to_numpy(dtype=np.float64)-np.asarray(prep['full_minimum']))/np.asarray(prep['full_span'])).astype(np.float32).astype(np.float64)
    counts = np.bincount(labels, minlength=len(quotas))
    means = np.stack([normalized[labels==c].mean(axis=0) for c in range(len(quotas))])
    variances = np.stack([normalized[labels==c].var(axis=0, ddof=0) for c in range(len(quotas))])
    standard_deviations = np.sqrt(variances)
    global_std = normalized.std(axis=0, ddof=0)
    return dict(margin_cap=cap, adaptive_margins=margins, center_achievable_gaps=center_gaps,
        real_margin_gaps=gaps, real_counts=counts, class_means=means,
        class_variances=variances, class_standard_deviations=standard_deviations,
        global_real_standard_deviations=global_std, mean_scale=np.maximum(global_std, 1e-5),
        std_scale=np.maximum(standard_deviations, np.maximum(.1*global_std, 1e-5)),
        eligible_classes=(counts>=10)&(quotas>0), normalized=normalized, labels=labels)


def verify_probe(base, inventory, quotas):
    """Verify stored probe scores, gates and A-only choice independently."""
    a = opt.read_json(base/'probe_A_scores.json')
    b = opt.read_json(base/'probe_B_audit.json')
    assert [r['epoch'] for r in a] == DENSE
    assert [r['epoch'] for r in b] == DENSE
    metadata = {}
    for bank, records in [('A',a), ('B',b)]:
        meta = opt.read_json(base/f'probe_inventory_{bank}.json')
        metadata[bank] = meta
        assert meta['bank'] == bank and meta['histories_participate_in_training']
        assert meta['selection_score_reconstruction_weight']==1.
        assert meta['selection_score_moment_weight']==5.
        ids = np.asarray(meta['endpoint_ids'], dtype=int)
        labels = np.asarray(meta['labels'], dtype=int)
        np.testing.assert_array_equal(inventory.cluster.loc[ids].to_numpy(), labels)
        assert ids.max()==meta['maximum_endpoint_id'] and ids.max()<=inventory.index.max()
        assert meta['active_classes']==np.flatnonzero(quotas).tolist()
        for record in records:
            assert record['bank']==bank
            if record.get('score') is None:
                assert not record['qualified']; continue
            assert abs(record['score']-(record['reconstruction']+5.*record['moments']))<1e-6
            qualified = bool(record['finite'] and record['covered_active_classes']==record['n_active_classes']
                and record['minimum_class_matching_fraction']>0 and record['domain_passed']
                and record['peak_exceedance_rate']==0 and np.isfinite(record['score'])
                and record['corr_pm_di'] is not None and record['corr_pm_di']<=0
                and record['corr_pm_ri_proxy'] is not None and record['corr_pm_ri_proxy']>=0)
            assert record['qualified']==qualified
    expected = dict(final=100, training_selected=prior.checkpoint_choice(a,DENSE))
    choice = opt.read_json(base/'checkpoint_choice.json')
    assert choice['selected_epoch']==expected['training_selected']
    assert choice['selection_uses_bank']=='A' and choice['audit_bank_B_does_not_reselect']
    return expected, metadata


def check_saved_prediction(row, path, train, val, inventory, metrics_diffs,
                           model_diffs=None, synthetic=None):
    predicted = pd.read_csv(path, parse_dates=['date'], float_precision='round_trip')
    np.testing.assert_array_equal(predicted.date.to_numpy(), val.date.to_numpy())
    np.testing.assert_array_equal(predicted.observed_pm25.to_numpy(), val.PM25.to_numpy())
    actual = prior.full_metrics(val.PM25.to_numpy(), predicted.predicted_pm25.to_numpy())
    for key, value in actual.items():
        metrics_diffs.append(prior.equivalent(value, row[key]))
    if model_diffs is None:
        return actual
    payload = joblib.load(path.with_name(f"predictor_{row['kind']}.joblib"))
    assert payload['predictors']==joint.PREDICTORS and payload['task']=='same_day'
    model = payload['model']
    expected = opt.make_model(opt.model_grid(row['kind'],'same_day')[0], int(row['seed']))
    assert type(model) is type(expected) and model.n_features_in_==len(joint.PREDICTORS)
    if row['kind']=='svr':
        assert model.named_steps['svr'].get_params()==expected.named_steps['svr'].get_params()
        assert model.named_steps['standardscaler'].get_params()==expected.named_steps['standardscaler'].get_params()
        combined = np.concatenate([train.iloc[inventory.index][joint.PREDICTORS].to_numpy(float),
                                   synthetic[joint.PREDICTORS].to_numpy(float)])
        scaler = model.named_steps['standardscaler']
        assert scaler.n_samples_seen_==len(combined)
        np.testing.assert_allclose(scaler.mean_, combined.mean(axis=0), rtol=1e-12, atol=1e-8)
        standardized = scaler.transform(combined)
        np.testing.assert_allclose(model.named_steps['svr']._gamma,
            1./(standardized.shape[1]*standardized.var()), rtol=1e-12, atol=1e-15)
        svr=model.named_steps['svr']
        sample_weights=np.concatenate([np.ones(len(inventory)),np.full(len(synthetic),.25)])
        assert svr.support_.max()<len(combined)
        assert np.all(np.abs(svr.dual_coef_.ravel())<=svr.C*sample_weights[svr.support_]+1e-8)
    else:
        assert model.get_params()==expected.get_params()
    difference = float(np.max(np.abs(model.predict(val[joint.PREDICTORS].to_numpy(float))-predicted.predicted_pm25.to_numpy())))
    assert difference<1e-10
    model_diffs.append(difference)
    return actual


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT/'outputs'/'class_consistency_20261013')
    args = parser.parse_args(); out = args.output.resolve()
    if not (out/'class_consistency_complete.json').exists():
        raise RuntimeError('Complete the frozen experiment before its final audit.')
    protocol = opt.read_json(out/'protocol_before_training.json')['protocol']
    complete = opt.read_json(out/'class_consistency_complete.json')
    source = ROOT/'data'/'supplied_data.csv'
    assert sha(source)==protocol['source_csv_sha256']==complete['source_csv_sha256']
    assert sha(BOOK)==protocol['original_xlsx_sha256']
    assert protocol['no_test_evaluation'] and complete['test_evaluations']==0
    assert protocol['no_validation_used_for_calibration_or_selection'] and protocol['no_hyperparameter_search']
    assert protocol['checkpoint_candidates']==DENSE
    assert protocol['profiles']=={
        'class_only':dict(class_consistency_weight=100.,within_class_weight=0.),
        'class_and_moments':dict(class_consistency_weight=100.,within_class_weight=.1)}
    assert protocol['physics_weight']==.2 and protocol['original_global_moment_weight']==5.
    assert protocol['within_real_variance_ddof']==0 and protocol['within_fake_variance_ddof']==1
    assert protocol['within_min_real_count']==10 and protocol['within_min_batch_count']==4
    assert protocol['ratio']==.05 and protocol['synthetic_weight']==.25
    design = ROOT/'outputs'/'class_consistency_design_20261013'
    assert sha(design/'class_design_audit.json')==protocol['design_audit_sha256']
    for relative, expected in opt.read_json(design/'source_reference_hashes.json').items():
        assert sha(ROOT/relative)==expected, ('feasibility input hash',relative)
    assert (design/'RI_class_moment_feasibility.csv').exists()
    for filename, expected in opt.read_json(out/'code_sha256.json').items():
        assert sha(out/'code_snapshot'/filename)==expected, filename
    data = pd.read_csv(source, float_precision='round_trip')
    data['date'] = pd.to_datetime(data.Date.astype(str), format='%Y%m%d')
    data = ex.engineer(data[data.date<=pd.Timestamp('2023-08-31')].sort_values('date').reset_index(drop=True))
    metrics = pd.read_csv(out/'validation_metrics.csv', float_precision='round_trip')
    quality = pd.read_csv(out/'accepted_quality.csv', float_precision='round_trip')
    reference = pd.read_csv(out/'reference_metrics.csv', float_precision='round_trip')
    gan_reference = pd.read_csv(out/'reference_gan_metrics.csv', float_precision='round_trip')
    gan_quality = pd.read_csv(out/'reference_gan_quality.csv', float_precision='round_trip')
    incumbent = pd.read_csv(out/'incumbent_inverse_R2_context.csv', float_precision='round_trip')
    assert not metrics.duplicated(['fold','seed','profile','checkpoint_strategy','kind']).any()
    assert not quality.duplicated(['fold','seed','profile','checkpoint_strategy']).any()
    assert len(quality)==36==complete['generation_sets']
    assert len(metrics)==complete['prediction_rows']
    assert len(reference)==54 and len(gan_reference)==51 and len(gan_quality)==18 and len(incumbent)==54
    fits = sum(not prior.flag(value) for value in metrics.fit_reused)
    assert fits==complete['new_prediction_fits']
    assert len(metrics)-fits==complete['prediction_copies']
    assert complete['new_gans']==18 and protocol['n_new_gans']==18
    metric_diffs=[]; model_diffs=[]; quality_diffs=[]; reference_diffs=[]
    choice_audit=[]; calibration_audit=[]; warm_audit=[]; feasibility_audit=[]
    cohorts={}; choices={}; configs={}
    torch.set_num_threads(4)
    for name, (train_end, val_end) in protocol['folds'].items():
        folder = out/f'fold_{name}'
        prep = opt.read_json(folder/'fold_preprocessing.json')
        old_prep = opt.read_json(OLD/f'fold_{name}'/'fold_preprocessing.json')
        train = data[data.date<=pd.Timestamp(train_end)].reset_index(drop=True)
        val = data[(data.date>pd.Timestamp(train_end))&(data.date<=pd.Timestamp(val_end))].reset_index(drop=True)
        assert len(train)==prep['n_train'] and len(val)==prep['n_validation']
        assert prep['clustering']['B']>=.6 and not prep['clustering']['expansion_triggered']
        for key in ['train_end','validation_end','n_train','n_eligible','n_validation','full_minimum','full_span','selection','clustering','primitives','predictors']:
            assert prep[key]==old_prep[key], (name,key)
        assert prep['predictors']==joint.PREDICTORS and prep['primitives']==joint.PRIMITIVES
        for filename in ['eligible_training_clusters.csv','cluster_centers.csv']:
            assert sha(folder/filename)==sha(OLD/f'fold_{name}'/filename), (name,filename)
        inventory = pd.read_csv(folder/'eligible_training_clusters.csv', parse_dates=['date']).set_index('endpoint_id')
        np.testing.assert_array_equal(inventory.index.to_numpy(), np.arange(protocol['generator_base_config']['window'],len(train)))
        np.testing.assert_array_equal(inventory.date.to_numpy(), train.iloc[inventory.index].date.to_numpy())
        quota_info = opt.read_json(folder/'quota_capped_inverse.json')
        quotas = np.asarray(quota_info['quotas'], dtype=int)
        counts = np.asarray(quota_info['ap_counts'], dtype=int)
        assert quotas.sum()==round(len(inventory)*.05)==quota_info['total']
        assert counts.sum()==len(train) and np.all(quotas<=3*counts)
        np.testing.assert_array_equal(allocate_with_caps(counts,int(quotas.sum()),exponent=1.,cap_multiplier=3.),quotas)
        np.testing.assert_array_equal(np.bincount(inventory.cluster.to_numpy()),quota_info['eligible_counts'])
        np.testing.assert_array_equal(quotas,opt.read_json(OLD/f'fold_{name}'/'quota_capped_inverse.json')['quotas'])
        centers = pd.read_csv(folder/'cluster_centers.csv', float_precision='round_trip')
        calibration = expected_calibration(train, inventory, prep, centers, quotas)
        recorded = opt.read_json(folder/'class_consistency_calibration.json')
        assert abs(recorded['margin_cap']-calibration['margin_cap'])<1e-12
        assert abs(protocol['margin_caps'][name]-calibration['margin_cap'])<1e-12
        np.testing.assert_array_equal(np.asarray(recorded['adaptive_margins']),calibration['adaptive_margins'].astype(np.float32).astype(float))
        np.testing.assert_array_equal(recorded['real_counts'],calibration['real_counts'])
        assert recorded['eligible_moment_classes']==np.flatnonzero(calibration['real_counts']>=10).tolist()
        assert recorded['min_real_count']==10 and recorded['min_batch_count']==4
        assert recorded['all_real_endpoints_match_AP_request'] and not recorded['original_trigger']
        calibration_audit.append(dict(fold=name,margin_cap=calibration['margin_cap'],
            minimum_real_requested_margin=float(calibration['real_margin_gaps'].min()),
            all_eligible_AP_labels_match=True,n_within_eligible_classes=int(calibration['eligible_classes'].sum()),
            real_counts_and_train_only_margin_verified=True))
        # Independently recompute the diagnostic bound, including ALL classes.
        real_rows = train.iloc[inventory.index]; labels = inventory.cluster.to_numpy(int)
        raw_means = np.stack([real_rows.loc[labels==c,['PM25','RI_proxy']].mean().to_numpy() for c in range(len(quotas))])
        raw_stds = np.stack([real_rows.loc[labels==c,['PM25','RI_proxy']].std(ddof=0).to_numpy() for c in range(len(quotas))])
        p = quotas/quotas.sum(); total_means = p@raw_means
        between = float(np.sum(p*(raw_means[:,0]-total_means[0])*(raw_means[:,1]-total_means[1])))
        maximum_within = float(np.sum(p*raw_stds[:,0]*raw_stds[:,1]))
        feasibility = pd.read_csv(design/'RI_class_moment_feasibility.csv',float_precision='round_trip')
        evidence = feasibility[feasibility.fold==name].iloc[0]
        prior.equivalent(between,evidence.between_class_pm_ri_covariance)
        prior.equivalent(maximum_within,evidence.maximum_within_class_pm_ri_covariance)
        prior.equivalent(between+maximum_within,evidence.maximum_total_covariance_if_all_class_means_stds_exact)
        feasibility_audit.append(dict(fold=name,upper_covariance=between+maximum_within,full_class_exact_moment_feasible_bound=bool(between+maximum_within>=0)))
        cohorts[name] = (train,val,prep,quotas,inventory,centers)
        for seed in protocol['seeds']:
            old_base = OLD/f'fold_{name}'/f'seed_{seed}'/'capped_inverse'/'recon_2'/'physics_0.2'
            old_logs = pd.read_csv(old_base/'training_losses.csv',float_precision='round_trip')
            old_meta = {bank:opt.read_json(old_base/f'probe_inventory_{bank}.json') for bank in ['A','B']}
            old_cfg=torch.load(old_base/'checkpoints'/'epoch_100.pt',map_location='cpu',weights_only=True)['config']
            for profile in PROFILES:
                base = folder/f'seed_{seed}'/profile
                state = opt.read_json(base/'training_complete.json')
                assert state['completed'] and state['seed']==seed and state['epochs']==100
                assert state['checkpoint_candidates']==DENSE
                logs = pd.read_csv(base/'training_losses.csv',float_precision='round_trip')
                np.testing.assert_array_equal(logs.epoch.to_numpy(),np.arange(1,101))
                assert logs.phase.tolist()==['pretrain']*20+['adversarial']*80
                assert np.isfinite(logs.drop(columns='phase').to_numpy()).all()
                assert logs.peak.max()==0
                added_columns=['class_consistency','within_class_moments','within_class_mean','within_class_std','within_represented_classes']
                assert (logs.loc[:19,added_columns].to_numpy()==0).all()
                if profile=='class_only':
                    assert (logs[['within_class_moments','within_class_mean','within_class_std','within_represented_classes']].to_numpy()==0).all()
                np.testing.assert_allclose(logs.within_class_moments.to_numpy(),
                    logs.within_class_mean.to_numpy()+logs.within_class_std.to_numpy(),rtol=2e-7,atol=2e-7)
                assert np.all(logs.class_consistency>=0) and np.all(logs.within_class_moments>=0)
                objective=(logs.adversarial+2.*logs.reconstruction+5.*logs.moments+
                    .2*(logs.peak+logs.diffusion+logs.chemistry)+100.*logs.class_consistency+
                    protocol['profiles'][profile]['within_class_weight']*logs.within_class_moments)
                np.testing.assert_allclose(logs.generator_total.iloc[20:].to_numpy(),objective.iloc[20:].to_numpy(),rtol=2e-7,atol=2e-6)
                numeric = [c for c in old_logs.columns if c not in ['epoch','phase']]
                warm_difference=float(np.max(np.abs(logs.loc[:19,numeric].to_numpy()-old_logs.loc[:19,numeric].to_numpy())))
                assert warm_difference==0, (name,seed,profile,'warmup changed')
                warm_audit.append(dict(fold=name,seed=seed,profile=profile,maximum_first20_warmup_difference=warm_difference,prior_reference=str(old_base)))
                selected, metadata = verify_probe(base,inventory,quotas)
                assert metadata==old_meta, (name,seed,profile,'probe inventory changed')
                choices[(name,seed,profile)] = selected
                expected_cfg = dict(protocol['generator_base_config'],n_classes=len(quotas),
                    pm_minimum=prep['full_minimum'][0],pm_span=prep['full_span'][0],pm_maximum=float(train.PM25.max()),
                    **protocol['profiles'][profile],class_margin_cap=protocol['margin_caps'][name],
                    gan_class_probabilities=(quotas/quotas.sum()).tolist())
                for cfg_key,cfg_value in old_cfg.items():
                    if cfg_key!='profile':
                        assert expected_cfg[cfg_key]==cfg_value, (name,seed,profile,'prior base cfg changed',cfg_key)
                targets=opt.read_json(base/'class_loss_targets.json')
                assert targets['class_margin_cap']==calibration['margin_cap']
                assert targets['weights']==dict(class_consistency=100.,within_class=protocol['profiles'][profile]['within_class_weight'])
                np.testing.assert_array_equal(targets['class_margins'],calibration['adaptive_margins'].astype(np.float32).astype(float))
                np.testing.assert_array_equal(targets['center_separation'],calibration['center_achievable_gaps'].astype(np.float32).astype(float))
                np.testing.assert_array_equal(targets['real_counts'],calibration['real_counts'])
                np.testing.assert_array_equal(targets['eligible_within_classes'],calibration['eligible_classes'])
                for field,expected_field in [('class_means','class_means'),('class_population_variances','class_variances'),('mean_scale','mean_scale'),('std_scale','std_scale')]:
                    np.testing.assert_array_equal(targets[field],calibration[expected_field].astype(np.float32).astype(float))
                np.testing.assert_array_equal(targets['quotas'],quotas)
                assert targets['checkpoint_score_unchanged']
                for epoch in DENSE:
                    saved = torch.load(base/'checkpoints'/f'epoch_{epoch:03d}.pt',map_location='cpu',weights_only=True)
                    assert saved['epoch']==epoch and saved['primitive_names']==joint.PRIMITIVES
                    assert saved['config']==expected_cfg, (name,seed,profile,epoch,'frozen cfg')
                    np.testing.assert_array_equal(saved['mapping']['full_minimum'].numpy(),np.asarray(prep['full_minimum'],dtype=np.float32))
                    np.testing.assert_array_equal(saved['mapping']['full_span'].numpy(),np.asarray(prep['full_span'],dtype=np.float32))
                    assert saved['mapping']['pm_upper'].item()<=train.PM25.max()
                    assert all(torch.isfinite(v).all().item() for v in saved['generator'].values())
                    ap=saved['class_objective_targets']; within=saved['within_objective_targets']
                    np.testing.assert_array_equal(ap['class_margins'].numpy(),calibration['adaptive_margins'].astype(np.float32))
                    np.testing.assert_array_equal(ap['center_separation'].numpy(),calibration['center_achievable_gaps'].astype(np.float32))
                    np.testing.assert_array_equal(ap['feature_minimum'].numpy(),np.asarray(prep['clustering']['feature_minimum'],dtype=np.float32))
                    np.testing.assert_array_equal(ap['feature_span'].numpy(),np.asarray(prep['clustering']['feature_span'],dtype=np.float32))
                    for field in ['class_means','class_variances','class_standard_deviations','global_real_standard_deviations','mean_scale','std_scale']:
                        np.testing.assert_array_equal(within[field].numpy(),calibration[field].astype(np.float32))
                    np.testing.assert_array_equal(within['real_counts'].numpy(),calibration['real_counts'])
                    np.testing.assert_array_equal(within['eligible_classes'].numpy(),calibration['eligible_classes'])
                    np.testing.assert_array_equal(within['quotas'].numpy(),quotas.astype(np.float32))
                    dimension_weights=np.full(len(joint.FULL_NAMES),.5/(len(joint.FULL_NAMES)-1));dimension_weights[0]=.5
                    np.testing.assert_array_equal(within['target_weights'].numpy(),dimension_weights.astype(np.float32))
                configs[(name,seed,profile)] = expected_cfg
                choice_audit.append(dict(fold=name,seed=seed,profile=profile,training_selected_epoch=selected['training_selected'],A_only_choice_verified=True,B_never_reselects=True))
            only = dict(configs[(name,seed,'class_only')]); both = dict(configs[(name,seed,'class_and_moments')])
            assert only.pop('within_class_weight')==0. and both.pop('within_class_weight')==.1 and only==both
    for row in quality.to_dict('records'):
        train,val,prep,quotas,inventory,centers = cohorts[row['fold']]
        base = branch_path(out,row); destination = base/row['checkpoint_strategy']
        epoch = choices[(row['fold'],int(row['seed']),row['profile'])][row['checkpoint_strategy']]
        actual_epoch = None if pd.isna(row['checkpoint_epoch']) else int(row['checkpoint_epoch'])
        assert actual_epoch==epoch
        assert row['physics_weight']==.2 and row['class_consistency_weight']==100.
        assert row['within_class_weight']==protocol['profiles'][row['profile']]['within_class_weight']
        applicable = metrics[(metrics.fold==row['fold'])&(metrics.seed==row['seed'])&(metrics.profile==row['profile'])&(metrics.checkpoint_strategy==row['checkpoint_strategy'])]
        if epoch is None:
            assert not prior.flag(row['selected_checkpoint_available']) and row['n_generated']==0
            assert (destination/'selection_failure.json').exists() and len(applicable)==0
            continue
        assert prior.flag(row['selected_checkpoint_available'])
        frame = pd.read_csv(destination/'synthetic.csv',float_precision='round_trip')
        frame[joint.FULL_NAMES] = frame[joint.FULL_NAMES].astype(np.float32)
        completion = pd.read_csv(destination/'quota_completion.csv')
        got = frame.requested_cluster.value_counts().reindex(range(len(quotas)),fill_value=0).to_numpy()
        assert not completion.cluster.duplicated().any()
        np.testing.assert_array_equal(completion.cluster.to_numpy(int),np.flatnonzero(quotas))
        np.testing.assert_array_equal(completion.requested.to_numpy(int),quotas[completion.cluster.to_numpy(int)])
        logged = np.zeros(len(quotas),dtype=int); logged[completion.cluster.to_numpy(int)] = completion.accepted.to_numpy(int)
        np.testing.assert_array_equal(got,logged); assert np.all(got<=quotas)
        assert np.all(completion.attempted>=completion.accepted)
        np.testing.assert_array_equal(inventory.cluster.loc[frame.context_id.to_numpy(int)].to_numpy(),frame.requested_cluster.to_numpy())
        if len(frame):
            assigned = similarities(frame,prep['selection']['selected'],centers,prep['clustering']).argmax(axis=1)
            np.testing.assert_array_equal(assigned,frame.assigned_cluster.to_numpy())
        checked = prior.physical_checks(frame,train,quotas)
        for key,value in checked.items():
            quality_diffs.append(prior.equivalent(value,row[key]))
        if len(frame):
            assert checked['peak_exceedance_rate']==0 and checked['domain_passed']
        eligible = checked['quota_complete'] and checked.get('finite',False)
        assert len(applicable)==(3 if eligible else 0)
        if eligible:
            assert set(applicable.kind)=={'rf','hgb','svr'}
            assert all(prior.flag(v)==checked['passed'] for v in applicable.physics_passed)
    for row in metrics.to_dict('records'):
        train,val,prep,quotas,inventory,centers = cohorts[row['fold']]
        destination = branch_path(out,row)/row['checkpoint_strategy']
        synthetic = pd.read_csv(destination/'synthetic.csv',float_precision='round_trip')
        synthetic[joint.FULL_NAMES] = synthetic[joint.FULL_NAMES].astype(np.float32)
        result = check_saved_prediction(row,destination/f"predictions_{row['kind']}.csv",train,val,inventory,metric_diffs,model_diffs,synthetic)
        baseline = reference[(reference.fold==row['fold'])&(reference.seed==row['seed'])&(reference.kind==row['kind'])&(reference.role=='no_augmentation')].iloc[0].to_dict()
        prior.equivalent(opt.validation_score(result,baseline),row['score'])
        assert opt.passes_guard(result,baseline)==prior.flag(row['prediction_guard'])
        if prior.flag(row['fit_reused']):
            first = branch_path(out,row)/row['fit_reused_from_strategy']
            assert sha(destination/f"predictor_{row['kind']}.joblib")==sha(first/f"predictor_{row['kind']}.joblib")
            assert sha(destination/f"predictions_{row['kind']}.csv")==sha(first/f"predictions_{row['kind']}.csv")
    # Recalculate references without treating reused fits as fresh observations.
    for row in gan_reference.to_dict('records'):
        train,val,prep,quotas,inventory,centers = cohorts[row['fold']]
        check_saved_prediction(row,Path(row['source_folder'])/f"predictions_{row['kind']}.csv",train,val,inventory,reference_diffs)
    for row in reference.to_dict('records'):
        train,val,prep,quotas,inventory,centers = cohorts[row['fold']]
        path = REFERENCES/f"fold_{row['fold']}"/f"seed_{int(row['seed'])}"/row['policy']/row['role']/f"weight_{row['synthetic_weight']:g}"/f"predictions_{row['kind']}.csv"
        check_saved_prediction(row,path,train,val,inventory,reference_diffs)
    for row in incumbent.to_dict('records'):
        train,val,prep,quotas,inventory,centers = cohorts[row['fold']]
        path = Path(row['source_batch'])/f"fold_{row['fold']}"/f"seed_{int(row['seed'])}"/'patent_inverse'/'recon_2'/row['checkpoint_strategy']/f"predictions_covariance_gan_{row['kind']}.csv"
        check_saved_prediction(row,path,train,val,inventory,reference_diffs)
    for row in gan_quality.to_dict('records'):
        train,val,prep,quotas,inventory,centers = cohorts[row['fold']]
        destination=Path(row['source_folder'])
        if pd.isna(row['checkpoint_epoch']):
            assert not prior.flag(row['selected_checkpoint_available']); continue
        frame=pd.read_csv(destination/'synthetic.csv',float_precision='round_trip')
        frame[joint.FULL_NAMES]=frame[joint.FULL_NAMES].astype(np.float32)
        for key,value in prior.physical_checks(frame,train,quotas).items():
            quality_diffs.append(prior.equivalent(value,row[key]))
    pd.DataFrame(choice_audit).to_csv(out/'independent_checkpoint_choice_audit.csv',index=False)
    pd.DataFrame(calibration_audit).to_csv(out/'independent_class_calibration_audit.csv',index=False)
    pd.DataFrame(warm_audit).to_csv(out/'independent_prior_warmup_audit.csv',index=False)
    pd.DataFrame(feasibility_audit).to_csv(out/'independent_RI_feasibility_audit.csv',index=False)
    maximum=lambda values:max(values,default=0.)
    audit=dict(completed=True,new_gans=18,generator_sets=len(quality),baseline_generator_sets=len(gan_quality),
        prediction_rows=len(metrics),actual_new_prediction_fits=fits,prediction_copies=len(metrics)-fits,
        models_reloaded=len(model_diffs),reference_prediction_rows=len(gan_reference)+len(reference)+len(incumbent),
        maximum_metric_recalculation_difference=maximum(metric_diffs),maximum_model_prediction_difference=maximum(model_diffs),
        maximum_physical_gate_recalculation_difference=maximum(quality_diffs),maximum_reference_metric_recalculation_difference=maximum(reference_diffs),
        all18_A_only_selection_choices_verified=True,all18_first20_warmups_identical_to_prior=True,
        profiles_only_differ_in_added_within_class_weight=True,training_only_margin_and_AP_labels_verified=True,
        feasibility_full_class_Cauchy_bounds_verified=True,probe_B_does_not_reselect=True,
        quota_context_and_train_cohorts_verified=True,code_snapshot_hashes_verified=True,
        original_excel_unchanged=True,original_xlsx_sha256=sha(BOOK),source_csv_sha256=sha(source),
        no_model_fitting=True,no_test_evaluation=True,
        probe_scope='Stored A/B scores and gates checked; probe outputs were not independently regenerated')
    ex.dump_json(out/'class_consistency_integrity_audit.json',audit)
    print(f"Verified {len(quality)} new and {len(gan_quality)} prior generator sets; {len(metrics)} saved models and {len(gan_reference)+len(reference)+len(incumbent)} reference predictions; max model difference {maximum(model_diffs):.3g}.",flush=True)


if __name__=='__main__':
    main()

