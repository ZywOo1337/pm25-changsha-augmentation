"""Independent reconstruction of fixed tail/HGB ablations. Never fits models."""
from pathlib import Path
import hashlib
import json
import traceback

import run_experiment  # Initialize sklearn/OpenMP before deserializing models.
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
import audit_quantile_tail_optimization as a
import audit_tail_local_augmentation_20261015 as local_audit

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'outputs/tail_augmentation_hgb_20261015'
OLD = ROOT/'outputs/class_consistency_20261013/fold_main'
FEAS = ROOT/'diagnostics/tail_augmentation_feasibility_20261015'
HIGH = ROOT/'outputs/high_concentration_optimization_20261014/fold_main'
SEEDS = [42, 2026, 3407]
NAMES = a.NAMES
FULL = a.FULL
HISTORY = a.HISTORY
SOURCES = {}
CHECKS = []


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tracked(path):
    path = Path(path)
    SOURCES[str(path)] = sha(path)
    return path


def read(path):
    return json.loads(tracked(path).read_text(encoding='utf-8'))


def csv(path):
    return pd.read_csv(tracked(path), float_precision='round_trip')


def load(path):
    return joblib.load(tracked(path))


def same(values, expected, tol=1e-10):
    values, expected = np.asarray(values), np.asarray(expected)
    assert values.shape == expected.shape, (values.shape, expected.shape)
    if values.dtype.kind in 'OSUb' or expected.dtype.kind in 'OSUb':
        np.testing.assert_array_equal(values, expected)
        return 0.
    maximum = float(np.max(abs(values-expected))) if values.size else 0.
    assert maximum <= tol, (maximum, tol)
    return maximum


def arr_sha(values):
    values = np.ascontiguousarray(values)
    return hashlib.sha256(str(values.dtype).encode()+str(values.shape).encode()+values.tobytes()).hexdigest()


def weighted_physics(frame, weights):
    w = np.asarray(weights, float)
    assert len(w) == len(frame) and np.isfinite(w).all() and (w > 0).all()
    w = w/w.sum()
    y = frame.PM25.to_numpy(float)
    ym = np.sum(w*y)
    result = {}
    for name in ['DI', 'RI_proxy']:
        x = frame[name].to_numpy(float)
        xm = np.sum(w*x)
        cov = float(np.sum(w*(y-ym)*(x-xm)))
        den = np.sqrt(np.sum(w*(y-ym)**2)*np.sum(w*(x-xm)**2))
        result['cov_pm_'+name] = cov
        result['corr_pm_'+name] = float(cov/den) if den > 0 else None
    result['passed'] = bool(result['cov_pm_DI'] <= 0 and result['cov_pm_RI_proxy'] >= 0)
    return result


def check_numbers(expected, stored, tol=1e-10):
    maximum = 0.
    for key, value in expected.items():
        assert key in stored, key
        other = stored[key]
        if value is None:
            assert other is None or pd.isna(other), (key, value, other)
        elif isinstance(value, (bool, str)):
            assert value == other, (key, value, other)
        else:
            difference = abs(float(value)-float(other))
            assert difference <= tol*max(1., abs(float(value))), (key, value, other, difference)
            maximum = max(maximum, difference)
    return maximum


def metrics(y, p):
    result = a.independent_metrics(y, p)
    for tag, mask in [('all', np.ones(len(y), bool)), ('high', y > 75),
                      ('clean', y <= 75), ('gt115', y > 115), ('gt150', y > 150)]:
        error = p[mask]-y[mask]
        result['n_'+tag] = int(mask.sum())
        result['rmse_'+tag] = float(np.sqrt(np.mean(error**2))) if len(error) else None
        result['bias_'+tag] = float(error.mean()) if len(error) else None
        result['below_fraction_'+tag] = float((error < 0).mean()) if len(error) else None
    return result


def reconstruct(seed, data, inventory, prep, centers):
    folder = FEAS/'fold_main'/f'seed_{seed}'
    extra = csv(folder/'tail_accepted_diagnostic.csv')
    with np.load(tracked(folder/'windows.npz'), allow_pickle=False) as z:
        content = {name: z[name].copy() for name in z.files}
    keep = content['AP_accepted'].astype(bool)
    windows = content['primitive_windows'][keep]
    ids = extra.parent_anchor_id.to_numpy(int)
    neighbors = extra.parent_neighbor_id.to_numpy(int)
    lam = extra.mix_lambda.to_numpy(float)
    assert len(extra) == len(windows) == 61 and 'context_id' not in extra
    assert extra.history_source.eq('mixed_window').all()
    assert (abs(ids-neighbors) >= 8).all()
    assert data.date.iloc[np.r_[ids, neighbors]].le('2022-02-28').all()
    raw = data[a.PRIMITIVES].to_numpy(float)
    aw = np.stack([raw[i-7:i+1] for i in ids])
    bw = np.stack([raw[i-7:i+1] for i in neighbors])
    rebuild = (1-lam[:, None, None])*aw+lam[:, None, None]*bw
    same(windows, rebuild, 0.)
    features = local_audit.window_fields(rebuild)
    mixed_error = same(extra[FULL+HISTORY], features[FULL+HISTORY])
    # Pair metadata must retain the exact accepted NPZ row order.
    for npz_name, col in [('parent_anchor_ids','parent_anchor_id'), ('parent_neighbor_ids','parent_neighbor_id'),
                          ('mix_lambda','mix_lambda'), ('requested_AP_cluster','requested_cluster'),
                          ('assigned_AP_cluster','assigned_cluster')]:
        same(content[npz_name][keep], extra[col], 0.)
    labels = inventory.set_index('endpoint_id').cluster
    repeat = data.iloc[ids][FULL+HISTORY].copy().reset_index(drop=True)
    repeat['requested_cluster'] = labels.loc[ids].to_numpy(int)
    repeat['assigned_cluster'] = local_audit.classify(repeat, prep['selection']['selected'], centers, prep['clustering'])
    same(repeat.requested_cluster, extra.requested_cluster, 0.)
    same(local_audit.band(repeat.PM25.to_numpy()), local_audit.band(extra.PM25.to_numpy()), 0.)
    # Original GAN precision is deliberately identical to old FitBank input.
    parent = csv(OLD/f'seed_{seed}/class_and_moments/final/synthetic.csv')
    parent[FULL] = parent[FULL].astype(np.float32)
    contexts = parent.context_id.to_numpy(int)
    assert len(parent) == 128 and contexts.min() >= 7
    assert data.date.iloc[contexts].le('2022-02-28').all()
    for name in HISTORY:
        parent[name] = data.iloc[contexts][name].to_numpy(float)
    saved_inputs = OUT/f'seed_{seed}'/'training_inputs'
    saved_parent = csv(saved_inputs/'parent_GAN.csv')
    same(saved_parent[FULL].astype(np.float32), parent[FULL], 0.)
    same(saved_parent[HISTORY], parent[HISTORY], 0.)
    same(csv(saved_inputs/'local_mixed.csv')[FULL+HISTORY], extra[FULL+HISTORY], 0.)
    same(csv(saved_inputs/'matched_anchor_repeat.csv')[FULL+HISTORY], repeat[FULL+HISTORY], 0.)
    # Demonstrate mixed histories were not silently refilled from anchors.
    changed = np.any(abs(extra[HISTORY].to_numpy()-repeat[HISTORY].to_numpy()) > 1e-8, axis=1)
    assert changed.any()
    options = {}
    for method, addition in [('matched_anchor_repeat',repeat), ('local_full_window_mix',extra)]:
        for weight in [.25, 1.]:
            identifier = method+f'_w{weight:g}'
            options[identifier] = dict(method=method, added_weight=weight, n_new=61,
                frame=pd.concat([parent,addition],ignore_index=True), standalone=addition,
                weights=np.r_[np.full(128,.25), np.full(61,weight)])
    targeted = np.where(parent.PM25.to_numpy(float) > 150, 1., .25)
    uniform = float((.25*128+.75*int(parent.PM25.gt(150).sum()))/128)
    options['GAN_gt150_weight1'] = dict(method='GAN_gt150_weight1',added_weight=0.,n_new=0,
        frame=parent.copy(),standalone=parent,weights=targeted)
    options['GAN_equal_mass_uniform'] = dict(method='GAN_equal_mass_uniform',added_weight=0.,n_new=0,
        frame=parent.copy(),standalone=parent,weights=np.full(128,uniform))
    same(options['GAN_gt150_weight1']['frame'][NAMES].to_numpy(float),
         options['GAN_equal_mass_uniform']['frame'][NAMES].to_numpy(float), 0.)
    same(options['GAN_gt150_weight1']['weights'].sum(),options['GAN_equal_mass_uniform']['weights'].sum())
    return parent, options, dict(seed=seed, mixed_window_reconstruction_max_error=mixed_error,
        n_mixed_histories_differing_from_anchor=int(changed.sum()), n_GAN_gt150=int(parent.PM25.gt(150).sum()),
        target_GAN_mass=float(targeted.sum()), equal_uniform_GAN_weight=uniform,
        paired_weight_arms_same_X_y=True, all_synthetic_contexts_before_validation=True)


def run():
    assert (OUT/'experiment_complete.json').exists(), 'Run only after experiment is complete.'
    done = read(OUT/'experiment_complete.json')
    protocol = read(OUT/'protocol_before_fitting.json')
    assert done['completed'] and protocol['seeds'] == SEEDS and protocol['feature_names'] == NAMES
    assert protocol['fixed_base_gate'] and protocol['admission_frozen_before_any_fit']
    assert protocol['no_outer_selection'] and protocol['no_incumbent_replacement'] and protocol['no_test_scoring']
    assert protocol['existing_validation_is_exploratory'] and protocol['maximum_new_HGB_fits'] == 18
    assert protocol['new_GAN_fits'] == protocol['new_gate_fits'] == protocol['baseline_fits'] == 0
    before = read(OUT/'source_integrity_before.json')
    after = read(OUT/'source_integrity_after.json')
    assert after['unchanged'] and before == after['source_sha256']
    for path, digest in before.items():
        assert sha(path) == digest, (path,digest,sha(path))
    for snapshot in (OUT/'code_snapshot').iterdir():
        assert sha(snapshot) == sha(ROOT/snapshot.name)
        assert before[str(ROOT/snapshot.name)] == sha(snapshot)
    # Preserve feasibility artifacts and their original training-prefix evidence.
    prior = read(FEAS/'independent_integrity_audit.json') if (FEAS/'independent_integrity_audit.json').exists() else read(FEAS/'feasibility_integrity_audit.json')
    assert prior.get('status') == 'passed'
    if 'source_sha256' in prior:
        for path,digest in prior['source_sha256'].items():
            assert sha(path) == digest, path
    tracked(a.SOURCE)
    data = a.load_data('2023-08-31')
    assert data.date.max() == pd.Timestamp('2023-08-31')
    inventory = csv(OLD/'eligible_training_clusters.csv')
    real = data.iloc[inventory.endpoint_id.to_numpy(int)].copy()
    train = data.loc[data.date.le('2022-02-28')].copy()
    val = data.loc[data.date.between('2022-03-01','2023-08-31')].copy()
    assert len(real) == 2550 and len(val) == 549
    assert real.date.max() < val.date.min()
    prep = read(OLD/'fold_preprocessing.json')
    centers = csv(OLD/'cluster_centers.csv')
    quotas = read(OLD/'quota_capped_inverse.json')
    cap = 3*np.asarray(quotas['ap_counts'],int)
    rw = np.where(real.PM25.to_numpy(float) > 75,8.,1.)
    rw /= rw.mean()
    same(rw.sum(),2550.)
    qualifications = read(OUT/'qualification_before_fitting.json')
    assert len(qualifications) == 18
    rows = csv(OUT/'validation_metrics.csv')
    bins = csv(OUT/'concentration_bin_metrics.csv')
    fit_records = csv(OUT/'fit_records.csv')
    mass = csv(OUT/'training_weight_diagnostics.csv')
    assert len(fit_records) == 21 and len(mass) == 72
    prediction_error = metric_error = bin_error = 0.
    nfit = nskipped = nmodels = 0
    xv, yv = val[NAMES].to_numpy(float), val.PM25.to_numpy(float)
    qualification_checks, reconstructions, model_checks = [], [], []
    for seed in SEEDS:
        parent, options, reconstruction = reconstruct(seed,data,inventory,prep,centers)
        reconstructions.append(reconstruction)
        old_path = HIGH/f'seed_{seed}/environment_history_26/original_direction/guarded/predictor.joblib'
        old = load(old_path)['model']
        assert old.feature_names == NAMES and old.spec['id'] == 'gate_flat_8_p1'
        old_components = old.predict_components(xv)
        saved_old = csv(old_path.parent/'predictions.csv')
        same(old_components[0],saved_old.predicted_pm25,0.)
        for identifier, option in options.items():
            frame = option['frame']
            # Accepted-set inspection is explicitly in double precision even
            # when the old GAN input columns are stored as float32 for fitting.
            physics = local_audit.quality(option['standalone'].astype({name:'float64' for name in FULL}),train,len(option['standalone']))
            appended = local_audit.quality(frame.astype({name:'float64' for name in FULL}),train,len(frame))
            count = np.bincount(frame.requested_cluster.to_numpy(int),minlength=len(cap))
            capacity = bool((count <= cap).all())
            effective = weighted_physics(frame,option['weights'])
            eligible = bool(physics['passed'] and appended['passed'] and capacity and effective['passed'])
            q = [q for q in qualifications if q['seed']==seed and q['method']==option['method'] and q['added_weight']==option['added_weight']]
            assert len(q)==1
            q = q[0]
            assert q['eligible'] == eligible and q['perAP_3Ni_passed'] == capacity
            check_numbers(physics,q['standalone_physics'])
            check_numbers(appended,q['appended_physics'])
            check_numbers(effective,q['weighted_synthetic_physics'])
            option['eligible'] = eligible
            qualification_checks.append(dict(seed=seed,candidate=identifier,eligible=eligible,
                standalone_passed=physics['passed'],appended_passed=appended['passed'],capacity_passed=capacity,**effective))
            subset = mass.loc[mass.seed.eq(seed)&mass.method.eq(option['method'])&mass.added_weight.eq(option['added_weight'])]
            assert len(subset)==4
            for threshold in [75,115,150,200]:
                mr = subset.loc[subset.threshold.eq(threshold)]
                assert len(mr)==1
                mask = frame.PM25.to_numpy(float)>threshold
                check_numbers(dict(synthetic_n=int(mask.sum()),synthetic_weight=float(option['weights'][mask].sum()),
                    synthetic_weight_total=float(option['weights'].sum()),real_weight_total=float(rw.sum()),
                    real_tail_weight=float(rw[real.PM25.to_numpy(float)>threshold].sum())),mr.iloc[0])
        options = {'parent_GAN_incumbent':dict(method='parent_GAN_incumbent',added_weight=0.,n_new=0,eligible=True),**options}
        for identifier,option in options.items():
            folder = OUT/f'seed_{seed}'/identifier
            record = fit_records.loc[fit_records.seed.eq(seed)&fit_records.method.eq(option['method'])&fit_records.added_weight.eq(option['added_weight'])]
            assert len(record)==1
            record = record.iloc[0]
            if not option['eligible']:
                skip = read(folder/'skipped.json')
                assert skip['actual_new_fits']==0 and record.status=='skipped' and record.actual_new_fits==0
                assert not (folder/'predictor.joblib').exists() and not (folder/'predictions.csv').exists()
                assert not ((rows.seed==seed)&(rows.candidate==identifier)).any()
                nskipped += 1
                continue
            blob = load(folder/'predictor.joblib')
            model = blob['model']
            assert blob['feature_names']==model.feature_names==NAMES and model.spec==old.spec
            assert a.semantic_hash(model.base)==a.semantic_hash(old.base)
            assert a.semantic_hash(model.gate)==a.semantic_hash(old.gate)
            assert model.tail.get_params()==old.tail.get_params()
            assert model.tail.n_features_in_==26 and model.tail.n_iter_==200 and model.tail.random_state==seed
            is_new = identifier!='parent_GAN_incumbent'
            assert record.status=='completed' and record.actual_new_fits==int(is_new)
            if not is_new:
                assert sha(folder/'predictor.joblib')==sha(old_path)
                assert a.semantic_hash(model)==a.semantic_hash(old)
            else:
                assert blob['exploratory'] and not blob['formally_adopted']
                generated=option['frame']
                x=np.vstack([real[NAMES].to_numpy(float),generated[NAMES].to_numpy(float)])
                y=np.r_[real.PM25.to_numpy(float),generated.PM25.to_numpy(float)]
                weights=np.r_[rw,option['weights']]
                with np.load(tracked(folder/'training_weights.npz'),allow_pickle=False) as w:
                    same(w['real'],rw,0.)
                    same(w['synthetic'],option['weights'],0.)
                same(model.tail._baseline_prediction.ravel()[0],np.average(y,weights=weights))
                fit_audit=read(folder/'fit_audit.json')
                # The runner records exact arrays actually handed to fit.
                expected_hash={name+'_sha256':arr_sha(value) for name,value in [('x',x),('y',y),('sample_weight',weights)]}
                for key,digest in expected_hash.items():
                    assert fit_audit[key]==digest,(identifier,key,fit_audit[key],digest)
                assert fit_audit['x_shape']==list(x.shape) and fit_audit['x_dtype']==str(x.dtype)
                assert fit_audit['y_dtype']==str(y.dtype) and fit_audit['source_train_end']=='2022-02-28'
                assert fit_audit['n_real']==2550 and fit_audit['n_parent']==128 and fit_audit['n_added']==option['n_new']
                check_numbers(dict(real_weight_sum=float(rw.sum()),
                    parent_weight_sum=float(option['weights'][:128].sum()),
                    added_weight_sum=float(option['weights'][128:].sum()),total_weight_sum=float(weights.sum())),fit_audit)
                for key,value in fit_audit['hgb_parameters'].items():
                    assert model.tail.get_params()[key]==value,(key,value,model.tail.get_params()[key])
                nfit += 1
            if identifier in ['GAN_gt150_weight1','GAN_equal_mass_uniform']:
                # These two arms and the old baseline have identical training X;
                # strictly positive weight changes cannot change their bin edges.
                for actual,expected in zip(model.tail._bin_mapper.bin_thresholds_,old.tail._bin_mapper.bin_thresholds_):
                    same(actual,expected,0.)
            before_state=a.semantic_hash(model)
            components=model.predict_components(xv)
            p,base,tail,gate,fraction=components
            assert np.isfinite(p).all() and (p>=0).all()
            same(p,base+gate*(tail-base),0.)
            same(base,old_components[1],0.)
            same(gate,old_components[3],0.)
            same(fraction,old_components[4],0.)
            same(p,model.predict(xv),0.)
            assert a.semantic_hash(model)==before_state
            saved=csv(folder/'predictions.csv')
            same(saved.date.to_numpy(),val.date.dt.strftime('%Y-%m-%d').to_numpy(),0.)
            same(saved.observed_pm25,yv,0.)
            for col,values in zip(['predicted_pm25','base_prediction','tail_prediction','gate_probability','mixing_fraction'],components):
                prediction_error=max(prediction_error,same(saved[col],values,0.))
            row=rows.loc[rows.seed.eq(seed)&rows.candidate.eq(identifier)]
            assert len(row)==1
            row=row.iloc[0]
            # Root metrics include a subset of diagnostic extras from prior work.
            expected=metrics(yv,p)
            metric_error=max(metric_error,check_numbers({k:v for k,v in expected.items() if k in row},row))
            peak=int(np.argmax(yv))
            assert row.peak_date==str(val.date.iloc[peak].date())
            same(row.peak_observed,yv[peak],0.)
            same(row.peak_prediction,p[peak],0.)
            assert row.n_real==2550 and row.n_parent==128 and row.n_new==option['n_new']
            assert row.actual_new_fits==int(is_new)
            br=bins.loc[bins.seed.eq(seed)&bins.candidate.eq(identifier)]
            assert len(br)==5
            for index,(lower,upper) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
                mask=(yv>lower)&(yv<=upper)
                error=p[mask]-yv[mask]
                expected=dict(n=int(mask.sum()),rmse=float(np.sqrt(np.mean(error**2))) if len(error) else None,
                    bias=float(error.mean()) if len(error) else None)
                selected=br.loc[br.bin_index.eq(index)]
                assert len(selected)==1
                bin_error=max(bin_error,check_numbers(expected,selected.iloc[0]))
            model_checks.append(dict(seed=seed,candidate=identifier,new_tail_fit=bool(is_new),
                n_validation=len(val),base_and_gate_semantically_unchanged=True,
                exact_saved_prediction_reload=True,all_HGB_parameters_unchanged=True))
            nmodels += 1
    events=[json.loads(line) for line in tracked(OUT/'progress.jsonl').read_text(encoding='utf-8').splitlines()]
    assert events[0]['event']=='protocol_frozen' and events[-1]['event']=='experiment_complete'
    fit_events=[r for r in events if r['event']=='fit_completed']
    assert len(fit_events)==nfit and [r['cumulative_fits'] for r in fit_events]==list(range(1,nfit+1))
    assert done['actual_new_HGB_fits']==nfit and done['skipped_candidates']==nskipped
    assert done['prediction_rows']==len(rows)==nmodels==3+nfit
    assert done['bin_rows']==len(bins)==5*nmodels
    assert len(list(OUT.glob('seed_*/*/predictor.joblib')))==nmodels
    assert done['new_GAN_fits']==done['new_gate_fits']==0
    assert done['old_incumbents_replaced'] is False and done['no_test_scoring']
    assert done['existing_validation_is_exploratory']
    for path,digest in before.items():
        assert sha(path)==digest,path
    result=dict(verified=True,status='passed',completed=True,new_model_fits_by_audit=0,
        actual_new_HGB_tail_fits=nfit,baseline_models_copied=3,skipped_candidates=nskipped,
        reloaded_prediction_models=nmodels,recomputed_metric_rows=len(rows),recomputed_bin_rows=len(bins),
        saved_prediction_max_abs_difference=prediction_error,metric_max_abs_difference=metric_error,
        bin_max_abs_difference=bin_error,real_weights_only_normalized=True,
        exact_training_array_hashes_verified=True,original_GAN_float32_precision_preserved=True,
        mixed_history_recomputed_from_full8day_windows=True,mixed_history_never_refilled_from_anchor=True,
        B_C_same_X_y_and_equal_total_GAN_mass=True,weighted_direction_gate_independently_recomputed=True,
        B_C_and_old_baseline_bin_thresholds_identical=True,
        standalone_append_original_physics_and_AP_capacity_recomputed=True,
        only_main_exploratory_validation_scored=True,no_test_targets_parsed=True,
        no_formal_selection_or_incumbent_upgrade=True,old_sources_unchanged=True,
        reconstructions=reconstructions,qualification_checks=qualification_checks,model_checks=model_checks,
        source_sha256=SOURCES,auditor_script_sha256=sha(__file__))
    (OUT/'integrity_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['reconstructions','qualification_checks','model_checks','source_sha256']},ensure_ascii=False,indent=2))
    return result


if __name__=='__main__':
    try:
        with threadpool_limits(4):
            run()
    except Exception:
        detail=traceback.format_exc()
        if OUT.exists():
            (OUT/'integrity_audit_failed.txt').write_text(detail,encoding='utf-8')
        raise
