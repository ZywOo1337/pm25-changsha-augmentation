"""Independent chronological and weighted normal-equation audit for smooth tails. Never fits."""
from pathlib import Path
import hashlib
import json
import traceback
import run_experiment  # sklearn/OpenMP before estimator reload.
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from itertools import combinations_with_replacement
from smooth_tail_models import SmoothRidgeTail
import audit_quantile_tail_optimization as a

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'outputs/smooth_tail_20261015'
QOUT = ROOT/'outputs/quantile_tail_optimization_20261014'
OLD = ROOT/'outputs/class_consistency_20261013'
HIGH = ROOT/'outputs/high_concentration_optimization_20261014'
NAMES = a.NAMES
SOURCES = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tracked(path):
    path = Path(path)
    SOURCES[str(path)] = sha(path)
    return path


def read(path):
    return json.loads(tracked(path).read_text(encoding='utf-8'))


def csv(path):
    return pd.read_csv(tracked(path),float_precision='round_trip')


def load(path):
    return joblib.load(tracked(path))


def same(value,expected,tol=1e-10):
    left,right = np.asarray(value),np.asarray(expected)
    assert left.shape==right.shape,(left.shape,right.shape)
    if left.dtype.kind in 'OSUb' or right.dtype.kind in 'OSUb':
        np.testing.assert_array_equal(left,right)
        return 0.
    error = float(np.max(abs(left-right))) if left.size else 0.
    assert error<=tol,(error,tol)
    return error


def array_sha(values):
    values=np.ascontiguousarray(values)
    return hashlib.sha256(str(values.dtype).encode()+str(values.shape).encode()+values.tobytes()).hexdigest()


def check_numbers(expected,stored,tol=1e-10):
    maximum=0.
    for key,value in expected.items():
        assert key in stored,key
        other=stored[key]
        if value is None:
            assert other is None or pd.isna(other),(key,value,other)
        elif isinstance(value,(bool,str)):
            assert value==other,(key,value,other)
        else:
            error=abs(float(value)-float(other))
            assert error<=tol*max(1.,abs(float(value))),(key,value,other,error)
            maximum=max(maximum,error)
    return maximum


def metrics(y,p):
    result=a.independent_metrics(y,p)
    for tag,mask in [('all',np.ones(len(y),bool)),('high',y>75),('clean',y<=75),('gt115',y>115),('gt150',y>150)]:
        error=p[mask]-y[mask]
        result['n_'+tag]=int(mask.sum())
        result['rmse_'+tag]=float(np.sqrt(np.mean(error**2))) if len(error) else None
        result['bias_'+tag]=float(error.mean()) if len(error) else None
        result['below_fraction_'+tag]=float((error<0).mean()) if len(error) else None
    return result


def original_generated(data,fold,seed,arm,end):
    if arm=='real_only':
        return None
    folder=OLD/f'fold_{fold}'
    if arm=='bootstrap':
        labels=csv(folder/'eligible_training_clusters.csv')
        quotas=np.asarray(read(folder/'quota_capped_inverse.json')['quotas'],int)
        rng=np.random.default_rng(seed+811)
        chosen=np.concatenate([rng.choice(np.flatnonzero(labels.cluster.to_numpy()==cluster),size=count,replace=True)
            for cluster,count in enumerate(quotas) if count])
        ids=labels.endpoint_id.to_numpy(int)[chosen]
        assert data.date.iloc[ids].le(end).all()
        return data.iloc[ids][a.FULL+a.HISTORY].copy().reset_index(drop=True)
    assert arm in ['parent_GAN','parent_epoch100','original_direction'],arm
    path=folder/f'seed_{seed}/class_and_moments/final/synthetic.csv'
    generated=csv(path)
    generated[a.FULL]=generated[a.FULL].astype(np.float32)
    ids=generated.context_id.to_numpy(int)
    assert ids.min()>=7 and data.date.iloc[ids].le(end).all()
    for name in a.HISTORY:
        generated[name]=data.iloc[ids][name].to_numpy(float)
    return generated


def training_arrays(real,generated):
    x=real[NAMES].to_numpy(float)
    y=real.PM25.to_numpy(float)
    n_generated=0
    if generated is not None:
        n_generated=len(generated)
        x=np.r_[x,generated[NAMES].to_numpy(float)]
        y=np.r_[y,generated.PM25.to_numpy(float)]
    raw=np.where(real.PM25.to_numpy(float)>75,8.,1.)
    weights=np.r_[raw/raw.mean(),np.full(n_generated,.25)]
    same(weights[:len(real)].sum(),len(real))
    return x,y,weights


def check_pair(reference,model):
    assert reference.spec==model.spec and reference.feature_names==model.feature_names==NAMES
    assert a.semantic_hash(reference.base)==a.semantic_hash(model.base)
    assert a.semantic_hash(reference.gate)==a.semantic_hash(model.gate)


def predict(folder,validation,reference=None):
    blob=load(folder/'predictor.joblib')
    model=blob['model']
    assert blob['feature_names']==model.feature_names==NAMES
    if reference is not None:
        check_pair(reference,model)
    x=validation[NAMES].to_numpy(float)
    before=a.semantic_hash(model)
    components=model.predict_components(x)
    p,base,tail,gate,fraction=components
    assert np.isfinite(p).all()
    np.testing.assert_array_equal(p,base+fraction*(tail-base))
    independent_gate=model.gate.predict_proba(x)[:,1] if model.gate is not None else np.zeros(len(x))
    if model.spec['mode']=='gate':
        same(gate,independent_gate,0.)
        same(fraction,gate**model.spec['power'],0.)
    else:
        same(fraction,np.full(len(x),model.spec['alpha']),0.)
    same(p,model.predict(x),1e-9)
    assert a.semantic_hash(model)==before
    saved=csv(folder/'predictions.csv')
    same(saved.date.to_numpy(),validation.date.dt.strftime('%Y-%m-%d').to_numpy(),0.)
    same(saved.observed_pm25,validation.PM25.to_numpy(float),0.)
    maximum=0.
    for name,values in zip(['predicted_pm25','base_prediction','tail_prediction','gate_probability','mixing_fraction'],components):
        tolerance=1e-9 if name in ['predicted_pm25','tail_prediction'] else 0.
        maximum=max(maximum,same(saved[name],values,tolerance))
    independent_raw=model.tail.predict_raw(x) if isinstance(model.tail,SmoothRidgeTail) else tail.copy()
    same(saved.raw_tail_prediction,independent_raw,1e-9)
    same(saved.tail_floor_applied.to_numpy(bool),independent_raw<0,0.)
    if isinstance(model.tail,SmoothRidgeTail):
        same(tail,np.maximum(0.,independent_raw),0.)
    return model,metrics(validation.PM25.to_numpy(float),p),maximum,p


def relative_same(actual, expected, tolerance=2e-12):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape
    error = np.abs(actual-expected)/np.maximum(1., np.abs(expected))
    maximum = float(error.max()) if error.size else 0.
    assert maximum <= tolerance, (maximum, tolerance)
    return maximum


def scaler_state(scaler, real):
    # Direct NumPy population moments from chronological unweighted real rows.
    assert type(scaler) is StandardScaler
    assert scaler.with_mean and scaler.with_std and scaler.copy
    assert scaler.n_features_in_ == real.shape[1]
    same(scaler.n_samples_seen_, len(real), 0.)
    mean = np.mean(real, axis=0)
    variance = np.mean((real-mean)**2, axis=0)
    maximum = max(relative_same(scaler.mean_, mean), relative_same(scaler.var_, variance))
    eps = np.finfo(np.float64).eps
    upper_bound = len(real)*eps*variance + (len(real)*mean*eps)**2
    scale = np.sqrt(variance)
    scale[variance <= upper_bound] = 1.
    maximum = max(maximum, relative_same(scaler.scale_, scale))
    return mean, scale, maximum


def manual_basis(z, degree):
    terms = [(j,) for j in range(z.shape[1])]
    if degree == 2:
        terms += list(combinations_with_replacement(range(z.shape[1]), 2))
    powers = np.zeros((len(terms), z.shape[1]), dtype=int)
    columns = []
    for index, term in enumerate(terms):
        for j in term:
            powers[index,j] += 1
        column = z[:,term[0]].copy()
        for j in term[1:]:
            column *= z[:,j]
        columns.append(column)
    return np.column_stack(columns), powers


def check_fit(folder,tail,candidate,seed,x,y,w,reference,cutoff,protocol,expected_n_real):
    record=read(folder/'fit_audit.json')
    assert record['candidate']==candidate and record['fit_seed']==seed and record['train_end']==cutoff
    assert record['x_shape']==list(x.shape) and record['x_dtype']==str(x.dtype) and record['y_dtype']==str(y.dtype)
    for name,values in [('x',x),('y',y),('sample_weight',w)]:
        assert record[name+'_sha256']==array_sha(values),(folder,name)
    params=dict(protocol['candidates'][candidate])
    assert record['parameters']==params
    assert type(tail) is SmoothRidgeTail and tail.degree == params['degree'] and tail.regularization == .1
    assert record['new_Ridge_fits']==1 and record['new_StandardScaler_fits']==2 and record['new_PolynomialFeatures_metadata_fits']==1
    assert record['scaler_fit_uses_real_unweighted_only']
    assert record['seed_role']=='source-context label only; ridge and preprocessing have no randomness'
    nr=record['n_preprocessing_real']
    real=x[:nr]
    assert nr==tail.n_real_==expected_n_real and record['real_x_sha256']==array_sha(real)
    assert tail.training_max_==float(y[:nr].max()) and record['alpha']==.1*nr
    fitted=load(folder/'tail.joblib')
    assert a.semantic_hash(fitted)==a.semantic_hash(tail)
    mean,scale,input_scaler_error=scaler_state(tail.input_scaler_,real)
    standardized_real=(real-mean)/scale
    basis_real,powers=manual_basis(standardized_real,tail.degree)
    poly=tail.polynomial_
    assert type(poly) is PolynomialFeatures and poly.degree==tail.degree and not poly.include_bias and not poly.interaction_only
    assert poly.order=='C' and poly.n_features_in_==26 and poly.n_output_features_==basis_real.shape[1]
    assert tail.n_output_features_==protocol['transformed_features'][candidate]==basis_real.shape[1]
    same(poly.powers_,powers,0.)
    basis_mean,basis_scale,basis_scaler_error=scaler_state(tail.basis_scaler_,basis_real)
    basis,_=manual_basis((x-mean)/scale,tail.degree)
    design=(basis-basis_mean)/basis_scale
    transformed_error=relative_same(tail.transform(x),design,2e-10)
    ridge=tail.ridge_
    assert type(ridge) is Ridge and ridge.alpha==.1*nr and ridge.fit_intercept and ridge.solver=='svd'
    assert ridge.random_state is None and ridge.n_features_in_==design.shape[1]
    assert ridge.coef_.shape==(design.shape[1],) and np.isfinite(ridge.coef_).all()
    beta,intercept=ridge.coef_,float(ridge.intercept_)
    independent_raw=design@beta+intercept
    residual=independent_raw-y
    gradient=design.T@(w*residual)+ridge.alpha*beta
    intercept_gradient=float(np.sum(w*residual))
    gradient_scale=max(1.,float(np.abs(design.T@(w*y)).max()),float(ridge.alpha*np.abs(beta).max()))
    coefficient_kkt=float(np.abs(gradient).max()/gradient_scale)
    intercept_kkt=abs(intercept_gradient)/max(1.,float(np.sum(np.abs(w*y))))
    assert coefficient_kkt<1e-9 and intercept_kkt<1e-9,(folder,coefficient_kkt,intercept_kkt)
    zbar=np.average(design,weights=w,axis=0)
    ybar=float(np.average(y,weights=w))
    intercept_error=same(intercept,ybar-zbar@beta,1e-8)
    raw_error=same(tail.predict_raw(x),independent_raw,1e-8)
    floor_error=same(tail.predict(x),np.maximum(0.,independent_raw),1e-8)
    return dict(candidate=candidate,fit_seed=seed,training_rows=len(y),n_real=nr,
        transformed_features=basis_real.shape[1],x_y_weight_sha256_exact=True,
        input_scaler_population_moment_relative_error=input_scaler_error,
        basis_scaler_population_moment_relative_error=basis_scaler_error,
        real_only_unweighted_preprocessing_verified=True,polynomial_powers_exact=True,
        transformed_design_relative_error=transformed_error,
        weighted_coefficient_KKT_relative_residual=coefficient_kkt,
        unpenalized_intercept_KKT_relative_residual=intercept_kkt,
        weighted_intercept_formula_max_abs_error=intercept_error,
        independent_training_raw_max_abs_error=raw_error,
        independent_training_nonnegative_floor_max_abs_error=floor_error,
        training_raw_negative_count=int((independent_raw<0).sum()),
        training_raw_minimum=float(independent_raw.min()),training_raw_maximum=float(independent_raw.max()),
        no_prediction_upper_bound=True,audit_model_fit_calls=0)


def run():
    assert (OUT/'experiment_complete.json').exists(),'Wait for the runner to finish.'
    done=read(OUT/'experiment_complete.json')
    protocol=read(OUT/'protocol_before_fitting.json')
    frozen=read(OUT/'inner_selection_frozen.json')
    assert done['completed'] and done['actual_new_regressor_fits']==50
    assert protocol['features']==NAMES and protocol['arms']==['real_only','bootstrap','parent_epoch100']
    assert protocol['inner_new_tail_fits']==8 and protocol['outer_unique_tail_fits']==42
    assert protocol['maximum_total_new_tail_fits']==50 and protocol['synthetic_weight']==.25
    assert protocol['no_outer_selection'] and protocol['no_test_scoring'] and protocol['no_incumbent_replacement']
    assert protocol['existing_validation_is_exploratory'] and protocol['real_only_display_seeds_share_one_actual_model']
    assert protocol['new_GAN_fits']==protocol['new_gate_fits']==0
    assert protocol['additional_fit_calls']==dict(StandardScaler=100,PolynomialFeatures_metadata_only=50)
    assert protocol['source_seed_is_not_Ridge_randomness']
    assert frozen['no_outer_data_used'] and frozen['inner_metrics_sha256']==sha(OUT/'inner_metrics.csv')
    source_before=read(OUT/'source_integrity_before.json')
    source_after=read(OUT/'source_integrity_after.json')
    assert source_after['unchanged']
    for path,digest in source_before.items():
        assert source_after['source_sha256'][path]==digest
    for path,digest in source_after['source_sha256'].items():
        assert sha(path)==digest,path
    for path in (OUT/'code_snapshot').iterdir():
        assert sha(path)==sha(ROOT/path.name)
        assert source_before[str(ROOT/path.name)]==sha(path)
    old_selection=read(HIGH/'inner_selection_frozen.json')['decisions']
    specs={fold:value['environment_history_26']['guarded']['spec'] for fold,value in old_selection.items()}
    assert protocol['frozen_specs']==specs
    candidates=list(protocol['candidates'])
    assert candidates==['linear_ridge','quadratic_ridge']
    fits=csv(OUT/'fit_counts.csv')
    assert len(fits)==50 and fits.actual_new_fits.eq(1).all()
    assert (fits.stage=='inner').sum()==8 and (fits.stage=='outer').sum()==42
    assert fits.new_Ridge_fits.sum()==50 and fits.new_StandardScaler_fits.sum()==100
    assert fits.new_PolynomialFeatures_metadata_fits.sum()==50
    assert (fits.candidate=='linear_ridge').sum()==(fits.candidate=='quadratic_ridge').sum()==25
    inner=csv(OUT/'inner_metrics.csv')
    inner_pairings=read(OUT/'inner_pairing_audits.json')
    inner_summaries=read(OUT/'inner_candidate_summaries.json')
    assert len(inner)==15 and len(inner_pairings)==5 and len(inner_summaries)==6
    needed={}
    for fold,(_,_,years) in protocol['folds'].items():
        for year in years:
            needed.setdefault(year,{})[specs[fold]['id']]=specs[fold]
    assert sorted(needed)==[2018,2019,2020,2021]
    tracked(a.SOURCE)
    data=a.load_data('2022-02-28')
    inner_map={}
    inner_checks=[]
    prediction_error=metric_error=bin_error=0.
    for year,routes in sorted(needed.items()):
        start=pd.Timestamp(f'{year}-03-01')
        end=start+pd.DateOffset(years=1)-pd.Timedelta(days=1)
        real=data.iloc[7:].loc[data.iloc[7:].date.lt(start)].copy()
        validation=data.loc[data.date.between(start,end)].copy()
        assert real.date.max()<validation.date.min()
        x,y,w=training_arrays(real,None)
        shared={}
        first_reference=None
        first_fit_records={}
        for sid,spec in routes.items():
            source=QOUT/'inner'/f'year_{year}'/sid/'squared_error'
            reference=load(source/'predictor.joblib')['model']
            if first_reference is None:
                first_reference=reference
            else:
                assert a.semantic_hash(reference.base)==a.semantic_hash(first_reference.base)
                assert a.semantic_hash(reference.tail)==a.semantic_hash(first_reference.tail)
            assert reference.spec==spec
            pairing=[row for row in inner_pairings if row['year']==year and row['spec_id']==sid]
            assert len(pairing)==1
            pairing=pairing[0]
            assert pairing['source_model_sha256']==sha(source/'predictor.joblib')
            assert Path(pairing['source_model'])==source/'predictor.joblib'
            assert pairing['route_reuses_same_year_fitted_tails']
            assert pairing['x_sha256']==array_sha(x) and pairing['y_sha256']==array_sha(y) and pairing['weights_sha256']==array_sha(w)
            for candidate in ['original_hgb']+candidates:
                folder=OUT/'inner'/f'year_{year}'/sid/candidate
                model,metric,error,p=predict(folder,validation,reference)
                prediction_error=max(prediction_error,error)
                row=inner.loc[inner.year.eq(year)&inner.spec_id.eq(sid)&inner.candidate.eq(candidate)]
                assert len(row)==1
                row=row.iloc[0]
                assert row.n_train==len(real) and row.train_end==str(real.date.max().date())
                assert row.validation_start==str(start.date()) and row.validation_end==str(end.date())
                metric_error=max(metric_error,check_numbers({k:v for k,v in metric.items() if k in row},row))
                inner_map[(year,sid,candidate)]=metric
                if candidate=='original_hgb':
                    assert sha(folder/'predictor.joblib')==sha(source/'predictor.joblib')
                    assert a.semantic_hash(model)==a.semantic_hash(reference)
                    same(p,csv(source/'predictions.csv').predicted_pm25.to_numpy(),0.)
                else:
                    state=a.semantic_hash(model.tail)
                    if candidate in shared:
                        assert shared[candidate]==state
                    else:
                        fit_folder=OUT/'inner'/f'year_{year}'/'fitted_tails'/candidate
                        result=check_fit(fit_folder,model.tail,candidate,42,x,y,w,first_reference,str(real.date.max().date()),protocol,len(real))
                        result.update(stage='inner',year=year)
                        inner_checks.append(result)
                        first_fit_records[candidate]=read(fit_folder/'fit_audit.json')
                        shared[candidate]=state
                # Route-specific preservation is checked by semantic state in
                # predict(); pairing hashes recorded by runner must agree with
                # its fit-time first reference only where they share that route.
                if sid==next(iter(routes)) and candidate!='original_hgb':
                    assert first_fit_records[candidate]['base_hash']==pairing['base_hash']
                    assert first_fit_records[candidate]['gate_hash']==pairing['gate_hash']
    assert len(inner_checks)==8
    decisions=[]
    guards=protocol['guards']
    for fold,(_,_,years) in protocol['folds'].items():
        sid=specs[fold]['id']
        comparisons=[]
        for candidate in candidates:
            outcomes=[]
            for year in years:
                old,new=[inner_map[(year,sid,label)] for label in ['original_hgb',candidate]]
                old_bias,new_bias=abs(old['bias_high']),abs(new['bias_high'])
                outcomes.append(dict(year=year,high_ratio=new['rmse_high']/old['rmse_high'],
                    overall_ratio=new['rmse_all']/old['rmse_all'],clean_ratio=new['rmse_clean']/old['rmse_clean'],
                    abs_bias_ratio=new_bias/old_bias if old_bias>=guards['near_zero_abs_bias_threshold'] else None,
                    near_zero_bias_nonworse=bool(new_bias<=old_bias) if old_bias<guards['near_zero_abs_bias_threshold'] else True))
            mean_high=float(np.mean([r['high_ratio'] for r in outcomes]))
            relative_bias=[r['abs_bias_ratio'] for r in outcomes if r['abs_bias_ratio'] is not None]
            mean_bias=float(np.mean(relative_bias)) if relative_bias else 1.
            mean_all=float(np.mean([r['overall_ratio'] for r in outcomes]))
            eligible=bool(max(r['high_ratio'] for r in outcomes)<=guards['max_high_ratio'] and mean_high<=guards['mean_high_ratio']
                and max(r['overall_ratio'] for r in outcomes)<=guards['max_all_ratio']
                and max(r['clean_ratio'] for r in outcomes)<=guards['max_clean_ratio']
                and (mean_bias<=guards['mean_absolute_bias_ratio'] if relative_bias else True)
                and all(r['near_zero_bias_nonworse'] for r in outcomes))
            expected=dict(mean_high_ratio=mean_high,mean_abs_bias_ratio=mean_bias,mean_overall_ratio=mean_all,
                score=.6*mean_high+.3*mean_bias+.1*mean_all,eligible=eligible)
            saved=[row for row in inner_summaries if row['fold']==fold and row['candidate']==candidate]
            assert len(saved)==1
            check_numbers(expected,saved[0])
            assert saved[0]['inner_years']==years
            for calculated,stored in zip(outcomes,saved[0]['outcomes']):
                check_numbers(calculated,stored)
            nested=[row for row in frozen['decisions'][fold]['comparisons'] if row['candidate']==candidate]
            assert len(nested)==1 and nested[0]==saved[0]
            comparisons.append(dict(candidate=candidate,**expected))
        valid=[row for row in comparisons if row['eligible']]
        selected=min(valid,key=lambda r:(r['score'],r['candidate']))['candidate'] if valid else 'original_hgb'
        assert frozen['decisions'][fold]['selected_candidate']==selected
        assert frozen['decisions'][fold]['spec']==specs[fold] and frozen['decisions'][fold]['inner_years']==years
        assert frozen['decisions'][fold]['fallback']==(not bool(valid))
        decisions.append(dict(fold=fold,selected_candidate=selected,comparisons=comparisons))
    # Open outer targets/predictions only after reconstructing all training-only
    # decisions. The old test target columns after 2023-08-31 are never parsed.
    data=a.load_data('2023-08-31')
    outer=csv(OUT/'validation_metrics.csv')
    bins=csv(OUT/'concentration_bin_metrics.csv')
    pairings=read(OUT/'outer_pairing_audits.json')
    assert len(outer)==108 and len(bins)==540 and len(pairings)==54
    mapping={'real_only':'real_only','bootstrap':'bootstrap','parent_epoch100':'original_direction'}
    outer_checks=[]
    model_checks=[]
    actual_fits=aliases=0
    for fold,(end,val_end,_) in protocol['folds'].items():
        inventory=csv(OLD/f'fold_{fold}/eligible_training_clusters.csv')
        real=data.iloc[inventory.endpoint_id.to_numpy(int)].copy()
        validation=data.loc[data.date.gt(end)&data.date.le(val_end)].copy()
        assert real.date.max()<=pd.Timestamp(end)<validation.date.min()
        yv=validation.PM25.to_numpy(float)
        real_states={}
        selected=frozen['decisions'][fold]['selected_candidate']
        for seed in protocol['seeds']:
            for arm in protocol['arms']:
                reference_path=HIGH/f'fold_{fold}'/f'seed_{seed}'/'environment_history_26'/mapping[arm]/'guarded/predictor.joblib'
                reference=load(reference_path)['model']
                generated=original_generated(data,fold,seed,arm,end)
                x,y,w=training_arrays(real,generated)
                ng=0 if generated is None else len(generated)
                folder=OUT/f'fold_{fold}'/f'seed_{seed}'/arm
                if generated is not None:
                    stored=csv(folder/'generated_training.csv')
                    if arm=='parent_epoch100':
                        same(stored[a.FULL].astype(np.float32),generated[a.FULL],0.)
                    else:
                        same(stored[a.FULL],generated[a.FULL],0.)
                    same(stored[a.HISTORY],generated[a.HISTORY],0.)
                    if arm=='parent_epoch100':
                        from audit_tail_local_augmentation_20261015 import quality
                        q=quality(generated.astype({name:'float64' for name in a.FULL}),data.loc[data.date.le(end)],ng)
                        saved=read(folder/'generator_quality.json')
                        check_numbers(q,saved)
                        assert q['passed']
                        quota=read(OLD/f'fold_{fold}/quota_capped_inverse.json')
                        counts=np.bincount(generated.requested_cluster.to_numpy(int),minlength=len(quota['quotas']))
                        same(counts,np.asarray(quota['quotas']),0.)
                        assert (counts<=3*np.asarray(quota['ap_counts'])).all()
                models={}
                predictions={}
                for objective in ['original_hgb']+candidates+['training_selected']:
                    model,metric,error,p=predict(folder/objective,validation,reference)
                    models[objective]=model
                    predictions[objective]=p
                    prediction_error=max(prediction_error,error)
                    row=outer.loc[outer.fold.eq(fold)&outer.seed.eq(seed)&outer.arm.eq(arm)&outer.objective.eq(objective)]
                    assert len(row)==1
                    row=row.iloc[0]
                    assert row.selected_candidate==selected and row.n_real==len(real) and row.n_generated==ng
                    metric_error=max(metric_error,check_numbers({k:v for k,v in metric.items() if k in row},row))
                    peak=int(np.argmax(yv))
                    assert row.peak_date==str(validation.date.iloc[peak].date())
                    same(row.peak_observed,yv[peak],0.)
                    same(row.peak_prediction,p[peak],1e-9)
                    if objective=='original_hgb':
                        assert sha(folder/objective/'predictor.joblib')==sha(reference_path)
                        same(p,csv(reference_path.parent/'predictions.csv').predicted_pm25.to_numpy(),0.)
                        assert a.semantic_hash(model)==a.semantic_hash(reference)
                    br=bins.loc[bins.fold.eq(fold)&bins.seed.eq(seed)&bins.arm.eq(arm)&bins.objective.eq(objective)]
                    assert len(br)==5
                    for index,(lo,hi) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
                        mask=(yv>lo)&(yv<=hi)
                        error_values=p[mask]-yv[mask]
                        expected=dict(n=int(mask.sum()),rmse=float(np.sqrt(np.mean(error_values**2))) if len(error_values) else None,
                            bias=float(error_values.mean()) if len(error_values) else None)
                        stored=br.loc[br.bin_index.eq(index)]
                        assert len(stored)==1
                        bin_error=max(bin_error,check_numbers(expected,stored.iloc[0]))
                    raw = model.tail.predict_raw(validation[NAMES].to_numpy(float)) if isinstance(model.tail,SmoothRidgeTail) else model.tail.predict(validation[NAMES].to_numpy(float))
                    tail_values = model.tail.predict(validation[NAMES].to_numpy(float))
                    expected_diagnostics=dict(tail_raw_negative_count=int((raw<0).sum()) if isinstance(model.tail,SmoothRidgeTail) else 0,
                        tail_above_real_training_max_count=int((tail_values>real.PM25.max()).sum()),
                        composite_above_real_training_max_count=int((p>real.PM25.max()).sum()),
                        max_composite_prediction=float(p.max()))
                    check_numbers(expected_diagnostics,row,1e-9)
                    model_checks.append(dict(fold=fold,seed=seed,arm=arm,objective=objective,
                        base_and_gate_unchanged=True,saved_predictions_reloaded=True))
                same(predictions['training_selected'],predictions[selected],1e-9)
                assert sha(folder/'training_selected/predictor.joblib')==sha(folder/selected/'predictor.joblib')
                for candidate in candidates:
                    model=models[candidate]
                    record=[row for row in pairings if row['fold']==fold and row['seed']==seed and row['arm']==arm and row['candidate']==candidate]
                    assert len(record)==1
                    record=record[0]
                    fit_seed=int(reference.tail.random_state)
                    reused=arm=='real_only' and seed!=42
                    assert record['cache_reused']==reused and record['actual_new_fit']==(not reused)
                    assert record['fit_seed']==fit_seed and record['source_model_sha256']==sha(reference_path)
                    assert record['x_sha256']==array_sha(x) and record['y_sha256']==array_sha(y) and record['sample_weight_sha256']==array_sha(w)
                    assert record['n_real']==len(real) and record['n_generated']==ng
                    check_numbers(dict(real_weight_sum=float(w[:len(real)].sum()),synthetic_weight_sum=.25*ng),record)
                    if not reused:
                        fit_folder=folder/'fitted_tails'/candidate
                        result=check_fit(fit_folder,model.tail,candidate,fit_seed,x,y,w,reference,end,protocol,len(real))
                        result.update(stage='outer',fold=fold,seed=seed,arm=arm)
                        outer_checks.append(result)
                        actual_fits+=1
                        if arm=='real_only':
                            real_states[candidate]=a.semantic_hash(model.tail)
                    else:
                        assert not (folder/'fitted_tails'/candidate/'fit_audit.json').exists()
                        assert real_states[candidate]==a.semantic_hash(model.tail)
                        aliases+=1
    assert actual_fits==42 and aliases==12
    assert len(list(OUT.glob('inner/year_*/fitted_tails/*/fit_audit.json')))==8
    assert len(list(OUT.glob('fold_*/seed_*/*/fitted_tails/*/fit_audit.json')))==42
    assert len(list(OUT.glob('fold_*/seed_*/*/*/predictor.joblib')))==108
    assert done['new_inner_tail_fits']==8 and done['new_outer_tail_fits']==42
    assert done['new_StandardScaler_fits']==100 and done['new_PolynomialFeatures_metadata_fits']==50
    assert done['new_GAN_fits']==done['new_gate_fits']==0 and done['old_incumbents_replaced'] is False
    events=[json.loads(line) for line in tracked(OUT/'progress.jsonl').read_text(encoding='utf-8').splitlines()]
    fitted_events=[row for row in events if row['event']=='tail_fitted']
    assert len(fitted_events)==50 and [row['cumulative_fits'] for row in fitted_events]==list(range(1,51))
    frozen_index=next(i for i,row in enumerate(events) if row['event']=='inner_selection_frozen')
    assert all(i>frozen_index for i,row in enumerate(events) if row.get('stage')=='outer')
    assert events[-1]['event']=='experiment_complete'
    for path,digest in source_after['source_sha256'].items():
        assert sha(path)==digest,path
    result=dict(verified=True,status='passed',new_model_fits_by_audit=0,actual_inner_tail_fits=8,actual_outer_tail_fits=42,
        total_new_tail_fits=50,new_GAN_fits=0,new_gate_fits=0,inner_metric_rows=len(inner),outer_prediction_rows=108,
        outer_bin_rows=540,real_only_reused_candidate_slots=aliases,unique_real_only_tail_fits=6,
        saved_prediction_max_abs_difference=prediction_error,metric_max_abs_difference=metric_error,bin_max_abs_difference=bin_error,
        reload_absolute_tolerance=1e-9,base_gate_and_mixing_fraction_exact=True,
        all_chronological_inner_decisions_independently_reconstructed=True,decisions=decisions,
        exact_training_X_y_weights_hashes_verified=True,real_weights_only_normalized=True,synthetic_per_row_weight=.25,
        inner_same_year_tail_reused_across_routes=True,all_Ridge_weighted_KKT_conditions_verified=True,
        real_only_unweighted_scaler_moments_and_polynomial_powers_verified=True,old_GAN_qualification_and_quotas_unchanged=True,
        no_test_target_columns_after_20230831_parsed=True,nonnegative_tail_floor_verified=True,no_prediction_upper_bound=True,no_incumbent_replacement=True,
        actual_Ridge_fits=50,actual_StandardScaler_fits=100,actual_PolynomialFeatures_metadata_fits=50,
        no_audit_preprocessing_or_model_fit_calls=True,
        existing_outer_validation_is_exploratory=True,old_sources_and_code_snapshots_unchanged=True,
        inner_fit_checks=inner_checks,outer_fit_checks=outer_checks,outer_model_checks=model_checks,
        source_sha256=SOURCES,auditor_script_sha256=sha(__file__))
    target=OUT/'integrity_audit.json'
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({key:value for key,value in result.items() if key not in ['decisions','inner_fit_checks','outer_fit_checks','outer_model_checks','source_sha256']},ensure_ascii=False,indent=2))
    return result


if __name__=='__main__':
    try:
        with threadpool_limits(4):
            run()
    except Exception:
        if OUT.exists():
            (OUT/'integrity_audit_failed.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise
