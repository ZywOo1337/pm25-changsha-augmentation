"""Replace only a frozen PM2.5 regression composite's tail by fixed q=0.75.

The caller supplies the identical training X, targets and weights used by its
MSE reference. This module never builds a gate, normalizes weights, selects a
quantile, accesses data files, or fits the base model.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json

import numpy as np
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.utils.validation import check_is_fitted

from high_concentration_models import ConcentrationRegressor

QUANTILE=0.75


def _hash(value):
    """Joblib's content SHA1, also valid for fitted sklearn tree objects."""
    return joblib.hash(value,hash_name='sha1')


def _array_sha256(value):
    array=np.ascontiguousarray(np.asarray(value))
    digest=hashlib.sha256()
    digest.update(json.dumps([str(array.dtype),list(array.shape)]).encode('ascii'))
    digest.update(array.tobytes())
    return digest.hexdigest()


def quantile_tail_parameters(reference_tail,quantile=QUANTILE):
    """Copy every source hyperparameter, changing only loss and quantile."""
    if not isinstance(reference_tail,HistGradientBoostingRegressor):
        raise TypeError('The reference tail must be HistGradientBoostingRegressor.')
    if not np.isfinite(quantile) or float(quantile)!=QUANTILE:
        raise ValueError('This frozen comparison uses only quantile=0.75.')
    original=reference_tail.get_params(deep=False)
    if original['loss']!='squared_error' or original['quantile'] is not None:
        raise ValueError('A squared_error reference with quantile=None is required.')
    if not isinstance(original['random_state'],(int,np.integer)):
        raise ValueError('The reference must retain its explicit fixed integer seed.')
    parameters=deepcopy(original)
    parameters.update(loss='quantile',quantile=QUANTILE)
    return parameters


def _parameter_audit(reference_tail,quantile_tail):
    original=reference_tail.get_params(deep=False)
    new=quantile_tail.get_params(deep=False)
    if set(original)!=set(new):
        raise AssertionError('The HGB parameter schema changed.')
    changed=sorted(key for key in original if _hash(original[key])!=_hash(new[key]))
    if changed!=['loss','quantile'] or new['loss']!='quantile' or new['quantile']!=QUANTILE:
        raise AssertionError('Only loss and quantile may differ from the reference tail.')
    return dict(changed_params=changed,params_checked=True,
                param_changes={key:dict(before=original[key],after=new[key]) for key in changed},
                reference_tail_params=deepcopy(original),quantile_tail_params=deepcopy(new),
                random_state_preserved=True)


def with_quantile_tail(reference_composite,fitted_tail):
    """Share one fitted quantile tail across frozen routes without another fit."""
    if not isinstance(reference_composite,ConcentrationRegressor):
        raise TypeError('reference_composite must be ConcentrationRegressor.')
    if reference_composite.tail is None or reference_composite.spec.get('mode')=='base':
        raise ValueError('A frozen reference with an active tail branch is required.')
    if not isinstance(fitted_tail,HistGradientBoostingRegressor):
        raise TypeError('fitted_tail must be HistGradientBoostingRegressor.')
    check_is_fitted(fitted_tail)
    _parameter_audit(reference_composite.tail,fitted_tail)
    if hasattr(reference_composite.tail,'n_features_in_') and fitted_tail.n_features_in_!=reference_composite.tail.n_features_in_:
        raise ValueError('The fitted tail and reference have different feature widths.')
    return ConcentrationRegressor(reference_composite.base,fitted_tail,reference_composite.gate,
                                  deepcopy(reference_composite.spec),list(reference_composite.feature_names))


def fit_quantile_tail(reference_composite,x,y,sample_weight,quantile=QUANTILE):
    """Fit exactly one q75 tail on explicit caller data; return composite,audit.

    Base and gate objects are shared with the reference and never fitted here.
    Inference remains the original X-only ConcentrationRegressor calculation.
    The complete frozen routing spec and feature order are copied unchanged.
    """
    if not isinstance(reference_composite,ConcentrationRegressor):
        raise TypeError('reference_composite must be ConcentrationRegressor.')
    if reference_composite.tail is None or reference_composite.spec.get('mode')=='base':
        raise ValueError('A frozen reference with an active tail branch is required.')
    check_is_fitted(reference_composite.tail)
    parameters=quantile_tail_parameters(reference_composite.tail,quantile)
    x_view=np.asarray(x);y_view=np.asarray(y);weight_view=np.asarray(sample_weight)
    if x_view.ndim!=2 or y_view.ndim!=1 or weight_view.ndim!=1 or not len(y_view):
        raise ValueError('Explicit two-dimensional X and one-dimensional y/weights are required.')
    if len(x_view)!=len(y_view) or len(y_view)!=len(weight_view):
        raise ValueError('X, targets and weights must address the same training rows.')
    if x_view.shape[1]!=len(reference_composite.feature_names) or x_view.shape[1]!=reference_composite.tail.n_features_in_:
        raise ValueError('Training feature width differs from the frozen reference schema.')
    if not (np.isfinite(x_view).all() and np.isfinite(y_view).all() and np.isfinite(weight_view).all()):
        raise ValueError('Training X, targets and sample weights must be finite.')
    if (weight_view<0).any() or weight_view.sum()<=0:
        raise ValueError('Sample weights must be nonnegative with positive total mass.')
    inputs_before={key:_array_sha256(value) for key,value in [('x',x),('y',y),('sample_weight',sample_weight)]}
    reference_before=_hash(reference_composite)
    base_before=_hash(reference_composite.base);gate_before=_hash(reference_composite.gate)
    spec_before=_hash(reference_composite.spec)
    # No implicit array reconstruction or weight normalization at the fit call.
    tail=HistGradientBoostingRegressor(**parameters)
    tail.fit(x,y,sample_weight=sample_weight)
    new=with_quantile_tail(reference_composite,tail)
    parameter_audit=_parameter_audit(reference_composite.tail,tail)
    assert _hash(reference_composite)==reference_before
    assert _hash(new.base)==base_before and _hash(new.gate)==gate_before
    assert _hash(new.spec)==spec_before
    assert new.base is reference_composite.base and new.gate is reference_composite.gate
    inputs_after={key:_array_sha256(value) for key,value in [('x',x),('y',y),('sample_weight',sample_weight)]}
    assert inputs_after==inputs_before
    audit=dict(**parameter_audit,actual_new_tail_fits=1,new_base_fits=0,new_gate_fits=0,
               base_shared=True,gate_shared=True,base_shared_hash=base_before,gate_shared_hash=gate_before,
               reference_composite_hash_before=reference_before,reference_composite_hash_after=_hash(reference_composite),
               original_spec_unchanged=True,original_spec_hash=spec_before,
               feature_names=list(reference_composite.feature_names),hash_algorithm='joblib content SHA1',
               training_array_sha256=inputs_before,n_training_rows=int(len(y_view)),n_features=int(x_view.shape[1]),
               sample_weight_total=float(weight_view.sum()),sample_weight_minimum=float(weight_view.min()),
               sample_weight_maximum=float(weight_view.max()),weights_passed_unchanged=True,
               no_training_weight_renormalization=True,quantile_fixed=QUANTILE,
               inference_uses_X_only=True)
    return new,audit

