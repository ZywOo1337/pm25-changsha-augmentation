"""Fixed 3:1 asymmetric half-squared loss and frozen-tail replacement.

This uses sklearn 1.7.2's private BaseLoss interface. Every pointwise method
uses the supplied sample weights once. No experiment data or model is loaded
on import, and the base/gate are never fitted by the replacement helper.
"""
from __future__ import annotations

from copy import deepcopy
import numpy as np
from sklearn._loss.loss import HalfSquaredError
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.utils.validation import check_is_fitted
from high_concentration_models import ConcentrationRegressor
from quantile_tail_models import _hash,_array_sha256

UNDER_PENALTY=3.


class AsymmetricHalfSquaredError(HalfSquaredError):
    """0.5*a*(pred-y)^2, a=under_penalty below y and 1 at/above y.

    The gradient is continuous at zero. Its second derivative changes there;
    the returned boundary Hessian uses the overprediction side (coefficient 1).
    """
    def __init__(self,under_penalty=UNDER_PENALTY,sample_weight=None):
        if not np.isscalar(under_penalty) or not np.isfinite(under_penalty) or under_penalty<=0:
            raise ValueError('under_penalty must be a finite positive scalar.')
        super().__init__(sample_weight=sample_weight)
        self.under_penalty=float(under_penalty)
        self.constant_hessian=False

    def _terms(self,y_true,raw_prediction,sample_weight):
        truth=np.asarray(y_true);prediction=np.asarray(raw_prediction)
        if truth.ndim!=1 or truth.dtype not in (np.dtype('float32'),np.dtype('float64')):
            raise ValueError('y_true must be a one-dimensional float32/float64 array.')
        if prediction.ndim==2 and prediction.shape[1]==1:prediction=prediction[:,0]
        if prediction.shape!=truth.shape or prediction.dtype not in (np.dtype('float32'),np.dtype('float64')):
            raise ValueError('raw_prediction must match y_true, with shape (n,) or (n,1).')
        if not (np.isfinite(truth).all() and np.isfinite(prediction).all()):
            raise ValueError('Targets and predictions must be finite.')
        residual=prediction-truth
        factor=np.where(residual<0,self.under_penalty,1.).astype(residual.dtype)
        if sample_weight is not None:
            weights=np.asarray(sample_weight)
            if weights.shape!=truth.shape or not np.isfinite(weights).all() or (weights<0).any():
                raise ValueError('Weights must be aligned, finite and nonnegative.')
            factor=factor*weights
        return residual,factor

    @staticmethod
    def _output(values,out=None,dtype=None):
        if out is None:return np.asarray(values,dtype=dtype).copy()
        if not isinstance(out,np.ndarray) or out.dtype not in (np.dtype('float32'),np.dtype('float64')):
            raise ValueError('Output buffers must be float32/float64 ndarrays.')
        view=out[:,0] if out.ndim==2 and out.shape[1]==1 else out
        if view.shape!=values.shape or not view.flags.writeable:
            raise ValueError('Output buffer shape or writability is invalid.')
        np.copyto(view,values,casting='same_kind')
        return view

    @staticmethod
    def _pair_dtype(first,second):
        for out in [first,second]:
            if out is not None and (not isinstance(out,np.ndarray) or out.dtype not in (np.dtype('float32'),np.dtype('float64'))):
                raise ValueError('Paired output buffers must be float32/float64 ndarrays.')
        if first is not None and second is not None and first.dtype!=second.dtype:
            raise ValueError('Paired output buffers must have the same dtype.')
        if first is not None and second is not None and np.shares_memory(first,second):
            raise ValueError('Paired output buffers must not overlap.')
        return first.dtype if first is not None else (second.dtype if second is not None else None)

    def loss(self,y_true,raw_prediction,sample_weight=None,loss_out=None,n_threads=1):
        residual,factor=self._terms(y_true,raw_prediction,sample_weight)
        return self._output(.5*factor*residual*residual,loss_out)

    def gradient(self,y_true,raw_prediction,sample_weight=None,gradient_out=None,n_threads=1):
        residual,factor=self._terms(y_true,raw_prediction,sample_weight)
        return self._output(factor*residual,gradient_out)

    def hessian(self,y_true,raw_prediction,sample_weight=None,hessian_out=None,n_threads=1):
        _,factor=self._terms(y_true,raw_prediction,sample_weight)
        return self._output(factor,hessian_out)

    def loss_gradient(self,y_true,raw_prediction,sample_weight=None,loss_out=None,gradient_out=None,n_threads=1):
        residual,factor=self._terms(y_true,raw_prediction,sample_weight)
        dtype=self._pair_dtype(loss_out,gradient_out)
        return (self._output(.5*factor*residual*residual,loss_out,dtype),
                self._output(factor*residual,gradient_out,dtype))

    def gradient_hessian(self,y_true,raw_prediction,sample_weight=None,gradient_out=None,hessian_out=None,n_threads=1):
        residual,factor=self._terms(y_true,raw_prediction,sample_weight)
        dtype=self._pair_dtype(gradient_out,hessian_out)
        return self._output(factor*residual,gradient_out,dtype),self._output(factor,hessian_out,dtype)

    def fit_intercept_only(self,y_true,sample_weight=None):
        """Solve the positive-weight piecewise-linear gradient root exactly."""
        values=np.asarray(y_true,dtype=np.float64)
        if values.ndim!=1 or not len(values) or not np.isfinite(values).all():
            raise ValueError('A nonempty finite one-dimensional target array is required.')
        weights=np.ones(len(values)) if sample_weight is None else np.asarray(sample_weight,dtype=np.float64)
        if weights.shape!=values.shape or not np.isfinite(weights).all() or (weights<0).any() or weights.sum()<=0:
            raise ValueError('Intercept weights must be finite, nonnegative and have positive mass.')
        use=weights>0;values=values[use];weights=weights[use]
        if np.all(values==values[0]):return np.float64(values[0])
        order=np.argsort(values,kind='stable');values=values[order];weights=weights[order]
        weighted=weights*values
        low_w=np.r_[0.,np.cumsum(weights)];high_w=np.r_[np.cumsum(weights[::-1])[::-1],0.]
        low_s=np.r_[0.,np.cumsum(weighted)];high_s=np.r_[np.cumsum(weighted[::-1])[::-1],0.]
        candidate=(low_s+self.under_penalty*high_s)/(low_w+self.under_penalty*high_w)
        lower=np.r_[-np.inf,values];upper=np.r_[values,np.inf]
        valid=np.flatnonzero((candidate>=lower)&(candidate<=upper))
        if len(valid):return np.float64(candidate[valid[0]])
        # Defensive rounding fallback at an exact knot; no weights are rescaled.
        lo,hi=float(values[0]),float(values[-1])
        for _ in range(100):
            middle=lo+(hi-lo)/2
            gradient=np.sum(weights*np.where(middle<values,self.under_penalty,1.)*(middle-values))
            if gradient<0:lo=middle
            else:hi=middle
        result=lo+(hi-lo)/2
        factor=np.where(result<values,self.under_penalty,1.)
        return np.float64(np.sum(weights*factor*values)/np.sum(weights*factor))

    def metadata(self):
        return dict(class_name=type(self).__name__,module=type(self).__module__,
                    under_penalty=self.under_penalty,over_penalty=1.,
                    half_squared_form=True,constant_hessian=False,
                    boundary='pred==y: gradient 0 and hessian=sample_weight',
                    intercept='weighted expectile gradient root',
                    equivalent_expectile_level=self.under_penalty/(1+self.under_penalty),
                    sample_weights_used_once=True,no_weight_renormalization=True)


def with_asymmetric_tail(reference,fitted_tail):
    """Reuse one fitted asymmetric tail in another frozen route without fit."""
    if not isinstance(reference,ConcentrationRegressor) or reference.tail is None or reference.spec.get('mode')=='base':
        raise ValueError('A ConcentrationRegressor with an active reference tail is required.')
    if not isinstance(fitted_tail,HistGradientBoostingRegressor) or not isinstance(fitted_tail.loss,AsymmetricHalfSquaredError):
        raise TypeError('A fitted HGB with AsymmetricHalfSquaredError is required.')
    check_is_fitted(fitted_tail)
    old=reference.tail.get_params(deep=False);new=fitted_tail.get_params(deep=False)
    changed=sorted(k for k in old if _hash(old[k])!=_hash(new[k]))
    if changed!=['loss'] or new['quantile'] is not None or fitted_tail.loss.under_penalty!=UNDER_PENALTY:
        raise AssertionError('Only loss may change, with fixed 3:1 penalty and quantile=None.')
    if fitted_tail.n_features_in_!=reference.tail.n_features_in_:
        raise ValueError('Feature widths differ.')
    return ConcentrationRegressor(reference.base,fitted_tail,reference.gate,
                                  deepcopy(reference.spec),list(reference.feature_names))


def fit_asymmetric_tail(reference,x,y,weights,under_penalty=UNDER_PENALTY):
    """Fit only the tail; preserve source parameters, routing, base and gate."""
    if not isinstance(reference,ConcentrationRegressor) or reference.tail is None or reference.spec.get('mode')=='base':
        raise ValueError('A ConcentrationRegressor with an active reference tail is required.')
    if not isinstance(reference.tail,HistGradientBoostingRegressor):
        raise TypeError('The reference tail must be HistGradientBoostingRegressor.')
    check_is_fitted(reference.tail)
    if not np.isscalar(under_penalty) or not np.isfinite(under_penalty) or float(under_penalty)!=UNDER_PENALTY:
        raise ValueError('The frozen experiment uses only under_penalty=3.')
    original=reference.tail.get_params(deep=False)
    if original['loss']!='squared_error' or original['quantile'] is not None or not isinstance(original['random_state'],(int,np.integer)):
        raise ValueError('A fixed-integer-seed squared_error reference with quantile=None is required.')
    xx,yy,ww=np.asarray(x),np.asarray(y),np.asarray(weights)
    if xx.ndim!=2 or yy.ndim!=1 or ww.ndim!=1 or not len(yy) or len(xx)!=len(yy) or len(yy)!=len(ww):
        raise ValueError('Explicit aligned X, y and weight vectors are required.')
    if xx.shape[1]!=len(reference.feature_names) or xx.shape[1]!=reference.tail.n_features_in_:
        raise ValueError('Training feature width differs from the reference.')
    if not (np.isfinite(xx).all() and np.isfinite(yy).all() and np.isfinite(ww).all()) or (ww<0).any() or ww.sum()<=0:
        raise ValueError('Finite training arrays and nonnegative positive-mass weights are required.')
    before=_hash(reference);base_hash=_hash(reference.base);gate_hash=_hash(reference.gate)
    inputs={key:_array_sha256(value) for key,value in [('x',x),('y',y),('sample_weight',weights)]}
    params=deepcopy(original);params['loss']=AsymmetricHalfSquaredError(under_penalty)
    tail=HistGradientBoostingRegressor(**params)
    tail.fit(x,y,sample_weight=weights)
    new=with_asymmetric_tail(reference,tail)
    assert _hash(reference)==before and _hash(new.base)==base_hash and _hash(new.gate)==gate_hash
    assert new.base is reference.base and new.gate is reference.gate
    assert inputs=={key:_array_sha256(value) for key,value in [('x',x),('y',y),('sample_weight',weights)]}
    serialized=deepcopy(original);serialized['loss']=tail.loss.metadata()
    audit=dict(changed_params=['loss'],params_checked=True,reference_tail_params=deepcopy(original),
               asymmetric_tail_params=serialized,loss_metadata=tail.loss.metadata(),quantile_still_none=True,
               random_state_preserved=True,actual_new_tail_fits=1,new_base_fits=0,new_gate_fits=0,
               base_shared=True,gate_shared=True,base_shared_hash=base_hash,gate_shared_hash=gate_hash,
               reference_composite_hash_before=before,reference_composite_hash_after=_hash(reference),
               original_spec_unchanged=True,feature_names=list(reference.feature_names),
               training_array_sha256=inputs,n_training_rows=int(len(yy)),n_features=int(xx.shape[1]),
               sample_weight_total=float(ww.sum()),sample_weight_minimum=float(ww.min()),sample_weight_maximum=float(ww.max()),
               weights_passed_unchanged=True,no_training_weight_renormalization=True,inference_uses_X_only=True,
               hash_algorithm='joblib content SHA1')
    return new,audit
