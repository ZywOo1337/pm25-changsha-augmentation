"""Log-growth rise target with frozen soft routing and source-referenced models.

This finite-model representation comparison adds no physical law or information.
The final routed prediction is not a calibrated conditional quantile.
"""
from dataclasses import dataclass
import numpy as np
from peak_rise_process_models_20261016 import _verified_load, FrozenPredictorReference


def log_growth_target(y, lag):
    y, lag = np.asarray(y,dtype=float), np.asarray(lag,dtype=float)
    if y.shape != lag.shape or not np.isfinite(y).all() or not np.isfinite(lag).all() or (y<0).any() or (lag<0).any():
        raise ValueError('Finite paired nonnegative y and lag required')
    return np.log1p(y)-np.log1p(lag)


def inverse_growth(g, lag):
    g, lag = np.asarray(g,dtype=float), np.asarray(lag,dtype=float)
    if g.shape != lag.shape or not np.isfinite(g).all() or not np.isfinite(lag).all() or (lag<0).any():
        raise ValueError('Finite paired log-growth and nonnegative lag required')
    with np.errstate(over='raise',invalid='raise'):
        result = (lag+1.)*np.expm1(g)
    if not np.isfinite(result).all():
        raise FloatingPointError('Nonfinite inverse log-growth; no silent clipping permitted')
    return result


@dataclass
class LogGrowthRiseComposite:
    source_path: str
    source_sha256: str
    rise_path: str
    rise_sha256: str
    feature_names: list
    base_names: list
    mode: str = 'log_growth_q75_38_soft'

    @property
    def reference(self):
        """Frozen absolute-delta q75/process38/soft source model."""
        return _verified_load(self.source_path,self.source_sha256)['model']

    @property
    def rise(self):
        return _verified_load(self.rise_path,self.rise_sha256)

    @property
    def spec(self):
        return self.reference.spec

    def predict_details(self,x):
        x=np.asarray(x,dtype=float)
        if x.ndim!=2 or x.shape[1]!=len(self.feature_names) or not np.isfinite(x).all():
            raise ValueError('Expected finite process38 inputs')
        d=self.reference.predict_details(x)
        reference_rise=d['raw_rise_magnitude'].copy()
        lag=x[:,self.base_names.index('PM25_lag1')]
        raw_g=self.rise.predict(x)
        g=np.maximum(0.,raw_g)
        raw_up=inverse_growth(raw_g,lag)
        up=inverse_growth(g,lag)
        p=d['rise_probability'].copy()
        np.testing.assert_array_equal(d['phase_weight_used'],p)
        raw_tail=lag+p*raw_up-(1-p)*d['raw_nonrise_magnitude']
        before_floor=lag+p*up-(1-p)*d['nonrise_magnitude']
        tail=np.maximum(0.,before_floor)
        prediction=d['base_prediction']+d['mixing_fraction']*(tail-d['base_prediction'])
        d.update(predicted_pm25=prediction,tail_prediction=tail,raw_tail_prediction=raw_tail,
            raw_phase_tail_prediction=raw_tail,phase_tail_prediction=tail,
            raw_log_growth=raw_g,log_growth=g,log_growth_floor_applied=raw_g<0,
            raw_rise_magnitude=raw_up,rise_magnitude=up,rise_floor_applied=raw_g<0,
            predicted_tail_increment=tail-lag,phase_predicted_increment=tail-lag,
            phase_q75_prediction=prediction,correction_weight=np.ones(len(x)),
            correction_before_shrink=prediction-d['original_prediction'],
            correction_after_shrink=prediction-d['original_prediction'],
            tail_floor_applied=np.zeros(len(x),dtype=bool),
            phase_tail_floor_applied=before_floor<0,phase_weight_used=p,
            reference_absolute_raw_rise_magnitude=reference_rise)
        if not np.isfinite(prediction).all() or (prediction<0).any():
            raise ValueError('Invalid concentration prediction')
        return d

    def predict_components(self,x):
        d=self.predict_details(x)
        return tuple(d[k] for k in ('predicted_pm25','base_prediction','tail_prediction',
            'gate_probability','mixing_fraction'))

    def predict(self,x):
        return self.predict_details(x)['predicted_pm25']
