"""Frozen components plus a replaced rise learner or the fixed tail-only rule."""
from dataclasses import dataclass
import numpy as np
from peak_rise_process_models_20261016 import _verified_load


@dataclass
class AffineCompositionComposite:
    source_path:str
    source_sha256:str
    rise_path:str
    rise_sha256:str
    feature_names:list
    base_names:list
    mode:str
    tail_only:bool=False

    @property
    def reference(self):return _verified_load(self.source_path,self.source_sha256)['model']
    @property
    def rise(self):return _verified_load(self.rise_path,self.rise_sha256)
    @property
    def spec(self):return self.reference.spec

    def predict_details(self,x):
        x=np.asarray(x,dtype=float)
        if x.ndim!=2 or x.shape[1]!=38 or len(self.feature_names)!=38 or not np.isfinite(x).all():
            raise ValueError('Expected finite original38 input')
        d=self.reference.predict_details(x)
        source_mix=d['mixing_fraction'].copy();source_up=d['raw_rise_magnitude'].copy()
        p=d['rise_probability'];base=d['base_prediction'];down=d['nonrise_magnitude']
        m=np.ones(len(x)) if self.tail_only else source_mix
        lag=x[:,self.base_names.index('PM25_lag1')]
        raw_up=self.rise.predict(x);up=np.maximum(0.,raw_up)
        unbounded=lag+p*up-(1-p)*down;tail=np.maximum(0.,unbounded)
        prediction=base+m*(tail-base)
        a=(1-m)*base+m*(lag-(1-p)*down);k=m*p
        raw=lag+p*raw_up-(1-p)*d['raw_nonrise_magnitude']
        d.update(predicted_pm25=prediction,tail_prediction=tail,
            raw_tail_prediction=raw,raw_phase_tail_prediction=raw,phase_tail_prediction=tail,
            raw_rise_magnitude=raw_up,rise_magnitude=up,rise_floor_applied=raw_up<0,
            mixing_fraction=m,source_mixing_fraction=source_mix,phase_weight_used=p.copy(),
            source_density_raw_rise_magnitude=source_up,rise_learner_prediction=raw_up,
            implied_rise_endpoint=lag+raw_up,affine_offset=a,affine_coefficient=k,
            affine_unclipped_prediction=a+k*raw_up,
            rise_clip_concentration_change=k*(up-raw_up),
            predicted_tail_increment=tail-lag,phase_predicted_increment=tail-lag,
            phase_q75_prediction=prediction,correction_weight=np.ones(len(x)),
            correction_before_shrink=prediction-d['original_prediction'],
            correction_after_shrink=prediction-d['original_prediction'],
            tail_floor_applied=np.zeros(len(x),dtype=bool),phase_tail_floor_applied=unbounded<0)
        np.testing.assert_allclose(prediction,a+k*up,rtol=1e-13,atol=1e-12)
        if not np.isfinite(prediction).all() or (prediction<0).any():raise ValueError('Invalid final concentration')
        return d

    def predict(self,x):return self.predict_details(x)['predicted_pm25']
    def predict_components(self,x):
        d=self.predict_details(x)
        return tuple(d[k] for k in ('predicted_pm25','base_prediction','tail_prediction','gate_probability','mixing_fraction'))
