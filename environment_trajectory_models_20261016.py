"""Replace only selected rising/phase inputs; all other components stay frozen."""
from dataclasses import dataclass
import numpy as np
from peak_rise_process_models_20261016 import _verified_load


@dataclass
class EnvironmentalTrajectoryComposite:
    source_path: str
    source_sha256: str
    rise_path: str
    rise_sha256: str
    phase_path: str | None
    phase_sha256: str | None
    feature_names: list
    base_names: list
    mode: str
    encoding: str
    use_new_rise: bool
    use_new_phase: bool

    @property
    def reference(self):
        return _verified_load(self.source_path,self.source_sha256)['model']

    @property
    def rise(self):
        return _verified_load(self.rise_path,self.rise_sha256)

    @property
    def phase(self):
        return None if self.phase_path is None else _verified_load(self.phase_path,self.phase_sha256)

    @property
    def spec(self):
        return self.reference.spec

    def predict_details(self,x):
        x=np.asarray(x,dtype=float)
        if x.ndim!=2 or x.shape[1]!=len(self.feature_names) or not np.isfinite(x).all():
            raise ValueError('Expected finite declared trajectory inputs')
        if self.encoding not in ('baseline','stats','raw'):
            raise ValueError('Unknown fixed encoding')
        expected={'baseline':38,'stats':71,'raw':157}[self.encoding]
        if x.shape[1]!=expected or bool(self.phase_path)!=self.use_new_phase:
            raise ValueError('Inconsistent trajectory method')
        d=self.reference.predict_details(x[:,:38])
        source_p=d['rise_probability'].copy()
        source_up=d['raw_rise_magnitude'].copy()
        p=self.phase.predict_proba(x)[:,1] if self.use_new_phase else source_p
        raw_up=self.rise.predict(x if self.use_new_rise else x[:,:38])
        up=np.maximum(0.,raw_up)
        lag=x[:,self.base_names.index('PM25_lag1')]
        raw=lag+p*raw_up-(1.-p)*d['raw_nonrise_magnitude']
        unbounded=lag+p*up-(1.-p)*d['nonrise_magnitude']
        tail=np.maximum(0.,unbounded)
        prediction=d['base_prediction']+d['mixing_fraction']*(tail-d['base_prediction'])
        d.update(predicted_pm25=prediction,tail_prediction=tail,
            raw_tail_prediction=raw,raw_phase_tail_prediction=raw,phase_tail_prediction=tail,
            raw_rise_magnitude=raw_up,rise_magnitude=up,rise_floor_applied=raw_up<0,
            rise_probability=p,phase_class_prediction=p>=.5,phase_weight_used=p.copy(),
            source_process_rise_probability=source_p,
            source_density_raw_rise_magnitude=source_up,
            predicted_tail_increment=tail-lag,phase_predicted_increment=tail-lag,
            phase_q75_prediction=prediction,correction_weight=np.ones(len(x)),
            correction_before_shrink=prediction-d['original_prediction'],
            correction_after_shrink=prediction-d['original_prediction'],
            tail_floor_applied=np.zeros(len(x),dtype=bool),phase_tail_floor_applied=unbounded<0)
        if not np.isfinite(prediction).all() or (prediction<0).any():
            raise ValueError('Invalid concentration prediction')
        return d

    def predict(self,x):
        return self.predict_details(x)['predicted_pm25']

    def predict_components(self,x):
        d=self.predict_details(x)
        return tuple(d[k] for k in ('predicted_pm25','base_prediction','tail_prediction','gate_probability','mixing_fraction'))
