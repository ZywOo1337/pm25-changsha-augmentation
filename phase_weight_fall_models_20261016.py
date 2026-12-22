"""Separate phase weighting from nonrise process inputs; frozen rise anchors."""
from dataclasses import dataclass
import numpy as np


@dataclass
class PhaseWeightFallComposite:
    reference: object
    component: object
    feature_names: list
    component_kind: str
    mode: str

    @property
    def spec(self):
        return self.reference.spec

    def predict_details(self, x):
        x = np.asarray(x, float)
        if x.ndim != 2 or x.shape[1] != len(self.feature_names) or not np.isfinite(x).all():
            raise ValueError('Finite process38 inputs required')
        d = self.reference.predict_details(x)
        lag = x[:, self.feature_names.index('PM25_lag1')]
        old_prediction = d['predicted_pm25'].copy()
        old_nonrise = d['raw_nonrise_magnitude'].copy()
        old_probability = d['rise_probability'].copy()
        if self.component_kind == 'natural_phase_38':
            p = self.component.predict_proba(x)[:, 1]
            raw_down = old_nonrise
        elif self.component_kind == 'nonrise_mse_38':
            p = old_probability
            raw_down = self.component.predict(x)
        else:
            raise ValueError(self.component_kind)
        down = np.clip(raw_down, 0., lag)
        raw = lag + p*d['raw_rise_magnitude'] - (1-p)*raw_down
        unbounded = lag + p*d['rise_magnitude'] - (1-p)*down
        tail = np.maximum(0., unbounded)
        prediction = d['base_prediction'] + d['mixing_fraction']*(tail-d['base_prediction'])
        d.update(predicted_pm25=prediction, tail_prediction=tail, raw_tail_prediction=raw,
                 raw_phase_tail_prediction=raw, phase_tail_prediction=tail,
                 raw_nonrise_magnitude=raw_down, nonrise_magnitude=down,
                 rise_probability=p, phase_class_prediction=p >= .5,
                 nonrise_floor_applied=raw_down < 0, nonrise_upper_applied=raw_down > lag,
                 predicted_tail_increment=tail-lag, phase_predicted_increment=tail-lag,
                 phase_q75_prediction=prediction,
                 correction_before_shrink=prediction-d['original_prediction'],
                 correction_after_shrink=prediction-d['original_prediction'],
                 phase_tail_floor_applied=unbounded < 0,
                 frozen_anchor_prediction=old_prediction,
                 frozen_anchor_raw_nonrise_magnitude=old_nonrise,
                 frozen_anchor_rise_probability=old_probability)
        if not np.isfinite(prediction).all() or (prediction < 0).any():
            raise ValueError('Invalid predicted concentration')
        return d

    def predict_components(self, x):
        d = self.predict_details(x)
        return tuple(d[name] for name in ('predicted_pm25', 'base_prediction', 'tail_prediction',
                                          'gate_probability', 'mixing_fraction'))

    def predict(self, x):
        return self.predict_details(x)['predicted_pm25']
