"""Fixed rising-head target/input ablation, referencing immutable source models."""
from dataclasses import dataclass
import numpy as np
from peak_rise_process_models_20261016 import _verified_load


@dataclass
class RiseAnchorComposite:
    source_path: str
    source_sha256: str
    rise_path: str
    rise_sha256: str
    feature_names: list
    base_names: list
    columns: list
    target: str
    mode: str

    @property
    def reference(self):
        return _verified_load(self.source_path, self.source_sha256)['model']

    @property
    def rise(self):
        return _verified_load(self.rise_path, self.rise_sha256)

    @property
    def spec(self):
        return self.reference.spec

    def predict_details(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != 38 or not np.isfinite(x).all():
            raise ValueError('Expected finite process38 input')
        if self.target not in ('delta', 'endpoint'):
            raise ValueError('Invalid rising target')
        d = self.reference.predict_details(x)
        original_up = d['raw_rise_magnitude'].copy()
        lag = x[:, self.base_names.index('PM25_lag1')]
        learner_prediction = self.rise.predict(x[:, self.columns])
        raw_up = learner_prediction if self.target == 'delta' else learner_prediction - lag
        up = np.maximum(0., raw_up)
        p = d['rise_probability']
        unbounded_tail = lag + p * up - (1. - p) * d['nonrise_magnitude']
        tail = np.maximum(0., unbounded_tail)
        prediction = d['base_prediction'] + d['mixing_fraction'] * (tail - d['base_prediction'])
        raw = lag + p * raw_up - (1. - p) * d['raw_nonrise_magnitude']
        d.update(predicted_pm25=prediction, tail_prediction=tail,
            raw_tail_prediction=raw, raw_phase_tail_prediction=raw,
            phase_tail_prediction=tail, raw_rise_magnitude=raw_up,
            rise_magnitude=up, rise_floor_applied=raw_up < 0,
            predicted_tail_increment=tail-lag, phase_predicted_increment=tail-lag,
            phase_q75_prediction=prediction, correction_weight=np.ones(len(x)),
            correction_before_shrink=prediction-d['original_prediction'],
            correction_after_shrink=prediction-d['original_prediction'],
            tail_floor_applied=np.zeros(len(x), dtype=bool),
            phase_tail_floor_applied=unbounded_tail < 0,
            phase_weight_used=p.copy(), source_density_raw_rise_magnitude=original_up,
            rise_learner_prediction=learner_prediction,
            implied_rise_endpoint=lag+raw_up)
        if not np.isfinite(prediction).all() or (prediction < 0).any():
            raise ValueError('Invalid concentration prediction')
        return d

    def predict(self, x):
        return self.predict_details(x)['predicted_pm25']

    def predict_components(self, x):
        d = self.predict_details(x)
        return tuple(d[k] for k in ('predicted_pm25', 'base_prediction',
            'tail_prediction', 'gate_probability', 'mixing_fraction'))
