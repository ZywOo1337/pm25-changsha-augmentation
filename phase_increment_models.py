"""Input-only increment estimators with explicit concentration positivity.

The phase classifier estimates a tail-weighted probability, not a calibrated
natural-frequency pollution probability. No observed current PM is used here.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class DeltaTail:
    learner: object
    lag_index: int

    def predict_details(self, x):
        x = np.asarray(x, float)
        if not np.isfinite(x).all() or (x[:, self.lag_index] < 0).any():
            raise ValueError('Finite features and nonnegative observed lag required')
        delta = self.learner.predict(x)
        raw = x[:, self.lag_index] + delta
        return dict(tail_prediction=np.maximum(0., raw), raw_tail_prediction=raw,
                    predicted_increment=delta, tail_floor_applied=raw < 0)

    def predict(self, x):
        return self.predict_details(x)['tail_prediction']


@dataclass
class PhaseIncrementTail:
    classifier: object
    rise: object
    nonrise: object
    lag_index: int

    def predict_details(self, x):
        x = np.asarray(x, float)
        lag = x[:, self.lag_index]
        if not np.isfinite(x).all() or (lag < 0).any():
            raise ValueError('Finite features and nonnegative observed lag required')
        probability = self.classifier.predict_proba(x)[:, 1]
        raw_rise, raw_fall = self.rise.predict(x), self.nonrise.predict(x)
        rise = np.maximum(0., raw_rise)
        fall = np.clip(raw_fall, 0., lag)
        raw = lag + probability * raw_rise - (1-probability) * raw_fall
        tail = lag + probability * rise - (1-probability) * fall
        assert np.isfinite(tail).all() and (tail >= -1e-12).all()
        return dict(tail_prediction=np.maximum(0., tail), raw_tail_prediction=raw,
                    rise_probability=probability, raw_rise_magnitude=raw_rise,
                    phase_class_prediction=probability >= .5,
                    predicted_tail_increment=tail-lag,
                    raw_nonrise_magnitude=raw_fall, rise_magnitude=rise,
                    nonrise_magnitude=fall, rise_floor_applied=raw_rise < 0,
                    nonrise_floor_applied=raw_fall < 0,
                    nonrise_upper_applied=raw_fall > lag,
                    tail_floor_applied=tail < 0)

    def predict(self, x):
        return self.predict_details(x)['tail_prediction']


@dataclass
class IncrementComposite:
    original: object
    tail: object
    feature_names: list
    mode: str

    @property
    def spec(self):
        return self.original.spec

    def predict_details(self, x):
        x = np.asarray(x, float)
        if self.mode not in ('original_hgb','delta_hgb','phase_increment'):
            raise ValueError(self.mode)
        original, base, old_tail, gate, fraction = self.original.predict_components(x)
        if self.mode == 'original_hgb':
            details = dict(tail_prediction=old_tail, raw_tail_prediction=old_tail,
                           tail_floor_applied=np.zeros(len(x), bool))
            prediction = original
        else:
            details = self.tail.predict_details(x)
            prediction = base + fraction * (details['tail_prediction']-base)
        details.update(predicted_pm25=prediction, original_prediction=original,
                       base_prediction=base, gate_probability=gate, mixing_fraction=fraction)
        return details

    def predict_components(self, x):
        details = self.predict_details(x)
        return tuple(details[key] for key in ('predicted_pm25','base_prediction',
                     'tail_prediction','gate_probability','mixing_fraction'))

    def predict(self, x):
        return self.predict_details(x)['predicted_pm25']
