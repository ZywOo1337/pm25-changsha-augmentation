"""Source-referenced rise-feature/quantile and fixed phase-routing comparisons.

Models depend on the immutable source paths recorded with SHA256 values. The
module cache is deliberately not serialized; these are not portable standalone
models. Hard routing is a fixed decision rule, not probability calibration.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import hashlib
import joblib
import numpy as np


@lru_cache(maxsize=8)
def _verified_load(path, digest):
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('Referenced source SHA256 mismatch: ' + str(path))
    return joblib.load(path)


@dataclass
class FrozenPredictorReference:
    source_path: str
    source_sha256: str
    feature_names: list
    base_names: list
    mode: str = 'original_hgb'

    @property
    def reference(self):
        return _verified_load(self.source_path, self.source_sha256)['model']

    @property
    def spec(self):
        return self.reference.spec

    def predict_details(self, x):
        return self.reference.predict_details(x)

    def predict_components(self, x):
        d = self.predict_details(x)
        return tuple(d[k] for k in ('predicted_pm25', 'base_prediction',
            'tail_prediction', 'gate_probability', 'mixing_fraction'))

    def predict(self, x):
        return self.predict_details(x)['predicted_pm25']


@dataclass
class PeakRiseProcessComposite:
    source_path: str
    source_sha256: str
    rise_path: str
    rise_sha256: str
    feature_names: list
    base_names: list
    mode: str
    dimension: int
    quantile: float
    route: str

    @property
    def reference(self):
        """The exact saved DensityRiseComposite; its .reference is process38."""
        return _verified_load(self.source_path, self.source_sha256)['model']

    @property
    def rise(self):
        return _verified_load(self.rise_path, self.rise_sha256)

    @property
    def spec(self):
        return self.reference.spec

    def predict_details(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(self.feature_names) or not np.isfinite(x).all():
            raise ValueError('Expected finite process38 inputs')
        if self.dimension not in (26, 38) or self.route not in ('soft', 'hard'):
            raise ValueError('Invalid fixed feature/route cell')
        if self.quantile not in (.75, .90):
            raise ValueError('Invalid pre-frozen rise quantile')
        d = self.reference.predict_details(x)
        source_raw_rise = d['raw_rise_magnitude'].copy()
        p = d['rise_probability'].copy()
        r = p if self.route == 'soft' else (p >= .5).astype(float)
        lag = x[:, self.base_names.index('PM25_lag1')]
        raw_rise = self.rise.predict(x[:, :self.dimension])
        up = np.maximum(0., raw_rise)
        raw = lag + r * raw_rise - (1. - r) * d['raw_nonrise_magnitude']
        unbounded_tail = lag + r * up - (1. - r) * d['nonrise_magnitude']
        tail = np.maximum(0., unbounded_tail)
        prediction = d['base_prediction'] + d['mixing_fraction'] * (tail - d['base_prediction'])
        d.update(predicted_pm25=prediction, tail_prediction=tail,
            raw_tail_prediction=raw, raw_phase_tail_prediction=raw,
            phase_tail_prediction=tail, raw_rise_magnitude=raw_rise,
            rise_magnitude=up, rise_floor_applied=raw_rise < 0,
            predicted_tail_increment=tail-lag, phase_predicted_increment=tail-lag,
            phase_q75_prediction=prediction, correction_weight=np.ones(len(x)),
            correction_before_shrink=prediction-d['original_prediction'],
            correction_after_shrink=prediction-d['original_prediction'],
            tail_floor_applied=np.zeros(len(x), dtype=bool),
            phase_tail_floor_applied=unbounded_tail < 0,
            rise_probability=p, phase_weight_used=r,
            source_density_raw_rise_magnitude=source_raw_rise)
        if not np.isfinite(prediction).all() or (prediction < 0).any():
            raise ValueError('Invalid concentration prediction')
        return d

    def predict_components(self, x):
        d = self.predict_details(x)
        return tuple(d[k] for k in ('predicted_pm25', 'base_prediction',
            'tail_prediction', 'gate_probability', 'mixing_fraction'))

    def predict(self, x):
        return self.predict_details(x)['predicted_pm25']
