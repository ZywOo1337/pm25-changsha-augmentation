"""Frozen process phase composite with only a new rising amplitude learner.

The reflected continuous KDE is LDS-inspired, not DIR's histogram LDS or FDS.
No fitting occurs at import time. Weight multipliers are relative, not absolute.
"""
from dataclasses import dataclass
import numpy as np


def reflected_density(points, lower, bandwidth=20.):
    """Self-inclusive product Gaussian KDE, reflecting lower boundaries only."""
    z = np.asarray(points, dtype=float)
    lower = np.asarray(lower, dtype=float)
    if z.ndim != 2 or len(z) == 0 or lower.shape != (z.shape[1],):
        raise ValueError('Expected nonempty n by d points and one lower bound per axis')
    if not np.isfinite(z).all() or not np.isfinite(lower).all() or (z < lower).any() or bandwidth <= 0:
        raise ValueError('Invalid lower-reflected density support')
    kernel = np.ones((len(z), len(z)), dtype=float)
    normalizer = np.sqrt(2. * np.pi)
    for axis, bound in enumerate(lower):
        left = z[:, axis, None]
        right = z[None, :, axis]
        direct = (left - right) / bandwidth
        reflected = (left + right - 2. * bound) / bandwidth
        kernel *= (np.exp(-.5 * direct ** 2) + np.exp(-.5 * reflected ** 2)) / normalizer
    density = kernel.sum(axis=1) / (len(z) * bandwidth ** z.shape[1])
    if not np.isfinite(density).all() or (density <= 0).any():
        raise ValueError('Nonpositive density')
    return density


def mass_preserving_multipliers(density, original_weights):
    """100-step deterministic bisection for sum(w*clip(c*r,.25,4))=sum(w)."""
    density = np.asarray(density, dtype=float)
    w = np.asarray(original_weights, dtype=float)
    if density.ndim != 1 or density.shape != w.shape or len(w) == 0:
        raise ValueError('Expected nonempty paired density and weights')
    if not np.isfinite(density).all() or not np.isfinite(w).all() or (density <= 0).any() or (w <= 0).any():
        raise ValueError('Positive finite density and weights required')
    inverse_sqrt = density ** -.5
    target = float(w.sum())
    lo, hi = 0., float(4. / inverse_sqrt.min())
    for _ in range(100):
        middle = (lo + hi) / 2.
        mass = float(np.sum(w * np.clip(middle * inverse_sqrt, .25, 4.)))
        if mass < target:
            lo = middle
        else:
            hi = middle
    constant = (lo + hi) / 2.
    factors = np.clip(constant * inverse_sqrt, .25, 4.)
    np.testing.assert_allclose(np.sum(w * factors), target, rtol=1e-13, atol=1e-12)
    return factors, inverse_sqrt, constant


@dataclass
class DensityRiseComposite:
    reference: object
    rise: object
    feature_names: list
    base_names: list
    mode: str

    @property
    def spec(self):
        return self.reference.spec

    def predict_details(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(self.feature_names) or not np.isfinite(x).all():
            raise ValueError('Expected finite process38 inputs')
        if self.mode not in ('density_y_q75', 'density_y_delta_q75'):
            raise ValueError(self.mode)
        d = self.reference.predict_details(x)
        x26 = x[:, :len(self.base_names)]
        lag = x26[:, self.base_names.index('PM25_lag1')]
        p = d['rise_probability']
        old_rise = d['raw_rise_magnitude'].copy()
        raw_rise = self.rise.predict(x26)
        up = np.maximum(0., raw_rise)
        raw = lag + p * raw_rise - (1. - p) * d['raw_nonrise_magnitude']
        unbounded_tail = lag + p * up - (1. - p) * d['nonrise_magnitude']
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
                 frozen_q75_raw_rise_magnitude=old_rise)
        if not np.isfinite(prediction).all() or (prediction < 0).any():
            raise ValueError('Invalid predicted concentration')
        return d

    def predict_components(self, x):
        d = self.predict_details(x)
        return tuple(d[k] for k in ('predicted_pm25', 'base_prediction', 'tail_prediction',
                                   'gate_probability', 'mixing_fraction'))

    def predict(self, x):
        return self.predict_details(x)['predicted_pm25']
