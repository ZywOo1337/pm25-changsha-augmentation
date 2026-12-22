"""Mixing-layer proxy features and frozen-base/gate concentration wrappers."""
from dataclasses import dataclass
import numpy as np
import pandas as pd


def prefix_boundaries(prefix):
    dates = pd.to_datetime(prefix.date)
    heights = prefix.BLH.to_numpy(float)
    if len(prefix) < 8 or not dates.is_monotonic_increasing or not dates.diff().iloc[1:].eq(pd.Timedelta(days=1)).all():
        raise ValueError('Boundary metadata requires a complete daily real prefix')
    if not np.isfinite(heights).all() or (heights <= 0).any():
        raise ValueError('Real training-prefix heights must be finite and positive')
    floor = float(heights.min())
    ratios = np.maximum(heights[:-1], floor) / np.maximum(heights[1:], floor)
    return dict(height_floor=floor, ratio_min=float(ratios.min()), ratio_max=float(ratios.max()),
                training_start=str(dates.iloc[0].date()), training_end=str(dates.iloc[-1].date()),
                real_prefix_days=len(prefix), continuous_pair_count=len(prefix)-1,
                first_seven_context_days_included=True, only_real_prefix_used=True)


def mixing_features(raw, boundaries, base_names):
    raw = np.asarray(raw, dtype=float)
    if raw.ndim != 2 or raw.shape[1] != len(base_names)+1 or not np.isfinite(raw).all():
        raise ValueError('Expected finite original26 plus observed BLH_lag1')
    current, previous = raw[:, base_names.index('BLH')], raw[:, -1]
    past_pm = raw[:, base_names.index('PM25_lag1')]
    if (current < 0).any() or (previous < 0).any() or (past_pm < 0).any():
        raise ValueError('Negative height or historical concentration')
    floor = boundaries['height_floor']
    current_safe, previous_safe = np.maximum(current, floor), np.maximum(previous, floor)
    safe_ratio = previous_safe/current_safe
    ratio = np.clip(safe_ratio, boundaries['ratio_min'], boundaries['ratio_max'])
    raw_ratio = np.divide(previous, current, out=np.full(len(raw), np.nan), where=current > 0)
    log_ratio, proxy = -np.log(ratio), past_pm*ratio
    features = np.column_stack([raw[:, :len(base_names)], previous, log_ratio, proxy])
    assert np.isfinite(features).all()
    diagnostics = dict(current_BLH_raw=current, BLH_lag1=previous,
        current_height_floor_applied=current < floor, previous_height_floor_applied=previous < floor,
        raw_height_ratio=raw_ratio, raw_height_ratio_defined=current > 0,
        safe_height_ratio=safe_ratio, mixing_ratio=ratio,
        ratio_clip_low=safe_ratio < boundaries['ratio_min'], ratio_clip_high=safe_ratio > boundaries['ratio_max'],
        log_H_ratio=log_ratio, PM_dilution_proxy=proxy)
    return features, diagnostics


@dataclass
class MixingLayerRegressor:
    original: object
    tail: object
    boundaries: dict
    base_feature_names: list
    feature_names: list  # Raw inference input: old26 plus observed BLH_lag1.
    tail_feature_names: list  # Derived29, also used by fitted HGB.
    mode: str

    @property
    def spec(self):
        return self.original.spec

    def predict_details(self, raw):
        features, details = mixing_features(raw, self.boundaries, self.base_feature_names)
        original, base, old_tail, gate, fraction = self.original.predict_components(features[:, :len(self.base_feature_names)])
        if self.mode == 'original_hgb':
            raw_tail, tail, prediction = old_tail, old_tail, original
        elif self.mode == 'mixing_hgb':
            raw_tail = self.tail.predict(features)
            tail = np.maximum(0., raw_tail)
            prediction = base+fraction*(tail-base)
        elif self.mode in ('proxy_routed', 'proxy_unrouted'):
            raw_tail = details['PM_dilution_proxy']
            tail = raw_tail
            prediction = base+fraction*(tail-base) if self.mode == 'proxy_routed' else tail.copy()
        else:
            raise ValueError(self.mode)
        details.update(predicted_pm25=prediction, original_prediction=original,
                       base_prediction=base, tail_prediction=tail, raw_tail_prediction=raw_tail,
                       tail_floor_applied=(raw_tail < 0) if self.mode == 'mixing_hgb' else np.zeros(len(raw_tail), bool),
                       gate_probability=gate, mixing_fraction=fraction)
        return details

    def predict_components(self, raw):
        d = self.predict_details(raw)
        return tuple(d[name] for name in ('predicted_pm25','base_prediction','tail_prediction','gate_probability','mixing_fraction'))

    def predict(self, raw):
        return self.predict_details(raw)['predicted_pm25']
