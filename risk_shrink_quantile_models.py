"""Frozen prediction policies: inputs contain features only, never outcomes."""
from dataclasses import dataclass
import numpy as np


@dataclass
class RiskShrunkQuantilePair:
    mse: object
    quantile: object
    risk: object
    feature_names: list

    def predict_components(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(self.feature_names):
            raise ValueError('Unexpected feature shape')
        original = self.mse.predict(x)
        quantile = self.quantile.predict(x)
        risk = self.risk.predict_proba(x)[:, 1]
        if not (np.isfinite(original).all() and np.isfinite(quantile).all()
                and np.isfinite(risk).all() and ((0 <= risk) & (risk <= 1)).all()):
            raise ValueError('Nonfinite predictions or invalid risk scores')
        return original, quantile, risk

    def predict(self, x, power):
        if power not in (1, 2):
            raise ValueError('Only the two prespecified policies are supported')
        original, quantile, risk = self.predict_components(x)
        return original + risk ** power * (quantile - original)
