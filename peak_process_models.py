"""Saved level/delta estimators. Routing and reconstruction use inputs only."""
from dataclasses import dataclass
import numpy as np


@dataclass
class ProcessRegressor:
    learner: object
    incumbent: object
    input_names: list
    learner_names: list
    incumbent_names: list
    target_kind: str
    alpha: float

    def predict_components(self, x):
        x = np.asarray(x, dtype=float)
        pos = {name:i for i,name in enumerate(self.input_names)}
        old = self.incumbent.predict(x[:,[pos[n] for n in self.incumbent_names]])
        if self.learner is None:
            raw = old.copy()
        else:
            raw = self.learner.predict(x[:,[pos[n] for n in self.learner_names]])
            if self.target_kind == 'delta':
                raw = raw + x[:,pos['PM25_lag1']]
        mixed = old + self.alpha*(raw-old)
        return np.maximum(mixed,0.), old, raw, mixed

    def predict(self, x):
        return self.predict_components(x)[0]
