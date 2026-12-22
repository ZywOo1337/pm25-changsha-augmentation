"""Tail-only changes to the rising magnitude; inference remains input-only."""
from dataclasses import dataclass
import numpy as np


@dataclass
class RiseAmplitudeComposite:
    original: object
    phase_tail: object
    feature_names: list
    mode: str

    @property
    def spec(self):
        return self.original.spec

    def predict_details(self, x):
        x=np.asarray(x,float)
        if self.mode not in ('original_hgb','phase_mse','rise_q75','rise_fast4'):
            raise ValueError(self.mode)
        original,base,old_tail,gate,fraction=self.original.predict_components(x)
        if self.mode=='original_hgb':
            details=dict(tail_prediction=old_tail,raw_tail_prediction=old_tail,
                         tail_floor_applied=np.zeros(len(x),bool))
            prediction=original
        else:
            details=self.phase_tail.predict_details(x)
            prediction=base+fraction*(details['tail_prediction']-base)
        details.update(predicted_pm25=prediction,original_prediction=original,
                       base_prediction=base,gate_probability=gate,mixing_fraction=fraction)
        return details

    def predict_components(self,x):
        d=self.predict_details(x)
        return tuple(d[k] for k in ('predicted_pm25','base_prediction','tail_prediction','gate_probability','mixing_fraction'))

    def predict(self,x):
        return self.predict_details(x)['predicted_pm25']
