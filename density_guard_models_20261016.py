"""Zero-fit signed shrinkage of a frozen density-rise prediction."""
from dataclasses import dataclass
import numpy as np


@dataclass
class DensityGuardComposite:
    reference: object
    feature_names: list
    mode: str = 'density_guarded'

    @property
    def spec(self):
        return self.reference.spec

    def predict_details(self, x):
        x=np.asarray(x,float)
        d=self.reference.predict_details(x)
        score=d['rise_probability']; original=d['original_prediction']; density=d['predicted_pm25'].copy()
        prediction=original+score*(density-original)
        original_tail=d['original_tail_prediction']
        effective=original_tail+score*(d['tail_prediction']-original_tail)
        raw=original_tail+score*(d['raw_tail_prediction']-original_tail)
        lag=x[:,self.feature_names.index('PM25_lag1')]
        d.update(predicted_pm25=prediction,tail_prediction=effective,raw_tail_prediction=raw,
                 correction_weight=score,correction_before_shrink=density-original,
                 correction_after_shrink=prediction-original,predicted_tail_increment=effective-lag,
                 density_prediction_before_shrink=density)
        if not np.isfinite(prediction).all() or (prediction<0).any():
            raise ValueError('Invalid convex shrinkage')
        return d

    def predict(self,x):
        return self.predict_details(x)['predicted_pm25']

    def predict_components(self,x):
        d=self.predict_details(x)
        return tuple(d[k] for k in ('predicted_pm25','base_prediction','tail_prediction','gate_probability','mixing_fraction'))
