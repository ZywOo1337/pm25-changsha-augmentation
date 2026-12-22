"""Process inputs affect the phase classifier only; original experts see 26."""
from dataclasses import dataclass
import numpy as np


@dataclass
class ProcessPhaseComposite:
    reference: object
    classifier: object
    feature_names: list
    base_names: list
    mode: str

    @property
    def spec(self):return self.reference.spec

    def predict_details(self,x):
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=len(self.feature_names) or not np.isfinite(x).all():
            raise ValueError('Expected finite process38 input')
        x26=x[:,:len(self.base_names)]
        if self.mode in ('original_hgb','phase_mse','rise_q75','rise_fast4'):
            return self.reference.predict_details(x26)
        if self.mode not in ('q75_process_phase','old_phase_guarded','process_guarded'):
            raise ValueError(self.mode)
        d=self.reference.predict_details(x26)
        oldp=d['rise_probability'].copy();oldq=d['predicted_pm25'].copy()
        p=oldp if self.mode=='old_phase_guarded' else self.classifier.predict_proba(x)[:,1]
        lag=x26[:,self.base_names.index('PM25_lag1')]
        up,down=d['rise_magnitude'],d['nonrise_magnitude']
        raw=lag+p*d['raw_rise_magnitude']-(1-p)*d['raw_nonrise_magnitude']
        tail=np.maximum(0.,lag+p*up-(1-p)*down)
        q=d['base_prediction']+d['mixing_fraction']*(tail-d['base_prediction'])
        guarded=self.mode in ('old_phase_guarded','process_guarded')
        weight=p if guarded else np.ones(len(x))
        original=d['original_prediction']
        prediction=original+weight*(q-original) if guarded else q
        old_tail=self.reference.original.tail.predict(x26)
        effective_tail=old_tail+weight*(tail-old_tail) if guarded else tail
        effective_raw=old_tail+weight*(raw-old_tail) if guarded else raw
        d.update(predicted_pm25=prediction,tail_prediction=effective_tail,
            raw_tail_prediction=effective_raw,raw_phase_tail_prediction=raw,phase_tail_prediction=tail,
            rise_probability=p,reference_rise_probability=oldp,
            reference_q75_prediction=oldq,phase_q75_prediction=q,
            correction_weight=weight,correction_before_shrink=q-original,
            correction_after_shrink=prediction-original,
            phase_class_prediction=p>=.5,predicted_tail_increment=effective_tail-lag,
            phase_predicted_increment=tail-lag,
            tail_floor_applied=np.zeros(len(x),bool),phase_tail_floor_applied=(lag+p*up-(1-p)*down)<0,
            original_tail_prediction=old_tail)
        if not (np.isfinite(prediction).all() and (prediction>=0).all()):
            raise ValueError('Invalid concentration prediction')
        return d

    def predict_components(self,x):
        d=self.predict_details(x)
        return tuple(d[k] for k in ('predicted_pm25','base_prediction','tail_prediction','gate_probability','mixing_fraction'))

    def predict(self,x):return self.predict_details(x)['predicted_pm25']
