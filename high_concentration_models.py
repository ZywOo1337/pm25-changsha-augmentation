"""Serializable high-concentration regression composites; inference uses X only."""
from dataclasses import dataclass
import numpy as np


@dataclass
class ConcentrationRegressor:
    base: object
    tail: object
    gate: object
    spec: dict
    feature_names: list

    def predict_components(self, x):
        base = self.base.predict(x)
        tail = base if self.tail is None else self.tail.predict(x)
        if self.spec['mode'] == 'gate':
            probability = self.gate.predict_proba(x)[:, 1]
            fraction = probability ** self.spec['power']
        else:
            probability = np.zeros(len(x))
            fraction = np.full(len(x), self.spec.get('alpha', 0.))
        if self.spec['mode'] == 'weighted':
            fraction = np.ones(len(x))
            prediction = tail
        elif self.spec['mode'] in ['blend', 'gate']:
            prediction = base + fraction * (tail-base)
        else:
            prediction = base
        return prediction, base, tail, probability, fraction

    def predict(self, x):
        return self.predict_components(x)[0]


def raw_tail_weights(y, scheme):
    y = np.asarray(y, dtype=float)
    if scheme == 'unit':
        return np.ones(len(y))
    if scheme.startswith('flat_'):
        factor = float(scheme.split('_')[1])
        return np.where(y>75., factor, 1.)
    if scheme.startswith('tiered_'):
        factor = float(scheme.split('_')[1])
        return np.select([y>150., y>115., y>75.], [factor*4, factor*2, factor], default=1.)
    raise ValueError(scheme)


def candidate_specs():
    specs = [dict(id='unweighted', mode='base', scheme='unit')]
    for scheme in ['flat_2', 'flat_4', 'flat_8', 'tiered_2', 'tiered_4']:
        specs.append(dict(id=scheme, mode='weighted', scheme=scheme))
    for scheme in ['flat_4', 'flat_8']:
        for alpha in [.25, .5]:
            specs.append(dict(id=f'blend_{scheme}_a{alpha:g}', mode='blend', scheme=scheme, alpha=alpha))
        for power in [1., 2.]:
            specs.append(dict(id=f'gate_{scheme}_p{power:g}', mode='gate', scheme=scheme, power=power))
    return specs
