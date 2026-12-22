"""No-fit interface and source-weight checks for the fixed q75 tail helper."""
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
import hashlib
import json
from datetime import datetime,timezone,timedelta
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import run_experiment  # sklearn before torch via the source banks.
import quantile_tail_models as q
import run_high_concentration_optimization as source
import run_temporal_consistency_gan as temporal
import numpy as np
import joblib
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/quantile_tail_optimization_20261014/diagnostics'


def main():
    real_y=np.array([10.,20.,35.,40.,75.,76.]);fake_y=np.array([150.,220.])
    raw=np.where(real_y>75.,8.,1.);expected=np.r_[raw/raw.mean(),[.25,.25]]
    placeholder=SimpleNamespace(real_y=real_y,n_generated=2,synthetic_weight=.25)
    np.testing.assert_array_equal(source.FitBank.weights(placeholder,'flat_8'),expected)
    np.testing.assert_array_equal(temporal.FlexibleBank.weights(placeholder,'flat_8'),expected)
    assert expected[:6].sum()==6. and np.array_equal(expected[6:],np.array([.25,.25]))
    x=np.arange(8*26,dtype=float).reshape(8,26)/10.;y=np.r_[real_y,fake_y]
    inputs=[value.copy() for value in (x,y,expected)]
    calls=[];records=[];source_hashes={}
    def intercepted_fit(estimator,xx,yy,sample_weight):
        assert xx is x and yy is y and sample_weight is expected
        assert estimator.loss=='quantile' and estimator.quantile==.75
        estimator.n_features_in_=26  # fitted marker only; no trees are trained.
        calls.append(estimator)
        return estimator
    def intercepted_prediction(estimator,xx):
        return np.full(len(xx),13. if estimator.loss=='quantile' else 7.)
    for fold in source.FOLDS:
        for seed in source.SEEDS:
            for arm in ['real_only','bootstrap','original_direction']:
                path=source.OUT/f'fold_{fold}'/f'seed_{seed}'/'environment_history_26'/arm/'guarded/predictor.joblib'
                source_hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
                reference=joblib.load(path)['model'];before=joblib.hash(reference)
                with patch.object(HistGradientBoostingRegressor,'fit',intercepted_fit):
                    result,audit=q.fit_quantile_tail(reference,x,y,expected)
                assert audit['changed_params']==['loss','quantile'] and audit['params_checked']
                assert result.base is reference.base and result.gate is reference.gate
                assert result.tail is calls[-1] and result.tail is not reference.tail
                assert result.spec==reference.spec and result.spec is not reference.spec
                assert result.feature_names==reference.feature_names and result.feature_names is not reference.feature_names
                assert joblib.hash(reference)==before
                assert result.tail.random_state==reference.tail.random_state
                if arm=='real_only':assert reference.tail.random_state==42
                count=len(calls)
                second=q.with_quantile_tail(reference,result.tail)
                assert len(calls)==count and second.tail is result.tail and second.base is reference.base
                with patch.object(HistGradientBoostingRegressor,'predict',intercepted_prediction):
                    p,base,tail,probability,fraction=result.predict_components(x)
                    np.testing.assert_array_equal(base,np.full(8,7.));np.testing.assert_array_equal(tail,np.full(8,13.))
                    np.testing.assert_array_equal(p,base+fraction*(tail-base))
                    if reference.spec['mode']=='gate':np.testing.assert_array_equal(probability,reference.gate.predict_proba(x)[:,1])
                for original,after in zip(inputs,(x,y,expected)):np.testing.assert_array_equal(original,after)
                records.append(dict(fold=fold,seed_label=seed,arm=arm,actual_reference_seed=reference.tail.random_state,
                                    params_checked=True,changed_params=audit['changed_params'],base_gate_shared=True,
                                    reference_unchanged=True,explicit_weights_passed_by_identity=True))
    assert len(calls)==27
    for bad in [None,expected[:-1],-expected,np.zeros(8)]:
        with patch.object(HistGradientBoostingRegressor,'fit',side_effect=AssertionError('Invalid inputs reached fit')):
            try:q.fit_quantile_tail(reference,x,y,bad)
            except ValueError:pass
            else:raise AssertionError('Invalid weights were not rejected')
    for badq in [.5,1.,float('nan')]:
        try:q.fit_quantile_tail(reference,x,y,expected,quantile=badq)
        except ValueError:pass
        else:raise AssertionError('The fixed quantile guard failed')
    candidate=HistGradientBoostingRegressor(**q.quantile_tail_parameters(reference.tail));candidate.n_features_in_=26
    candidate.random_state=999
    try:q.with_quantile_tail(reference,candidate)
    except AssertionError:pass
    else:raise AssertionError('An extra random_state parameter change was accepted')
    before=joblib.hash(reference)
    try:q.fit_quantile_tail(replace(reference,tail=None),x,y,expected)
    except ValueError:pass
    else:raise AssertionError('An inactive tail was accepted')
    assert joblib.hash(reference)==before
    assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest for path,digest in source_hashes.items())
    OUT.mkdir(parents=True,exist_ok=True)
    report=dict(passed=True,verified_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),sklearn_version=sklearn.__version__,
                source_sha256=source_hashes,module_sha256=hashlib.sha256((ROOT/'quantile_tail_models.py').read_bytes()).hexdigest(),
                helper_fit_calls_intercepted=27,actual_new_estimator_fits=0,new_gate_fits=0,no_full_experiment_run=True,
                all_original_sources_unchanged=True,records=records,
                weight_audit=dict(real_scheme='flat_8',real_mean=float(expected[:6].mean()),real_weight_total=float(expected[:6].sum()),
                                  generated_each_row_weight=.25,generated_weight_total=float(expected[6:].sum()),
                                  synthetic_high_targets_not_given_extra_tail_multiplier=True),
                fixed_quantile_guard=True,parameter_drift_rejected=True,invalid_weights_rejected=True,
                old_seed42_real_only_repeated_seed_labels_preserved=True,
                routing_formula_and_same_gate_checked=True,tail_shared_across_additional_routes_without_fit=True,
                official_api_reference='https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html')
    (OUT/'interface_weight_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(dict(passed=True,reference_templates=27,actual_new_estimator_fits=0),ensure_ascii=False))


if __name__=='__main__':
    with threadpool_limits(limits=4):main()
