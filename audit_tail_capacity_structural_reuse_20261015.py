"""Independent Cython-tree structural equality addendum. No model fitting."""
from pathlib import Path
import hashlib
import json
import run_experiment
import joblib
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits
import audit_quantile_tail_optimization as a

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/tail_capacity_20261015'
SOURCES={}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(path,composite=False):
    SOURCES[str(path)]=sha(path)
    value=joblib.load(path)
    forest=value['model'].tail if composite else value
    assert type(forest) is ExtraTreesRegressor and len(forest.estimators_)==256
    digest=hashlib.sha256(a.semantic_hash(forest).encode())
    for tree in forest.estimators_:
        # Generic object metadata cannot inspect Cython Tree internals. Hash
        # __getstate__ explicitly; semantic_hash treats structured-array fields
        # separately, so irrelevant record-padding bytes do not affect equality.
        state=tree.tree_.__getstate__()
        assert {'max_depth','node_count','nodes','values'}<=set(state)
        digest.update(a.semantic_hash(state).encode())
    return digest.hexdigest()


def run():
    main_path=OUT/'integrity_audit.json'
    original=sha(main_path)
    assert json.loads(main_path.read_text(encoding='utf-8'))['verified']
    candidate='extra_trees_leaf2'
    records=[]
    n_unique=0
    for year in [2018,2019,2020,2021]:
        folder=OUT/'inner'/f'year_{year}'
        source=folder/'fitted_tails'/candidate/'tail.joblib'
        expected=fingerprint(source)
        n_unique+=1
        for route in sorted(folder.glob('*/'+candidate+'/predictor.joblib')):
            actual=fingerprint(route,True)
            assert actual==expected,str(route)
            records.append(dict(stage='inner',year=year,route=route.parent.parent.name,
                fitted_tail=str(source),composite=str(route),canonical_all256tree_state_sha256=actual))
    for fold in ['main','historical_2020','historical_2021']:
        for arm in ['real_only','bootstrap','parent_epoch100']:
            for seed in [42,2026,3407]:
                folder=OUT/f'fold_{fold}'/f'seed_{seed}'/arm
                source_seed=42 if arm=='real_only' else seed
                source=OUT/f'fold_{fold}'/f'seed_{source_seed}'/arm/'fitted_tails'/candidate/'tail.joblib'
                expected=fingerprint(source)
                if not (arm=='real_only' and seed!=42):
                    n_unique+=1
                path=folder/candidate/'predictor.joblib'
                actual=fingerprint(path,True)
                assert actual==expected,str(path)
                records.append(dict(stage='outer',fold=fold,seed=seed,arm=arm,fit_source_seed=source_seed,
                    fitted_tail=str(source),composite=str(path),canonical_all256tree_state_sha256=actual))
    assert n_unique==25 and len(records)==32
    assert sha(main_path)==original
    assert all(sha(path)==digest for path,digest in SOURCES.items())
    result=dict(verified=True,status='passed',new_model_fits=0,unique_fitted_ExtraTrees_checked=25,
        compound_route_and_cache_ExtraTrees_checked=32,trees_per_forest=256,
        all_Cython_tree_nodes_and_values_explicitly_hashed=True,structured_array_padding_excluded=True,
        exact_inner_route_sharing_and_outer_real_only_cache_confirmed=True,
        original_integrity_audit_unchanged=True,original_integrity_audit_sha256=original,
        records=records,source_sha256=SOURCES,auditor_script_sha256=sha(__file__))
    target=OUT/'structural_tail_reuse_audit.json'
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({key:value for key,value in result.items() if key not in ['records','source_sha256']},ensure_ascii=False,indent=2))


if __name__=='__main__':
    with threadpool_limits(4):
        run()
