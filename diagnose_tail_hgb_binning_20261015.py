"""Read-only fitted-bin comparison; changes no models and performs no fits."""
from pathlib import Path
import hashlib
import json
import run_experiment  # sklearn/OpenMP initialization before model reload.
import numpy as np
import joblib
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'outputs/tail_augmentation_hgb_20261015'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    audit_path = OUT/'integrity_audit.json'
    audit_sha = sha(audit_path)
    assert json.loads(audit_path.read_text(encoding='utf-8'))['verified']
    sources, records = {}, []
    for seed in [42,2026,3407]:
        folder = OUT/f'seed_{seed}'
        def load(candidate):
            path = folder/candidate/'predictor.joblib'
            sources[str(path)] = sha(path)
            return joblib.load(path)['model']
        old = load('parent_GAN_incumbent')
        old_edges = old.tail._bin_mapper.bin_thresholds_
        record = dict(seed=seed,n_predictor_features=26)
        for method in ['matched_anchor_repeat','local_full_window_mix']:
            models = [load(f'{method}_w{weight}') for weight in ['0.25','1']]
            edges = [model.tail._bin_mapper.bin_thresholds_ for model in models]
            changed = [i for i,(left,right) in enumerate(zip(edges[0],old_edges)) if not np.array_equal(left,right)]
            record[method] = dict(changed_feature_threshold_sets_vs_old_at_weight0p25=len(changed),
                changed_feature_names=[old.feature_names[i] for i in changed],
                same_thresholds_at_weight0p25_and_weight1=all(np.array_equal(left,right) for left,right in zip(edges[0],edges[1])))
            assert record[method]['same_thresholds_at_weight0p25_and_weight1']
        for method in ['GAN_gt150_weight1','GAN_equal_mass_uniform']:
            edges = load(method).tail._bin_mapper.bin_thresholds_
            record[method+'_thresholds_same_as_old'] = all(np.array_equal(left,right) for left,right in zip(edges,old_edges))
            assert record[method+'_thresholds_same_as_old']
        records.append(record)
    assert sha(audit_path)==audit_sha
    assert all(sha(path)==digest for path,digest in sources.items())
    result=dict(status='passed',new_model_fits=0,existing_integrity_audit_sha256=audit_sha,
        scope='mechanism diagnostic of already fitted models only',records=records,
        interpretation='Adding rows changes HGB feature-bin thresholds. This comparison does not establish added information or a causal source of predictive changes. Within each local/repeat method, the two weights retain the same bins; both equal-row GAN weight arms and the old baseline retain the same bins.',
        no_model_or_prediction_or_original_audit_modified=True,source_sha256=sources,
        diagnostic_script_sha256=sha(__file__))
    target=OUT/'binning_diagnostic.json'
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(dict(status=result['status'],new_model_fits=0,output=str(target),sha256=sha(target)),ensure_ascii=False))


if __name__=='__main__':
    with threadpool_limits(4):
        main()
