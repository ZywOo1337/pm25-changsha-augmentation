"""Index the frozen repaired generators without fitting or rescoring models."""
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs'/'class_consistency_20261013'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    completion=read(OUT/'class_consistency_complete.json')
    integrity=read(OUT/'class_consistency_integrity_audit.json')
    diagnostic=read(OUT/'train_only_diagnostics'/'class_diagnostics_complete.json')
    assert completion['completed'] and integrity['completed'] and diagnostic['completed']
    entries=[]
    for fold in ['main','historical_2020','historical_2021']:
        for seed in [42,2026,3407]:
            branch=OUT/f'fold_{fold}'/f'seed_{seed}'/'class_and_moments'
            checkpoint=branch/'checkpoints'/'epoch_100.pt'
            assert checkpoint.exists()
            predictors={kind:branch/'final'/f'predictor_{kind}.joblib' for kind in ['rf','hgb','svr']}
            assert all(p.exists() for p in predictors.values())
            entries.append(dict(fold=fold,seed=seed,profile='class_and_moments',epoch=100,
                generator_checkpoint=str(checkpoint),generator_checkpoint_sha256=sha(checkpoint),
                fold_preprocessing=str(OUT/f'fold_{fold}'/'fold_preprocessing.json'),
                training_objective_targets=str(branch/'class_loss_targets.json'),
                generated_data=str(branch/'final'/'synthetic.csv'),
                prediction_models={kind:dict(path=str(path),sha256=sha(path)) for kind,path in predictors.items()}))
    index=dict(completed=True,retained_generation_candidates=len(entries),entries=entries,
        selection='Predeclared fixed100 class_and_moments branch retained for generation research',
        generator_quality='Complete quotas and prescribed gates on all9; remaining within-class shrinkage and sparse RI drift recorded',
        prediction_candidate_replaced=False,
        prediction_incumbent=str(ROOT/'outputs'/'gan_checkpoint_reconstruction_20261013'/'exploratory_recon2_svr_candidate'),
        reasons_no_prediction_promotion=['Historical2020 whole RMSE remains above real baseline',
            'No allfold overall win across fixed RF/HGB/SVR',
            'Prior inverse R2 SVR candidate still has slightly lower pollution RMSE on reused folds',
            'Sparse RI distribution distortion remains, and no independent blind data evaluated'],
        scope='Exploratory research; extended disclosed route, no independent generalization claim',
        no_new_fitting=True,no_test_scoring=True,no_model_file_mutations=True)
    (OUT/'repaired_generator_candidate_index.json').write_text(json.dumps(index,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(f'Indexed {len(entries)} frozen generator candidates; prediction incumbent preserved.')


if __name__=='__main__':main()
