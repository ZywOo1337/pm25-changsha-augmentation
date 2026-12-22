"""Verify completed context-expansion artifacts; never fit or generate anything."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
V1 = ROOT / 'outputs/context_expansion_20261016'
V2 = ROOT / 'outputs/context_expansion_screened_20261016'
EXPLORATION = V2 / 'unpaired_GAN_exploration'
REPORT = V2 / 'report'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    destination = V2 / 'delivery/交付核验.json'
    assert not destination.exists(), 'Refusing to overwrite delivery receipt'
    audit_paths = [
        V1 / 'generation_integrity_audit.json',
        V1 / 'prediction/integrity_audit.json',
        V2 / 'generation_integrity_audit.json',
        V2 / 'prediction/integrity_audit.json',
        V2 / 'prediction/event_audit/integrity_audit.json',
        EXPLORATION / 'integrity_audit.json',
        EXPLORATION / 'event_audit/integrity_audit.json',
        REPORT / 'report_integrity.json',
    ]
    audits = {str(path): read(path) for path in audit_paths}
    sources = {}
    for audit in audits.values():
        assert audit['verified'] is True
        if 'status' in audit:
            assert audit['status'] == 'passed'
        for path, digest in audit.get('source_sha256', {}).items():
            assert path not in sources or sources[path] == digest, path
            sources[path] = digest
    for path, digest in sources.items():
        assert sha(path) == digest, path
    report = audits[str(REPORT / 'report_integrity.json')]
    for path, digest in report['output_sha256'].items():
        assert sha(REPORT / path) == digest, path
    gen = [read(root / 'generation_complete.json') for root in (V1, V2)]
    paired = [read(root / 'prediction/experiment_complete.json') for root in (V1, V2)]
    separate = read(EXPLORATION / 'experiment_complete.json')
    assert all(x['completed'] and x['seed_pair_attempts'] == 9 and
               x['paired_qualified'] == 0 and x['runtime_failed'] == 0 for x in gen)
    assert all(x['completed'] and x['actual_new_rise_regressor_fits'] == 0 and
               x['skipped_seed_pairs'] == 9 for x in paired)
    assert separate['completed'] and separate['actual_new_rise_regressor_fits'] == 3
    assert separate['saved_prediction_collections'] == 6
    assert separate['no_invalid_donor_fits'] and not separate['paired_experiment_success']
    assert report['qualified_seed_pairs'] == report['actual_rise_fit_records'] == 0
    assert report['unpaired_rise_fit_records'] == 3
    review_path = V2 / 'delivery/figure_visual_review.json'
    review = read(review_path)
    assert review['reviewed'] is True and review['accepted'] is True
    for path, digest in review['figure_sha256'].items():
        assert sha(path) == digest, path
    receipt = dict(
        execution_and_artifact_verification_complete=True,
        peak_accuracy_problem_solved=False,
        paired_experiment_success=False,
        planned_seed_pair_attempts_across_two_versions=18,
        paired_qualified_seed_pairs=0,
        paired_new_predictor_fits=0,
        separate_self_qualified_GAN_exploratory_fits=3,
        separate_saved_prediction_collections=6,
        eligible_seeds={'main': [2026], 'historical_2020': [42], 'historical_2021': [42]},
        original_pool_acceptance_gates_not_relaxed=True,
        no_invalid_donor_models_fitted=True,
        new_GAN_training_fits=0,
        existing_GAN_checkpoints_used_for_generation=True,
        no_new_independent_real_events=True,
        old_validation_is_exploratory=True,
        no_new_blind_test_evidence=True,
        no_incumbent_replacement=True,
        independently_verified_audits={str(path): sha(path) for path in audit_paths},
        unique_audited_source_hashes_rechecked=len(sources),
        source_files_unchanged=True,
        visual_review_sha256=sha(review_path),
        verifier_sha256=sha(__file__),
    )
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in receipt.items() if k != 'independently_verified_audits'},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
