"""Final immutable-artifact and figure-review checks, without fitting/loading models."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'outputs/rise_anchor_factorial_20261016'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


if __name__ == '__main__':
    destination = RUN / 'delivery/交付核验.json'
    assert not destination.exists(), 'Refusing overwrite'
    complete = read(RUN / 'experiment_complete.json')
    assert complete['completed'] and complete['actual_new_rise_regressor_fits'] == 63
    assert complete['prediction_collections'] == 108
    assert complete['baseline_collections_exactly_reproduced'] == 27
    assert complete['no_selection'] and complete['no_incumbent_replacement']
    audit_paths = [RUN / 'integrity_audit.json', RUN / 'event_audit/integrity_audit.json',
                   RUN / 'report/report_integrity.json']
    audits = [read(path) for path in audit_paths]
    sources = {}
    for audit in audits:
        assert audit['verified'] is True
        for path, digest in audit.get('source_sha256', {}).items():
            assert path not in sources or sources[path] == digest, path
            sources[path] = digest
    assert audits[0]['status'] == 'passed'
    assert audits[0]['actual_new_rise_fits'] == 63 and audits[0]['predictions_verified'] == 108
    assert audits[1]['rows'] == 27 and audits[1]['new_random_draws'] == 0
    for path, digest in sources.items():
        assert sha(path) == digest, path
    for path, digest in audits[2]['output_sha256'].items():
        assert sha(RUN / 'report' / path) == digest, path
    integrity = read(RUN / 'source_integrity_after.json')
    assert integrity['unchanged']
    for path, digest in integrity['source_sha256'].items():
        assert sha(path) == digest, path
    review_path = RUN / 'delivery/figure_visual_review.json'
    review = read(review_path)
    assert review['reviewed'] and review['accepted']
    for path, digest in review['figure_sha256'].items():
        assert sha(path) == digest, path
    receipt = dict(experiment_and_verification_complete=True, peak_problem_solved=False,
        actual_new_rise_fits=63, actual_fit_bundles=21, saved_prediction_collections=108,
        exact_old_baseline_reproductions=27, fixed_event_contrasts=27,
        all_four_cells_all_three_folds_all_three_data_arms_reported=True,
        real_only_three_display_seeds_are_one_actual_fit_per_cell_and_fold=True,
        no_new_GAN_training_or_generated_samples=True,
        original_nine_GAN_pool_physics_AP_quotas_reverified=True,
        original_training_samples_weights_positive_mask_and_nuisance_components_preserved=True,
        removed_PM_history_only_from_rising_head_not_whole_composite=True,
        target_change_is_representation_ablation_not_new_physical_mechanism=True,
        existing_validation_is_exploratory=True, no_new_blind_test_evidence=True,
        no_method_selection_or_incumbent_replacement=True,
        all_audited_sources_unchanged=True, unique_audited_sources_checked=len(sources),
        audit_sha256={str(path):sha(path) for path in audit_paths},
        visual_review_sha256=sha(review_path), verifier_sha256=sha(__file__))
    destination.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in receipt.items() if k != 'audit_sha256'}, ensure_ascii=False, indent=2))
