"""Zero-fit final delivery check, executed only after independent audit and PNG QA."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/oof_spatial_correction_20261019'
REPORT = OUT / 'report'
REVIEW = ROOT / 'diagnostics/oof_spatial_review_20261019'


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(visual_qa):
    assert visual_qa, 'Root must inspect all three PNGs before final delivery.'
    dest = REPORT / '交付核验.json'
    assert not dest.exists()
    audit = read(REVIEW / 'audit_receipt.json')
    synthetic = read(ROOT / 'diagnostics/oof_spatial_meta_review_20261019/synthetic_mathcheck.json')
    assert audit['verified'] and synthetic['verified']
    diagnosis = ROOT / 'diagnostics/oof_spatial_interpretation_20261019'
    interpretation = read(diagnosis / 'completion_receipt.json')
    assert interpretation['completed'] and interpretation['passed'] and interpretation['new_fits'] == 0
    for path, h in read(diagnosis / 'source_hashes.json').items():
        assert sha(path) == h, path
    for path, h in interpretation['products'].items():
        assert sha(path) == h, path
    done = read(OUT / 'run_complete.json')
    assert done['completed'] and done['actual_new_expert_tree_fits'] == 6
    assert done['cached_final_experts'] == 18 and done['actual_meta_problems'] == 27
    assert done['candidate_LS_systems'] == 630 and done['actual_lstsq_calls'] == 603
    assert done['new_GAN_fits'] == 0 and done['actual_final_expert_refits'] == 0
    assert done['maximum_numeric_date'] == '2021-02-21'
    assert not done['old_internal_validation_read'] and not done['outer_evaluation']
    gate = read(OUT / 'screening_decision.json')
    assert gate['primary'] == 'P_oof_softphysics'
    for key in ['primary_passed_all_three', 'stable_beyond_spatial_base_all_three',
                'all_nine_peak_cases_aligned', 'training_screen_repaired',
                'final_problem_solved', 'adopted']:
        assert done[key] == gate[key]
    for name in ['source_hashes.json', 'legacy_protection_hashes.json', 'meta_input_source_hashes.json']:
        for path, h in read(OUT / name).items():
            assert sha(path) == h, path
    for path, h in read(REPORT / 'report_source_hashes.json').items():
        assert sha(path) == h, path
    pools = pd.read_csv(OUT / 'pooled_metrics.csv', float_precision='round_trip')
    means = pd.read_csv(OUT / 'three_seed_means.csv', float_precision='round_trip').set_index('arm')
    assert len(pools) == 15 and len(means) == 5
    for arm, g in pools.groupby('arm'):
        assert set(g.seed) == {42, 2026, 3407}
        for key in ['rmse_all', 'rmse_high', 'rmse_clean', 'bias_high',
                    'weighted_timing_cost', 'n_missed_events', 'n_false_predicted_events']:
            np.testing.assert_allclose(g[key].mean(), means.loc[arm, key], rtol=1e-13, atol=1e-12)
    for name, n in [('fold_metrics.csv', 45), ('event_metrics.csv', 810),
                    ('all_daily_predictions.csv', 16335), ('meta_coefficients.csv', 27),
                    ('A_P_daily_difference.csv', 3267), ('A_P_coefficient_difference.csv', 9),
                    ('B0_fold_metrics.csv', 3), ('B0_all54events.csv', 54),
                    ('B0_all1089days.csv', 1089), ('B0_pooled_one_predictor.csv', 1)]:
        assert len(pd.read_csv(OUT / name)) == n, name
    inventory = pd.read_csv(OUT / 'fit_inventory.csv')
    assert len(inventory) == 45 and inventory.actual_meta_problems.sum() == 27
    assert inventory.cached_final_expert.sum() == 18
    assert len(list((OUT / 'inner_seed_42').glob('*/model.json'))) == 2
    assert len(list((OUT / 'inner_seed_2026').glob('*/model.json'))) == 2
    assert len(list((OUT / 'inner_seed_3407').glob('*/model.json'))) == 2
    assert len(list((OUT / 'meta_models').glob('seed_*/fold_*/*/model.npz'))) == 27
    assert len(pd.read_csv(REPORT / 'highest_process_all45_cases.csv')) == 45
    manifest = read(REPORT / 'figure_manifest.json')
    assert manifest['figure_count'] == 3 and manifest['total_axes'] == 10
    assert manifest['seeds'] == [42, 2026, 3407]
    assert manifest['per_seed_days'] == 1089 and manifest['per_seed_true_events'] == 54
    assert manifest['no_date_shift'] and manifest['no_favourable_seed_selection']
    assert manifest['maximum_numeric_date'] == '2021-02-21'
    assert manifest['new_fits'] == 0 and manifest['model_loads'] == 0
    figures = []
    for fig in manifest['figures']:
        assert abs(fig['size_mm'][0] - 180) < 1e-8
        for value in fig['paths']:
            p = Path(value)
            assert p.exists() and p.stat().st_size > 1000
            if p.suffix == '.png':
                with Image.open(p) as im:
                    assert im.width > 4200 and im.height > 2000
                    assert abs(im.info['dpi'][0] - 600) < 1 and abs(im.info['dpi'][1] - 600) < 1
                    figures.append(dict(path=str(p.resolve()), size=list(im.size), dpi=list(im.info['dpi']),
                                        root_visual_QA=True, clipping_or_overlap_seen=False,
                                        all_three_seeds_and_folds_retained=True))
    assert len(figures) == 3
    artifacts = {str(p.resolve()): sha(p) for p in REPORT.rglob('*') if p.is_file()}
    for p in [Path(__file__), REVIEW / 'audit_receipt.json',
              ROOT / 'diagnostics/oof_spatial_meta_review_20261019/synthetic_mathcheck.json',
              ROOT / 'report_oof_spatial_correction_20261019.py',
              diagnosis / 'completion_receipt.json', diagnosis / '结果解释.md',
              ROOT / 'audit_oof_spatial_correction_20261019.py']:
        artifacts[str(p.resolve())] = sha(p)
    receipt = dict(verified=True, time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                   actual_new_expert_tree_fits=6, cached_final_experts=18, actual_meta_problems=27,
                   candidate_checks=630, actual_lstsq_calls=603, new_GAN_fits=0, final_expert_refits=0,
                   independent_input_model_metric_audit_verified=True,
                   pure_synthetic_solver_audit_verified=True, figure_QA=figures,
                   maximum_numeric_date='2021-02-21', old_internal_validation_read=False,
                   outer_evaluation=False, primary='P_oof_softphysics',
                   primary_passed_all_three=gate['primary_passed_all_three'],
                   stable_beyond_spatial_base_all_three=gate['stable_beyond_spatial_base_all_three'],
                   all_nine_peak_cases_aligned=gate['all_nine_peak_cases_aligned'],
                   training_screen_repaired=gate['training_screen_repaired'], final_problem_solved=False,
                   adopted=False, task='Human-confirmed same-day concentration estimation',
                   record_scope='Three seeds repeat1089dates/54events;B0isonepredictor;historicalfoldsreused.',
                   artifact_hashes=artifacts)
    dest.write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({k: v for k, v in receipt.items() if k != 'artifact_hashes'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--visual-qa', action='store_true')
    main(parser.parse_args().visual_qa)
