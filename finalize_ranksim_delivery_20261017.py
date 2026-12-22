"""Hash-only delivery verification; no model loads, fitting or source-data parsing."""
from pathlib import Path
from datetime import datetime
import hashlib
import json
from PIL import Image

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/ranksim_temporal_20261017'
PROBE = ROOT / 'diagnostics/ranksim_representation_20261017'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_map(mapping):
    for name, expected in mapping.items():
        assert sha(name) == expected, f'Changed dependency: {name}'
    return len(mapping)


def main():
    complete = read(OUT / 'run_complete.json')
    independent = read(OUT / 'integrity_audit.json')
    receipt = read(OUT / 'independent_audit_receipt.json')
    report = read(OUT / 'report/report_integrity_audit.json')
    probe = read(PROBE / 'diagnostic_audit.json')
    assert complete['completed'] and independent['verified'] and report['verified']
    assert receipt['verified'] and probe['status'] == 'passed'
    assert complete['new_network_fits'] == independent['actual_new_network_fits'] == 18
    assert complete['evaluation_rows'] == independent['prediction_collections'] == 36
    assert complete['new_GAN_fits'] == complete['new_generated_rows'] == 0
    assert complete['total_calibration_forward_calls'] == 300
    assert complete['total_calibration_autograd_grad_calls'] == 450
    assert complete['calibration_optimizer_updates'] == 0
    assert complete['maximum_numeric_date'] == '2023-08-31'
    assert sha(ROOT / 'audit_ranksim_temporal_20261017.py') == receipt['script_sha256']
    assert sha(OUT / 'integrity_audit.json') == receipt['integrity_audit_sha256']
    groups = {
        'training_sources_and_reused_references': verify_map(read(OUT / 'source_hashes.json')),
        'training_code_snapshot_sources': verify_map(read(OUT / 'code_snapshot_hashes.json')),
        'independent_audit_dependencies': verify_map(independent['source_sha256']),
        'report_inputs': verify_map(report['input_sha256']),
        'report_outputs': verify_map(report['output_sha256']),
        'representation_probe_dependencies': verify_map(read(PROBE / 'input_hashes.json')),
    }
    assert groups['representation_probe_dependencies'] == 63
    data_sha = sha(ROOT / 'data/supplied_data.csv')
    assert data_sha == '02996876b44b84ee42cb8a2d99e9ceeb30602fb1c278cd7d369ffcb4fd760426'
    figures = []
    for path in sorted((OUT / 'report/figures').glob('*.png')):
        with Image.open(path) as img:
            dpi = img.info.get('dpi', (0, 0))
            assert min(dpi) > 599
            size = list(img.size)
        svg = path.with_suffix('.svg')
        assert svg.exists()
        figures.append({'path': str(path), 'size': size, 'dpi': dpi,
                        'sha256': sha(path), 'svg_sha256': sha(svg)})
    assert len(figures) == 4
    deliverables = [OUT / '本轮结论.md', OUT / 'report/完整结果.md',
                    OUT / 'run_complete.json', OUT / 'integrity_audit.json',
                    OUT / 'independent_audit_receipt.json',
                    OUT / 'representation_diagnostic_hash_receipt.json',
                    OUT / 'report/report_integrity_audit.json',
                    OUT / 'report/figure_visual_QA.json',
                    ROOT / 'run_ranksim_temporal_20261017.py',
                    ROOT / 'ranksim_regularizer_20261017.py',
                    ROOT / 'audit_ranksim_temporal_20261017.py',
                    ROOT / 'report_ranksim_temporal_20261017.py',
                    ROOT / 'diagnose_ranksim_representation_20261017.py',
                    Path(__file__).resolve()]
    result = {
        'verified': True, 'time': datetime.now().astimezone().isoformat(),
        'scope': 'Final byte-hash, file, count and image-metadata verification; independent model audit is linked separately.',
        'new_fits_in_study': 18, 'evaluation_rows': 36,
        'new_GAN_fits': 0, 'new_generated_rows': 0,
        'calibration_forward_calls': 300, 'calibration_autograd_grad_calls': 450,
        'calibration_optimizer_updates': 0, 'delivery_new_fits': 0,
        'delivery_model_loads': 0, 'delivery_source_data_numeric_rows_read': 0,
        'highest_numeric_date_in_study': '2023-08-31',
        'no_adoption': True, 'exploratory_not_new_blind_test': True,
        'primary_policy': 'selected', 'secondary_policy': 'fixed200',
        'selected_joint_successes': 2, 'selected_paired_comparisons': 9,
        'all_source_hashes_unchanged': True, 'hash_groups': groups,
        'source_dataset_full_file_hash_only': data_sha,
        'root_visual_QA': {'all_four_figures_viewed': True, 'passed': True,
                           'checks': ['equal scatter axes', 'outliers retained',
                                      'readable labels', 'legends', 'no clipping']},
        'figures': figures,
        'deliverable_sha256': {str(p): sha(p) for p in deliverables},
    }
    (OUT / '交付核验.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'verified': True, 'hash_groups': groups, 'figures': len(figures),
                      'new_fits': 18, 'evaluation_rows': 36}, ensure_ascii=False))


if __name__ == '__main__':
    main()
