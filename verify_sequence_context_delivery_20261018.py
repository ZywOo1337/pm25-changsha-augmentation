"""Delivery-only legacy hash protection and final report consistency checks.

No fitting, parameter updates, or raw numerical dataset reading.
"""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import argparse
import hashlib
import json

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/sequence_context_20261018'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')

def legacy_freeze():
    target=OUT/'legacy_protection_hashes.json'
    assert OUT.exists() and not target.exists() and not (OUT/'training_started.json').exists()
    mapping={}
    def check(values):
        for p,h in values.items():
            assert sha(p)==h,f'Previous frozen result changed: {p}'
            assert p not in mapping or mapping[p]==h
            mapping[p]=h
    old=ROOT/'outputs/peak_window_timing_20261018'
    oldaudit=ROOT/'diagnostics/peak_window_timing_review_20261018'
    earlier=ROOT/'outputs/peak_timing_report_20261018'
    for p in [old/'source_hashes.json',oldaudit/'source_hashes.json',old/'report/report_input_hashes.json',earlier/'report_input_hashes.json']:
        check(read(p));mapping[str(p.resolve())]=sha(p)
    for p in [old/'report/report_integrity.json',earlier/'report_integrity.json']:
        check(read(p)['outputs']);mapping[str(p.resolve())]=sha(p)
    for folder in [old,oldaudit,ROOT/'outputs/peak_environment_delta_20261018']:
        for p in folder.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:
                key=str(p.resolve());h=sha(p)
                assert key not in mapping or mapping[key]==h
                mapping[key]=h
    dump(target,mapping)
    print(json.dumps(dict(legacy_files_frozen=len(mapping),fits=0,optimizer_steps=0)))

def verify():
    import numpy as np
    import pandas as pd
    from PIL import Image
    report=OUT/'report';audit=ROOT/'diagnostics/sequence_context_review_audit_20261018'
    checked={}
    def hashes(mapping):
        for p,h in mapping.items():
            assert sha(p)==h,f'Changed artifact: {p}'
            assert p not in checked or checked[p]==h
            checked[p]=h
    for p in [OUT/'legacy_protection_hashes.json',OUT/'source_hashes.json',audit/'source_hashes.json',report/'report_input_hashes.json']:
        hashes(read(p))
    for p in (OUT/'code_snapshot').glob('*.py'):
        assert sha(p)==sha(ROOT/p.name),f'Snapshot differs: {p}'
        checked[str(p.resolve())]=sha(p)
    r=read(report/'report_integrity.json');a=read(audit/'audit_receipt.json');c=read(OUT/'run_complete.json')
    hashes(r['outputs'])
    assert a['verified'] and c['completed'] and r['verified']
    assert a['auditor_sha256']==sha(ROOT/'audit_sequence_context_20261018.py')
    assert a['integrity_sha256']==sha(audit/'integrity_audit.json')
    assert a['new_predictor_fits']==c['actual_new_predictor_fits']==r['actual_new_predictor_fits']==9
    assert a['new_GAN_fits']==c['new_GAN_fits']==r['new_GAN_fits']==0
    assert a['audit_fits']==a['audit_optimizer_steps']==r['report_fits']==r['report_optimizer_steps']==0
    assert r['independent_daily_check']['compared'] and r['independent_merge_check']['compared']
    assert c['lag_solved_all_three']==r['lag_solved_all_three']==a['primary_solved']
    assert c['no_outer_evaluation'] and r['no_outer_evaluation'] and a['no_outer_evaluation']
    assert c['maximum_evaluation_numeric_date']==r['numeric_date_cap']==a['maximum_numeric_date']=='2022-02-28'
    pre=read(OUT/'pretraining_check.json')
    assert pre['passed'] and pre['new_model_fits']==pre['optimizer_steps']==0
    def csv(p):return pd.read_csv(p,float_precision='round_trip')
    inv=csv(OUT/'fit_inventory.csv');new=csv(OUT/'validation_metrics.csv');old=csv(OUT/'cached_controls.csv')
    assert len(inv)==9 and inv.actual_new_fits.sum()==9 and (inv.optimizer_steps==1800).all()
    assert set(zip(inv.seed,inv.arm))=={(s,arm) for s in [42,2026,3407] for arm in ['P_pool','O_order','B_boundary']}
    assert len(list((OUT/'predictor').rglob('update_*_witness.pt')))==18
    assert len(new)==a['evaluation_rows']==c['evaluation_rows'] and len(old)==16
    assert len(new)+len(old)==r['evaluation_rows']==a['combined_diagnostic_rows']
    assert r['event_rows']==12*r['evaluation_rows']
    keys=['seed','arm','policy']
    left=csv(audit/'independent_daily_detection.csv').set_index(keys).sort_index()
    right=csv(report/'daily_threshold_detection.csv').set_index(keys).sort_index()
    assert left.index.equals(right.index)
    mapping={k:k for k in ['TP','FN','FP','TN','precision','recall','F1']}
    mapping.update(n_detectable_but_unmatched='unmatched_but_interval_detected',
        n_peak_detected_but_unmatched='unmatched_but_peak_detected',
        n_merged_predicted_runs='strict_merged_predicted_runs',ordinary_bridge_days='bridged_ordinary_days')
    max_error=0.
    for src,dst in mapping.items():
        np.testing.assert_allclose(left[src],right[dst],rtol=1e-12,atol=1e-12)
        max_error=max(max_error,float(np.max(abs(left[src].to_numpy()-right[dst].to_numpy()))))
    assert np.array_equal(right.TP+right.FN,np.full(len(right),39))
    assert np.array_equal(right.TN+right.FP,np.full(len(right),326))
    mergekeys=keys+['predicted_event_id']
    left=csv(audit/'independent_merged_predicted_runs.csv').set_index(mergekeys).sort_index()
    right=csv(report/'strict_merged_predicted_runs.csv').set_index(mergekeys).sort_index()
    assert left.index.equals(right.index)
    for col in ['predicted_start','predicted_end']:
        np.testing.assert_array_equal(left[col].astype(str),right[col].astype(str))
    np.testing.assert_array_equal(left.strict_true_event_ids.astype(str),right.strict_overlap_true_ids.astype(str))
    np.testing.assert_array_equal(left.n_strict_true_events,right.strict_overlap_true_count)
    np.testing.assert_array_equal(left.ordinary_bridge_days,right.bridged_ordinary_days)
    figures=[Path(p) for p in r['figures']]
    assert len(figures)==12 and sum(p.suffix=='.png' for p in figures)==6 and sum(p.suffix=='.svg' for p in figures)==6
    for p in figures:
        if p.suffix=='.png':
            with Image.open(p) as img:
                assert all(abs(v-600)<.1 for v in img.info['dpi'])
    qa=read(report/'figure_visual_QA.json')
    assert qa['passed'] and qa['all_six_final_PNGs_visually_inspected']
    hashes(qa['final_figures_sha256'])
    result=dict(verified=True,time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        actual_new_predictor_fits=9,new_GAN_fits=0,reused_control_fits=6,
        audit_and_report_fits=0,audit_and_report_optimizer_steps=0,source_and_prior_result_files_unchanged=True,
        legacy_files_protected=len(read(OUT/'legacy_protection_hashes.json')),files_hash_verified=len(checked),
        new_prediction_files=len(new),total_prediction_files_including_cached=r['evaluation_rows'],
        report_events=r['event_rows'],daily_diagnostic_rows=r['evaluation_rows'],strict_merged_predicted_run_rows=len(left),
        supplementary_report_and_independent_audit_max_error=max_error,
        all_six_final_PNGs_visually_inspected=True,saved_PNG_dpi=600,SVG_count=6,
        numeric_date_cap='2022-02-28',outer_evaluation=False,primary_solved=c['lag_solved_all_three'],adopted=False,
        verifier_sha256=sha(__file__),report_integrity_sha256=sha(report/'report_integrity.json'),
        visual_QA_sha256=sha(report/'figure_visual_QA.json'),figures_sha256={str(p):sha(p) for p in figures})
    dump(report/'交付核验.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='figures_sha256'},ensure_ascii=False,indent=2))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--freeze',action='store_true');args=parser.parse_args()
    if args.freeze:legacy_freeze()
    else:verify()

if __name__=='__main__':main()
