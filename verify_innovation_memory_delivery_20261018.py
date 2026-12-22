"""Zero-fit legacy protection and final delivery consistency verification."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import argparse
import hashlib
import json

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/innovation_memory_20261018'
OLD=ROOT/'outputs/sequence_context_20261018'
AUDIT=ROOT/'diagnostics/innovation_memory_review_20261018'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')

def check_hashes(mapping,checked):
    for p,h in mapping.items():
        assert sha(p)==h,f'Changed artifact: {p}'
        assert p not in checked or checked[p]==h
        checked[p]=h

def freeze():
    target=OUT/'legacy_protection_hashes.json'
    assert OUT.exists() and not target.exists() and not (OUT/'training_started.json').exists()
    checked={}
    for p in [OLD/'legacy_protection_hashes.json',OLD/'source_hashes.json',OLD/'report/report_input_hashes.json',
              ROOT/'diagnostics/sequence_context_review_audit_20261018/source_hashes.json']:
        check_hashes(read(p),checked);checked[str(p.resolve())]=sha(p)
    check_hashes(read(OLD/'report/report_integrity.json')['outputs'],checked)
    for folder in [OLD,ROOT/'diagnostics/sequence_context_review_audit_20261018']:
        for p in folder.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:
                key=str(p.resolve());h=sha(p)
                assert key not in checked or checked[key]==h
                checked[key]=h
    dump(target,checked)
    print(json.dumps(dict(legacy_files_frozen=len(checked),fits=0,optimizer_steps=0)))

def verify():
    import numpy as np
    import pandas as pd
    from PIL import Image
    report=OUT/'report';checked={}
    for p in [OUT/'legacy_protection_hashes.json',OUT/'source_hashes.json',AUDIT/'source_hashes.json',report/'report_input_hashes.json']:
        check_hashes(read(p),checked)
    frozen=read(OUT/'source_hashes.json')
    for p in (OUT/'code_snapshot').glob('*.py'):
        possible=[h for path,h in frozen.items() if Path(path).name==p.name]
        assert possible and len(set(possible))==1 and sha(p)==possible[0],p
        checked[str(p.resolve())]=sha(p)
    r=read(report/'report_integrity.json');a=read(AUDIT/'audit_receipt.json');c=read(OUT/'run_complete.json')
    check_hashes(r['outputs'],checked)
    assert a['verified'] and c['completed'] and r['verified']
    assert a['auditor_sha256']==sha(ROOT/'audit_innovation_memory_20261018.py')
    assert a['integrity_sha256']==sha(AUDIT/'integrity_audit.json')
    assert a['new_predictor_fits']==c['actual_new_predictor_fits']==r['actual_new_predictor_fits']==9
    assert a['new_GAN_fits']==c['new_GAN_fits']==r['new_GAN_fits']==0
    assert a['audit_fits']==a['audit_optimizer_steps']==r['report_fits']==r['report_optimizer_steps']==0
    assert c['lag_solved_all_three']==r['lag_solved_all_three']==a['primary_solved']
    assert c['no_outer_evaluation'] and r['no_outer_evaluation'] and a['no_outer_evaluation']
    assert c['maximum_evaluation_numeric_date']==r['numeric_date_cap']==a['maximum_numeric_date']=='2022-02-28'
    pre=read(OUT/'pretraining_check.json')
    assert pre['passed'] and pre['new_model_fits']==pre['optimizer_steps']==0
    diagnostic=ROOT/'diagnostics/lag_root_cause_20261018'
    dependence=read(diagnostic/'repair_dependence_receipt.json')
    assert dependence['passed'] and dependence['new_model_fits']==dependence['optimizer_steps']==0
    assert dependence['derivative_detach_memory'] is False and dependence['all_training_modes_forward_identical']
    assert dependence['numeric_cap']=='2022-02-28' and not dependence['outer_evaluation']
    check_hashes(dependence['source_hashes'],checked)
    assert dependence['script_sha256']==sha(diagnostic/'repair_dependence.py')
    anomaly=read(diagnostic/'anomaly_context.json')
    assert anomaly['passed'] and anomaly['new_model_fits']==anomaly['optimizer_steps']==0
    assert anomaly['raw_numeric_end']=='2022-02-28' and anomaly['rows_removed']==anomaly['new_features']==0
    assert anomaly['metadata_scope_note'] and anomaly['no_claim_any_peak_fake_or_imputed']
    def csv(p):return pd.read_csv(p,float_precision='round_trip')
    inv=csv(OUT/'fit_inventory.csv');new=csv(OUT/'validation_metrics.csv');old=csv(OUT/'cached_controls.csv')
    assert len(inv)==9 and inv.actual_new_fits.sum()==9 and (inv.optimizer_steps==1800).all()
    assert (inv.memory_GAN_rows==0).all() and (inv.memory_real_rows==2178).all()
    assert set(zip(inv.seed,inv.arm))=={(s,arm) for s in [42,2026,3407] for arm in ['L_level','R_delta','J_joint']}
    assert len(list((OUT/'predictor').rglob('update_*_witness.pt')))==18
    assert len(new)==a['evaluation_rows']==c['evaluation_rows'] and len(old)==31
    assert len(new)+len(old)==r['evaluation_rows']==a['combined_diagnostic_rows']
    assert r['event_rows']==12*r['evaluation_rows']
    keys=['seed','arm','policy']
    left=csv(AUDIT/'independent_daily_detection.csv').set_index(keys).sort_index()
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
    left=csv(AUDIT/'independent_merged_predicted_runs.csv').set_index(mergekeys).sort_index()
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
            with Image.open(p) as img:assert all(abs(v-600)<.1 for v in img.info['dpi'])
    qa=read(report/'figure_visual_QA.json')
    assert qa['passed'] and qa['all_six_final_PNGs_visually_inspected'];check_hashes(qa['final_figures_sha256'],checked)
    result=dict(verified=True,time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        actual_new_predictor_fits=9,new_GAN_fits=0,memory_GAN_training_rows=0,reused_control_fits=12,
        audit_and_report_fits=0,audit_and_report_optimizer_steps=0,source_and_prior_result_files_unchanged=True,
        legacy_files_protected=len(read(OUT/'legacy_protection_hashes.json')),files_hash_verified=len(checked),
        new_prediction_files=len(new),total_prediction_files_including_cached=r['evaluation_rows'],
        report_events=r['event_rows'],daily_diagnostic_rows=r['evaluation_rows'],strict_merged_predicted_run_rows=len(left),
        supplementary_report_and_independent_audit_max_error=max_error,
        all_six_final_PNGs_visually_inspected=True,saved_PNG_dpi=600,SVG_count=6,
        numeric_date_cap='2022-02-28',outer_evaluation=False,primary_solved=c['lag_solved_all_three'],adopted=False,
        postrepair_function_dependence_checked=True,input_sensitivity_uses_detach_memory=False,
        separate_metadata_scope_incident_documented=True,later_period_rows_used_for_models=False,
        verifier_sha256=sha(__file__),report_integrity_sha256=sha(report/'report_integrity.json'),
        visual_QA_sha256=sha(report/'figure_visual_QA.json'),figures_sha256={str(p):sha(p) for p in figures})
    dump(report/'交付核验.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='figures_sha256'},ensure_ascii=False,indent=2))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--freeze',action='store_true');args=parser.parse_args()
    if args.freeze:freeze()
    else:verify()

if __name__=='__main__':main()
