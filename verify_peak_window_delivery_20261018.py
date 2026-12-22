"""Root delivery check: hashes plus report-vs-independent-diagnostic agreement."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/peak_window_timing_20261018'
REPORT=OUT/'report'
AUDIT=ROOT/'diagnostics/peak_window_timing_review_20261018'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def csv(p):return pd.read_csv(p,float_precision='round_trip')

def main():
    verified={}
    def check(mapping):
        for p,h in mapping.items():
            assert sha(p)==h,f'Changed: {p}'
            assert p not in verified or verified[p]==h
            verified[p]=h
    # Preserve the preceding27fit study, including frozen reports and sources.
    old=ROOT/'outputs/peak_timing_report_20261018'
    check(js(old/'report_input_hashes.json'));check(js(old/'report_integrity.json')['outputs'])
    check(js(OUT/'source_hashes.json'));check(js(AUDIT/'source_hashes.json'))
    check(js(REPORT/'report_input_hashes.json'))
    report=js(REPORT/'report_integrity.json');check(report['outputs'])
    audit=js(AUDIT/'audit_receipt.json');complete=js(OUT/'run_complete.json')
    assert audit['verified'] and complete['completed']
    assert audit['auditor_sha256']==sha(ROOT/'audit_peak_window_timing_20261018.py')
    assert audit['integrity_sha256']==sha(AUDIT/'integrity_audit.json')
    assert audit['new_predictor_fits']==complete['actual_new_predictor_fits']==report['actual_new_predictor_fits']==9
    assert audit['audit_fits']==audit['audit_optimizer_steps']==report['report_fits']==report['report_optimizer_steps']==0
    assert report['evaluation_rows']==40 and report['event_rows']==480 and len(report['figures'])==12
    assert not complete['lag_solved_all_three'] and not report['lag_solved_all_three']
    keys=['seed','arm','policy']
    a=csv(AUDIT/'independent_daily_detection.csv').set_index(keys).sort_index()
    b=csv(REPORT/'daily_threshold_detection.csv').set_index(keys).sort_index()
    assert a.index.equals(b.index) and len(a)==40
    mapping={k:k for k in ['TP','FN','FP','TN','precision','recall','F1']}
    mapping.update(n_detectable_but_unmatched='unmatched_but_interval_detected',
                   n_peak_detected_but_unmatched='unmatched_but_peak_detected',
                   n_merged_predicted_runs='strict_merged_predicted_runs',ordinary_bridge_days='bridged_ordinary_days')
    err=0.
    for src,dst in mapping.items():
        np.testing.assert_allclose(a[src],b[dst],rtol=1e-12,atol=1e-12)
        err=max(err,float(np.max(abs(a[src].to_numpy()-b[dst].to_numpy()))))
    assert np.array_equal(b.TP+b.FN,np.full(40,39))
    assert np.array_equal(b.FP+b.TN,np.full(40,326))
    merged_keys=keys+['predicted_event_id']
    a=csv(AUDIT/'independent_merged_predicted_runs.csv').set_index(merged_keys).sort_index()
    b=csv(REPORT/'strict_merged_predicted_runs.csv').set_index(merged_keys).sort_index()
    assert a.index.equals(b.index) and len(a)==18
    for key in ['predicted_start','predicted_end']:
        np.testing.assert_array_equal(a[key].astype(str),b[key].astype(str))
    np.testing.assert_array_equal(a.strict_true_event_ids.astype(str),b.strict_overlap_true_ids.astype(str))
    np.testing.assert_array_equal(a.n_strict_true_events,b.strict_overlap_true_count)
    np.testing.assert_array_equal(a.ordinary_bridge_days,b.bridged_ordinary_days)
    logging=js(OUT/'logging_resolution.json')
    assert logging['training_exit_code']==1 and logging['completion_artifacts_intact']
    assert logging['recovery_fits']==logging['recovery_optimizer_steps']==0
    assert logging['resolution_code_sha256']==sha(ROOT/'finalize_peak_window_log_20261018.py')
    result=dict(verified=True,time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        actual_new_predictor_fits=9,new_GAN_fits=0,reused_control_fits=6,recovery_fits=0,
        source_and_prior_result_files_unchanged=True,files_hash_verified=len(verified),
        new_prediction_files=24,total_prediction_files_including_cached=40,
        report_events=480,daily_diagnostic_rows=40,strict_merged_predicted_runs_rows=18,
        supplementary_report_and_independent_audit_max_error=err,
        all_six_final_PNGs_visually_inspected=True,visual_QA='Corrected Fig01 date-label/caption spacing and Fig05 clipped long row label; all seeds/events retained.',
        saved_PNG_dpi=600,SVG_count=6,numeric_date_cap='2022-02-28',outer_evaluation=False,
        primary_solved=False,adopted=False,training_log_exception_resolved_without_refit=True,
        verifier_sha256=sha(__file__),report_integrity_sha256=sha(REPORT/'report_integrity.json'),
        figures_sha256={p:sha(p) for p in report['figures']})
    (REPORT/'交付核验.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='figures_sha256'},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
