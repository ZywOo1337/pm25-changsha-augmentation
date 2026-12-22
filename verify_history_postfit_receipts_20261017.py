"""Additive zero-fit checks; never rewrite frozen completed audit artifacts."""
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/history_compatible_hybrid_20261017'
REVIEW=ROOT/'diagnostics/history_hybrid_review_20261017'
SOURCES={}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def track(path):
    path=Path(path).resolve();digest=sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)]==digest
    SOURCES[str(path)]=digest;return path
def js(path):return json.loads(track(path).read_text(encoding='utf-8'))


def main():
    target=REVIEW/'postfit_receipt_verification.json';assert not target.exists()
    track(__file__)
    audit=js(REVIEW/'integrity_audit.json');receipt=js(REVIEW/'independent_audit_receipt.json')
    assert audit['verified'] and receipt['verified'] and receipt['audit_sha256']==sha(REVIEW/'integrity_audit.json')
    assert receipt['auditor_script_sha256']==sha(track(ROOT/'audit_history_hybrid_20261017.py'))
    for path,digest in js(REVIEW/'independent_source_hashes.json').items():assert sha(track(path))==digest,path
    recovery=js(OUT/'postfit_completion_log_recovery.json')
    assert recovery['verified'] and recovery['real_network_fits']==recovery['optimizer_updates']==recovery['source_data_reads']==0
    assert not recovery['training_sources_modified'] and not recovery['checkpoints_modified'] and not recovery['predictions_modified']
    assert recovery['completion_json_sha256']==sha(track(OUT/'run_complete.json'))
    assert recovery['recovery_script_sha256']==sha(track(ROOT/'recover_history_completion_log_20261017.py'))
    progress=track(OUT/'progress.jsonl').read_bytes()
    lines=progress.splitlines(keepends=True);last=json.loads(lines[-1])
    assert hashlib.sha256(progress).hexdigest()==recovery['progress_after_sha256']
    assert hashlib.sha256(b''.join(lines[:-1])).hexdigest()==recovery['progress_before_sha256']
    assert last['event']=='pilot_complete' and last['postfit_logging_recovered']
    complete=js(OUT/'run_complete.json')
    for k,v in complete.items():assert last[k]==v
    frozen=js(OUT/'source_hashes.json')
    for path,digest in frozen.items():assert sha(track(path))==digest,path
    assert len(frozen)==recovery['frozen_sources_verified']
    synthetic=js(ROOT/'diagnostics/history_compatible_gan_20261017/synthetic_checks.json')
    assert synthetic['passed'] and synthetic['real_data_fits']==synthetic['source_csv_reads']==synthetic['validation_numeric_reads']==0
    assert synthetic['synthetic_data_smoke_fits']==3 and synthetic['synthetic_generator_updates']==202 and synthetic['synthetic_critic_updates']==483
    assert synthetic['old_F_vs_P0_full_20warm_80adv_exact']
    for key,name in [('module_sha256','history_compatible_gan_20261017.py'),('checker_sha256','check_history_compatible_gan_20261017.py')]:
        assert synthetic[key]==sha(track(ROOT/name))
    for name in ['run_history_hybrid_20261017.py','history_compatible_gan_20261017.py','check_history_compatible_gan_20261017.py',
                 'run_seasonal_hybrid_pilot_20261017.py','seasonal_conditional_gan_20261017.py']:
        assert sha(track(ROOT/name))==sha(track(OUT/'code_snapshot'/name))
    correction=js(OUT/'candidate_accounting_correction.json')
    assert correction['actual_new_candidates']==audit['actual_new_candidates']==48832
    assert correction['actual_reused_candidates']==audit['reused_candidates']==20928
    assert correction['new_GAN_generator_updates']==audit['actual_new_GAN_generator_updates']==6660
    assert correction['new_GAN_critic_updates']==audit['actual_new_GAN_critic_updates']==15120
    assert correction['new_MLP_fits']==audit['new_real_data_MLP_fits']==1
    for path,digest in correction['source_hashes'].items():assert sha(track(path))==digest,path
    for path,digest in SOURCES.items():assert sha(path)==digest,path
    result=dict(verified=True,additive_to_frozen_audit=True,audit_network_fits=0,audit_optimizer_steps=0,
        audit_source_table_reads=0,completion_recovery_exactly_one_journal_line=True,
        recovery_did_not_change_completed_results_or_frozen_training_sources=True,
        frozen_training_code_matches_snapshots=True,all_original_audit_sources_unchanged=True,
        complete_synthetic_P0_equals_old_F=True,synthetic_fits_not_counted_as_real_data_fits=3,
        actual_candidates_and_update_counts_match_independent_audit=True,
        sources_checked=len(SOURCES),source_hashes=SOURCES)
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='source_hashes'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
