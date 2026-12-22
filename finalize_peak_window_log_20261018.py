"""Record a post-training logging exception without changing frozen sources."""
from pathlib import Path
import json
import hashlib
from datetime import datetime,timezone,timedelta

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/peak_window_timing_20261018'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    target=OUT/'logging_resolution.json'
    if target.exists():raise FileExistsError('Do not rewrite the resolution')
    complete=json.loads((OUT/'run_complete.json').read_text(encoding='utf-8'))
    audit=json.loads((ROOT/'diagnostics/peak_window_timing_review_20261018/audit_receipt.json').read_text(encoding='utf-8'))
    assert complete['completed'] and complete['actual_new_predictor_fits']==9 and audit['verified']
    hashes=json.loads((OUT/'source_hashes.json').read_text(encoding='utf-8'))
    assert all(sha(p)==h for p,h in hashes.items())
    record=dict(time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        event='post_training_log_resolution',training_exit_code=1,
        exception='TypeError: dict() got multiple values for keyword argument time',
        location='final event logging after run_complete.json and screening_decision.json already written',
        new_predictor_fits=9,completion_artifacts_intact=True,independent_audit_passed=True,
        recovery_fits=0,recovery_optimizer_steps=0,training_sources_changed=False,
        run_complete_sha256=sha(OUT/'run_complete.json'),resolution_code_sha256=sha(__file__))
    target.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    with (OUT/'progress.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
    print(json.dumps(record,ensure_ascii=False))
if __name__=='__main__':main()
