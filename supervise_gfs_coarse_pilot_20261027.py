"""Continue frozen first-fold GFS workflow after an existing download finishes.

No user messages or scheduling. Every failure is persisted and no stage is
retried automatically; prefit release is a reviewed hash-bound internal gate.
"""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,os,subprocess,sys,time
import psutil
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/forecast_gfs_coarse_pilot_20261027'
PYTHON=r'D:\anaconda\python.exe'
LEADS=(15,24,33,42)
TRAIN=(pd.Timestamp('2017-01-01'),pd.Timestamp('2018-02-20'))
EVAL=(pd.Timestamp('2018-03-01'),pd.Timestamp('2019-02-28'))
CAP=pd.Timestamp('2021-02-21 23:00:00',tz='Asia/Shanghai')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def state(status,**items):
    r=dict(status=status,utc=datetime.now(timezone.utc).isoformat(),**items)
    tmp=OUT/'supervisor_status.json.tmp';tmp.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(tmp,OUT/'supervisor_status.json')
    with (OUT/'supervisor_history.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    print(json.dumps(r,ensure_ascii=False),flush=True)

def alive(pid):
    try:
        p=psutil.Process(pid)
        if not p.is_running():return False
        args=' '.join(p.cmdline())
        return 'gfs_coarse_pilot_20261027.py' in args and ' download' in args
    except (psutil.NoSuchProcess,psutil.AccessDenied):return False

def source_gate():
    release=js(OUT/'reviewed_chain_release.json')
    assert release['download_and_trainer_review_passed'] and release['independent_audit_review_passed']
    for key in ['trainer','independent_auditor','reporter']:
        path=ROOT/release[key]['path'];assert path.is_file() and sha(path)==release[key]['sha256'],key
    assert sha(ROOT/'gfs_coarse_pilot_20261027.py')==js(OUT/'corrected_script_manifest.json')['corrected_script_sha256']
    assert release['trainer']['sha256']==js(OUT/'prefit_trainer_manifest.json')['trainer_sha256']
    return release

def resume_once():
    """One bounded service recovery after the saved circuit cooldown."""
    stop=OUT/'circuit_stop.json'
    if not stop.exists():raise RuntimeError('Missing circuit_stop.json: no documented safe recovery basis')
    attempted=OUT/'supervisor_recovery_attempt.json'
    if attempted.exists():raise RuntimeError('A recovery was already attempted; refusing repeated remote load')
    info=js(stop);remaining=info['trip_epoch']+300-time.time()
    if remaining>0:
        state('circuit_cooldown',remaining_seconds=round(remaining,1),previous_reason=info['reason'])
        while time.time()<info['trip_epoch']+300:time.sleep(min(15,max(1,info['trip_epoch']+300-time.time())))
    attempt=dict(attempted=True,start_utc=datetime.now(timezone.utc).isoformat(),reason='single bounded recovery after cooldown',max_recovery_attempts=1,maximum_concurrency=2)
    tmp=OUT/'supervisor_recovery_attempt.json.tmp';tmp.write_text(json.dumps(attempt,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(tmp,attempted)
    state('single_recovery_running',maximum_concurrency=2,automatic_further_retries=False)
    with (OUT/'recovery_stdout.log').open('ab') as a,(OUT/'recovery_stderr.log').open('ab') as b:
        proc=subprocess.run([PYTHON,'-u',str(ROOT/'gfs_coarse_pilot_20261027.py'),'download'],cwd=ROOT,stdout=a,stderr=b)
    attempt.update(exit_code=proc.returncode,end_utc=datetime.now(timezone.utc).isoformat())
    tmp.write_text(json.dumps(attempt,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(tmp,attempted)
    if proc.returncode!=0:raise RuntimeError(f'bounded GFS recovery exit_code={proc.returncode}; no further automatic retry; inspect recovery_stderr.log and circuit_stop.json')
    state('single_recovery_completed',exit_code=0)

def data_gate():
    done=js(OUT/'download_run_complete.json');assert done['all_first_fold_dates_requested'] and done['complete_receipts']==done['requested_days']==781
    req=js(OUT/'requested_dates.json');expected=[d.strftime('%Y-%m-%d') for d in pd.date_range(*TRAIN)]+[d.strftime('%Y-%m-%d') for d in pd.date_range(*EVAL)]
    assert len(expected)==781 and [r['target_date'] for r in req]==expected and len(set(expected))==781
    attempts=OUT/'request_attempts.jsonl';assert attempts.is_file()
    recorded=[]
    with attempts.open(encoding='utf-8') as f:
        for line in f:
            row=json.loads(line)
            if row.get('event')=='fetch':
                assert pd.Timestamp(row['valid_utc']).tz_convert('Asia/Shanghai')<=CAP
                recorded.append((row['cycle_utc'],row['lead'],row.get('attempt'),row.get('status')))
    assert recorded
    gfs_ok={};valid_files=0
    for date in expected:
        rec=js(OUT/'day_receipts'/f'{date}.json');assert rec['target_date']==date
        issue=pd.Timestamp(date,tz='Asia/Shanghai');cycle=issue.tz_convert('UTC')-pd.Timedelta(hours=16)
        assert pd.Timestamp(rec['cycle_utc'])==cycle and len(rec['leads'])==4
        for item,h in zip(rec['leads'],LEADS):
            assert item['lead']==h and pd.Timestamp(item['valid_utc'])==cycle+pd.Timedelta(hours=h)
            assert pd.Timestamp(item['valid_utc']).tz_convert('Asia/Shanghai')<=CAP
            assert item['status'] in ('verified','failed')
            if item['status']=='verified':
                assert pd.Timestamp(item['valid_local'])==pd.Timestamp(item['valid_utc'])
                assert sha(OUT/item['file'])==item['sha256'];valid_files+=1
        assert bool(rec['complete'])==all(x['status']=='verified' for x in rec['leads'])
        gfs_ok[date]=bool(rec['complete'])
    assert sum(gfs_ok.values())==done['successful_days']
    cal=pd.read_csv(ROOT/'outputs/forecast_hourly_chem_20261027/calendar_manifest.csv',dtype={'date':str})
    assert cal.date.is_unique
    dates=pd.to_datetime(cal.date);available=cal.date.map(gfs_ok).fillna(False).to_numpy(bool)
    train=dates.between(*TRAIN).to_numpy()&available&cal.paired_input_available.to_numpy(bool)&cal.complete24_target.to_numpy(bool)&cal.target_available.to_numpy(bool)
    eval_mask=dates.between(*EVAL).to_numpy()&available&cal.paired_input_available.to_numpy(bool)
    # The original target-source cap is rechecked inside the trainer.
    counts=dict(complete_dates=int(sum(gfs_ok.values())),train_matched=int(train.sum()),evaluation_inputs_matched=int(eval_mask.sum()),verified_lead_files=valid_files,attempt_log_records=len(recorded))
    coverage=pd.DataFrame({'date':expected,'complete':[gfs_ok[x] for x in expected]});coverage['month']=coverage.date.str[:7]
    coverage.groupby('month').agg(planned=('complete','size'),complete=('complete','sum')).to_csv(OUT/'prefit_GFS_coverage_by_month.csv')
    assert counts['train_matched']>=100 and counts['evaluation_inputs_matched']>=100,counts
    return counts

def run_stage(label,path,outputs):
    if all((OUT/p).is_file() for p in outputs):
        state(label+'_already_completed',outputs=outputs);return
    state(label+'_running',script=path)
    with (OUT/f'{label}_stdout.log').open('ab') as a,(OUT/f'{label}_stderr.log').open('ab') as b:
        proc=subprocess.run([PYTHON,'-u',str(ROOT/path)],cwd=ROOT,stdout=a,stderr=b)
    if proc.returncode!=0:raise RuntimeError(f'{label} exit_code={proc.returncode}; inspect {label}_stderr.log')
    assert all((OUT/p).is_file() for p in outputs),(label,outputs)
    state(label+'_completed',exit_code=proc.returncode,outputs=outputs)

def main():
    pid=int((OUT/'download_process_id.txt').read_text().strip());state('waiting_for_download',download_pid=pid)
    while alive(pid):time.sleep(15)
    state('download_process_exited',download_pid=pid)
    release=source_gate()
    done=js(OUT/'download_run_complete.json') if (OUT/'download_run_complete.json').exists() else {}
    if not done.get('all_first_fold_dates_requested',False):resume_once()
    counts=data_gate();state('prefit_gates_passed',**counts)
    # Guard against a partial prior fit. A completed run is not retrained.
    if (OUT/'fold_2018').exists() and not (OUT/'training_completion.json').is_file():raise RuntimeError('Partial fit directory exists; refuse duplicate fit')
    run_stage('training',release['trainer']['path'],['training_completion.json','fit_ledger.json','metrics.csv'])
    run_stage('independent_audit',release['independent_auditor']['path'],['independent_verification.json'])
    assert js(OUT/'independent_verification.json')['passed']
    run_stage('report',release['reporter']['path'],['report/本轮结论.md','report/report_receipt.json'])
    state('completed',**counts,training=js(OUT/'training_completion.json'),audit_passed=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    try:main()
    except BaseException as e:
        state('failed',error_type=type(e).__name__,error=str(e));raise
