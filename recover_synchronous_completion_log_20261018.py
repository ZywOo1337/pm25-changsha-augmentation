"""Recover only the missing final progress record after completed six fits."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import hashlib
import json
import csv

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/synchronous_state_20261018'


def js(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    receipt=OUT/'completion_log_recovery.json'
    assert not receipt.exists(),'Never repeat recovery or refit.'
    complete=js(OUT/'run_complete.json')
    assert complete['completed'] and complete['actual_new_predictor_fits']==6
    with (OUT/'fit_inventory.csv').open(encoding='utf-8',newline='') as f:inventory=list(csv.DictReader(f))
    assert len(inventory)==6 and all(row['optimizer_steps']=='1800' for row in inventory)
    for p,h in js(OUT/'source_hashes.json').items():assert sha(p)==h,p
    records=[json.loads(line) for line in (OUT/'progress.jsonl').read_text(encoding='utf-8').splitlines()]
    assert sum(r['event']=='predictor_completed' for r in records)==6
    assert not any(r['event']=='experiment_completed' for r in records)
    record=dict(complete,event='experiment_completed',log_recovery=True,
                recovery_time=datetime.now(timezone(timedelta(hours=8))).isoformat())
    with (OUT/'progress.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
    result=dict(recovered=True,original_training_process_exit_code=1,
        original_error="TypeError: dict() got multiple values for keyword argument 'time'",
        original_error_stage='final progress event after all six fits, screening decision, unchanged-source check and run_complete.json were saved',
        new_model_fits=0,optimizer_steps=0,new_GAN_fits=0,checkpoints_modified=0,predictions_modified=0,
        training_runner_modified=False,run_complete_modified=False,actual_completed_fits=6,
        recovery_script_sha256=sha(__file__),run_complete_sha256=sha(OUT/'run_complete.json'))
    receipt.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
