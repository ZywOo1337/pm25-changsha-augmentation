"""Repair post-fit completion logging only; never train or alter old artifacts."""
from pathlib import Path
import hashlib
import json
from datetime import datetime,timezone,timedelta
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/history_compatible_hybrid_20261017'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    receipt=OUT/'postfit_completion_log_recovery.json'
    if receipt.exists():raise FileExistsError(receipt)
    complete=json.loads((OUT/'run_complete.json').read_text(encoding='utf-8'))
    assert complete['completed'] and complete['actual_new_MLP_fits']==1
    hashes=json.loads((OUT/'source_hashes.json').read_text(encoding='utf-8'))
    for p,d in hashes.items():assert sha(p)==d,p
    inv=pd.read_csv(OUT/'fit_inventory.csv')
    assert len(inv[(inv.fit_type=='GAN')&(inv.actual_new_fits==1)])==9
    assert inv.loc[inv.fit_type.eq('MLP'),'actual_new_fits'].sum()==1
    before=(OUT/'progress.jsonl').read_bytes()
    events=[json.loads(x) for x in before.decode('utf-8').splitlines()]
    assert events[-1]['event']=='predictor_completed'
    assert not any(x['event']=='pilot_complete' for x in events)
    # The original run saved all outputs and checked frozen sources immediately
    # before its final logging helper rejected the duplicate 'time' keyword.
    row=dict(complete)
    row.update(event='pilot_complete',postfit_logging_recovered=True)
    with (OUT/'progress.jsonl').open('a',encoding='utf-8') as f:
        f.write(json.dumps(row,ensure_ascii=False)+'\n')
    data=dict(verified=True,time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        original_error="TypeError: dict() got multiple values for keyword argument 'time'",
        original_location='run_history_hybrid_20261017.py:event called after run_complete.json was saved',
        action='append missing pilot_complete journal event from existing completed result',
        training_sources_modified=False,checkpoints_modified=False,predictions_modified=False,
        real_network_fits=0,optimizer_updates=0,source_data_reads=0,
        completion_json_sha256=sha(OUT/'run_complete.json'),
        progress_before_sha256=hashlib.sha256(before).hexdigest(),
        progress_after_sha256=sha(OUT/'progress.jsonl'),recovery_script_sha256=sha(__file__),
        frozen_sources_verified=len(hashes))
    receipt.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(data,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
