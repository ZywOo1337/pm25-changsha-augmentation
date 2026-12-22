"""Collection-only positional-date adapter; no fitting or protocol changes.

Review found inherited scorer indexes dates[position]. Passing a pandas Series
with the preserved subset index would use labels. Normalize dates to the ISO
NumPy array the historical scorer expects, before any collection attempt.
"""
import hashlib
import numpy as np
import pandas as pd
import run_rethink_probe_20261020 as run
original=run.scoring.scores
def positional_dates(dates,*args,**kwargs):
    value=np.asarray(pd.to_datetime(dates).strftime('%Y-%m-%d') if isinstance(dates,pd.DatetimeIndex)
                     else pd.to_datetime(dates).dt.strftime('%Y-%m-%d'),dtype=str)
    return original(value,*args,**kwargs)
if __name__=='__main__':
    assert not (run.OUT/'collection_interface_receipt.json').exists()
    run.dump(run.OUT/'collection_interface_receipt.json',dict(
        purpose='Normalize pandas Series dates to positional ISO array for inherited scorer; identified before first collect.',
        changed_training=False,changed_predictions=False,changed_scientific_protocol=False,new_fits=0,
        original_runner_sha256=run.sha(run.ROOT/'run_rethink_probe_20261020.py'),
        adapter_sha256=hashlib.sha256(open(__file__,'rb').read()).hexdigest()))
    run.scoring.scores=positional_dates
    run.collect()
