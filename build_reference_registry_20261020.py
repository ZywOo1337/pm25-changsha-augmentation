"""All capped dates, no target replacement and no new download/training."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/pipeline_bug_audit_20261020'
RAW=ROOT/'outputs/copollutant_information_20261020'
PREFIX=ROOT/'data/multicity_training_prefix_20261018'
CITIES=['长沙','湘潭','株洲']
CAP='2021-02-21'

def sha(data):return hashlib.sha256(data).hexdigest()

def scan(entry):
    date=entry['date'];assert date<=CAP
    path=Path(entry['reused_path']) if entry.get('reused_path') else RAW/'raw'/f"china_cities_{date.replace('-','')}.csv"
    records=[]
    if not entry.get('parsed'):
        for city in CITIES:records.append(dict(date=date,city=city,archive_valid_hours=0,archive_daily_mean=np.nan,
            archive_status='source_unavailable',archive_path='',archive_sha256='',archive_url=entry['url']))
        return records
    data=path.read_bytes();assert sha(data)==entry['sha256'],path
    frame=pd.read_csv(io.BytesIO(data),usecols=['date','hour','type']+CITIES)
    assert (frame.date.astype(str)==date.replace('-','')).all()
    pm=frame[frame.type.eq('PM2.5')]
    assert pm.hour.is_unique and pm.hour.between(0,23).all() and (pm.hour%1==0).all()
    for city in CITIES:
        values=pd.to_numeric(pm[city],errors='raise').to_numpy(float);valid=np.isfinite(values)&(values>=0);n=int(valid.sum())
        records.append(dict(date=date,city=city,archive_valid_hours=n,archive_daily_mean=float(values[valid].mean()) if n>=20 else np.nan,
            archive_status='coverage_at_least_20h' if n>=20 else 'insufficient_hourly_coverage',archive_path=str(path.resolve()),
            archive_sha256=entry['sha256'],archive_url=entry['url']))
    return records

def main():
    manifest_bytes=(RAW/'download_manifest.json').read_bytes();entries=json.loads(manifest_bytes)
    assert [e['date'] for e in entries]==pd.date_range('2015-03-01',CAP).strftime('%Y-%m-%d').tolist()
    rows=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for n,records in enumerate(pool.map(scan,entries),1):
            rows.extend(records)
            if n%500==0:print(f'audited {n}/{len(entries)} source days',flush=True)
    archive=pd.DataFrame(rows);parts=[];prefix_hashes={}
    for city in CITIES:
        path=PREFIX/f'{city}.csv';prefix_hashes[str(path.resolve())]=sha(path.read_bytes())
        f=pd.read_csv(path,float_precision='round_trip',usecols=['Date','PM25']).rename(columns={'Date':'date','PM25':'reference_pm25'})
        f['city']=city;parts.append(f)
    original=pd.concat(parts,ignore_index=True);assert original.date.max()==CAP
    registry=original.merge(archive,on=['date','city'],validate='one_to_one')
    assert len(registry)==6555
    registry['reference_kind']='provided_final_table_unknown'
    registry['reference_day_window']='unknown'
    registry['original_or_imputed']='unknown'
    registry['archive_window']='file-date hours 00-23; timezone not independently verified'
    registry['archive_is_certified_replacement']=False
    registry['reference_is_physical']=registry.reference_pm25.ge(0)
    registry.to_csv(OUT/'reference_provenance_registry.csv',index=False,encoding='utf-8-sig')
    # Separate capped reference for the corrected evaluation CLI, from source
    # CSVs rather than the observed column embedded in prediction exports.
    cs=registry[registry.city.eq('长沙')].copy();pieces=[]
    for fold,start,end in [('2018','2018-03-01','2019-02-28'),('2019','2019-03-01','2020-02-29'),('2020','2020-03-01',CAP)]:
        item=cs[cs.date.between(start,end)][['date','reference_pm25']].copy();item['fold']=fold;pieces.append(item)
    reference=pd.concat(pieces,ignore_index=True);assert len(reference)==1089
    reference.to_csv(OUT/'evaluation_reference.csv',index=False)
    summary=[]
    for city,f in registry.groupby('city'):
        summary.append(dict(city=city,rows=len(f),archive_covered_days=int(f.archive_daily_mean.notna().sum()),
            archive_incomplete_or_absent_days=int(f.archive_daily_mean.isna().sum()),unknown_original_target_provenance_days=len(f)))
    receipt=dict(completed=True,numeric_cap=CAP,registry_rows=len(registry),unique_dates=len(entries),summary=summary,
        research_coverage_rule_minimum_hours=20,coverage_rule_not_claimed_regulatory=True,
        original_targets_replaced=0,archive_values_used_as_inputs=0,day_window_unknown=True,
        source_hashes=prefix_hashes,archive_manifest_sha256=sha(manifest_bytes),
        original_label_and_archive_mean_not_assumed_same_time_window=True)
    (OUT/'reference_registry_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(receipt,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
