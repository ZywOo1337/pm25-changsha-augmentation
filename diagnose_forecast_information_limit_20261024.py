"""Read-only diagnostic of already cached, strictly pre-target hourly evidence."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'diagnostics/daily_provenance_20261021/source_arrays.npz'
OUT=ROOT/'diagnostics/forecast_information_limit_20261024'
CAP='2021-02-21'
ANCHORS=['2018-12-01','2019-09-21','2021-01-05','2020-12-28','2021-01-28']

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with np.load(SRC,allow_pickle=False) as z:
        dates=z['dates']
        assert dates[-1] == CAP and np.all(dates <= CAP)
        assert np.array_equal(dates,pd.date_range(str(dates[0]),CAP).strftime('%Y-%m-%d'))
        fields=z['fields'].tolist();cities=z['cities'].tolist()
        hourly=z['hourly'] # Only after the cap and uninterrupted calendar checks.
    pm=hourly[:,:,:,fields.index('PM2.5')].reshape(-1,len(cities))
    stamps=pd.date_range(str(dates[0]),periods=len(pm),freq='h')
    series=pd.DataFrame(pm,index=stamps,columns=cities)
    rows=[];hours=[];last7=[]
    for anchor in ANCHORS:
        issue=pd.Timestamp(anchor)
        for city in cities:
            old=series.loc[issue-pd.Timedelta(hours=47):issue-pd.Timedelta(hours=24),city]
            recent=series.loc[issue-pd.Timedelta(hours=26):issue-pd.Timedelta(hours=3),city]
            assert len(old)==24 and len(recent)==24
            row={'target_date':anchor,'city':city,'issue_time':str(issue),
                 'old_start':str(old.index[0]),'old_end':str(old.index[-1]),
                 'old_count':int(old.count()),'old_mean_if_ge20':old.mean() if old.count()>=20 else np.nan,
                 'candidate_start':str(recent.index[0]),'candidate_end':str(recent.index[-1]),
                 'candidate_count':int(recent.count()),
                 'candidate_mean_if_ge20':recent.mean() if recent.count()>=20 else np.nan,
                 'candidate_partial_mean_diagnostic_only':recent.mean(),
                 'candidate_last_hour':recent.iloc[-1],
                 'candidate_first6_count':int(recent.iloc[:6].count()),
                 'candidate_first6_mean':recent.iloc[:6].mean(),
                 'candidate_last6_count':int(recent.iloc[-6:].count()),
                 'candidate_last6_mean':recent.iloc[-6:].mean(),
                 'candidate_last6_minus_first6':recent.iloc[-6:].mean()-recent.iloc[:6].mean(),
                 'assumed_latency_hours':3,'latency_verified':False}
            rows.append(row)
            h=series.loc[issue-pd.Timedelta(hours=50):issue-pd.Timedelta(hours=3),city]
            for stamp,value in h.items():
                assert stamp<issue and stamp+pd.Timedelta(hours=3)<=issue
                hours.append({'target_date':anchor,'city':city,'archive_timestamp':str(stamp),
                              'PM25':value,'assumed_available':str(stamp+pd.Timedelta(hours=3))})
            for age in range(7):
                end=issue-pd.Timedelta(hours=3,days=age);start=end-pd.Timedelta(hours=23)
                block=series.loc[start:end,city]
                assert len(block)==24 and end+pd.Timedelta(hours=3)<=issue
                last7.append({'target_date':anchor,'city':city,'window_age_days':age,
                              'source_start':str(start),'source_end':str(end),
                              'valid_hours':int(block.count()),
                              'mean_if_ge20':block.mean() if block.count()>=20 else np.nan})
    summary=pd.DataFrame(rows)
    summary.to_csv(OUT/'fixed_peaks_past_information.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(hours).to_csv(OUT/'fixed_peaks_recent_hourly_PM.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(last7).to_csv(OUT/'fixed_peaks_seven_rolling_windows.csv',index=False,encoding='utf-8-sig')
    coverage=[]
    for date in pd.date_range('2018-03-01',CAP):
        row={'target_date':str(date.date())}
        for city in cities:
            for age in range(7):
                end=date-pd.Timedelta(hours=3,days=age);start=end-pd.Timedelta(hours=23)
                block=series.loc[start:end,city]
                assert len(block)==24 and end<date
                row[f'{city}_hours_age{age}']=int(block.count())
        coverage.append(row)
    cov=pd.DataFrame(coverage)
    cov.to_csv(OUT/'rolling_history_coverage_all_calendar_dates.csv',index=False,encoding='utf-8-sig')
    covsum={'calendar_days':len(cov),
            'all_three_cities_latest_24h_ge20':int(cov[[f'{c}_hours_age0' for c in cities]].ge(20).all(axis=1).sum()),
            'at_least_one_city_latest_24h_ge20':int(cov[[f'{c}_hours_age0' for c in cities]].ge(20).any(axis=1).sum()),
            'all_three_cities_all_seven_windows_ge20':int(cov.drop(columns=['target_date']).ge(20).all(axis=1).sum())}
    (OUT/'coverage_summary.json').write_text(json.dumps(covsum,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'audit.json').write_text(json.dumps({
        'cap':CAP,'source':str(SRC),'source_sha256':hashlib.sha256(SRC.read_bytes()).hexdigest(),
        'loaded_daily_start':str(dates[0]),'loaded_daily_end':str(dates[-1]),
        'hourly_shape':list(hourly.shape),'cities':cities,'fields':fields,
        'read_original_array':False,'new_model_fits':0,'target_or_future_hours_extracted':False,
        'latest_extracted_hour':max(h['archive_timestamp'] for h in hours),
        'candidate_issue':'target D00; past rolling24h ending D-1 21:00; 3h assumed publication delay',
        'old_issue':'target D00; day D-2 mean ending D-1 00:00; 24h assumed publication delay',
        'source_time_timezone_verified':False,'publication_latency_verified':False,
        'interpretation':'Available cached archive is a retrospective source. Past timestamps do not certify live publication availability. Diagnostic signals are not model performance.',
    },ensure_ascii=False,indent=2),encoding='utf-8')
    print(summary.to_string(index=False))
    print(covsum)

if __name__=='__main__':main()
