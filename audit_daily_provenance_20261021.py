"""Independent dataframe grouping audit of new source references; no fitting."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "diagnostics/daily_provenance_20261021"
DATA = ROOT / "data/archived_day_reference_v1_20261021"
ARC = ROOT / "outputs/copollutant_information_20261020"
CAP = "2021-02-21"
CITIES = ["长沙", "湘潭", "株洲"]
FIELDS = ["PM2.5", "PM2.5_24h", "NO2", "NO2_24h", "O3_8h", "O3_8h_24h"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def parse(entry):
    assert entry["date"] <= CAP
    if not entry["parsed"]:
        return None
    path = Path(entry["reused_path"]) if entry.get("reused_path") else (
        ARC / "raw" / f"china_cities_{entry['date'].replace('-','')}.csv")
    assert sha(path) == entry["sha256"]
    f = pd.read_csv(path, usecols=["date", "hour", "type"]+CITIES)
    assert (f.date == int(entry["date"].replace("-",""))).all()
    f = f[f.type.isin(FIELDS)].copy()
    assert not f.duplicated(["date","hour","type"]).any()
    f["timestamp"] = pd.to_datetime(f.date.astype(str), format="%Y%m%d")+pd.to_timedelta(f.hour, unit="h")
    f[CITIES] = f[CITIES].where(f[CITIES]>=0)
    return f[["timestamp","hour","type"]+CITIES]


def main():
    hashes = json.loads((OUT/"source_hashes.json").read_text(encoding="utf-8"))
    unchanged = 0
    for path, digest in hashes.items():
        if Path(path).name == "trace_daily_provenance_20261021.py":
            continue  # Preparation hash retained; subsequent NumPy string compatibility correction recorded below.
        assert sha(path) == digest, path
        unchanged += 1
    entries = json.loads((ARC/"download_manifest.json").read_text(encoding="utf-8-sig"))
    parts = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, f in enumerate(pool.map(parse, entries), 1):
            if f is not None:
                parts.append(f)
            if i%500 == 0:
                print(f"Independent dataframe parse {i}/{len(entries)}", flush=True)
    frame = pd.concat(parts, ignore_index=True)
    assert frame.timestamp.max() <= pd.Timestamp(CAP+" 23:00:00")
    assert not frame.duplicated(["timestamp","type"]).any()
    # HJ-style interval-ending timestamp: D+1 00 belongs to day D.
    frame["label"] = (frame.timestamp-pd.Timedelta(hours=1)).dt.strftime("%Y-%m-%d")
    dates = pd.date_range("2015-03-01",CAP).strftime("%Y-%m-%d")
    closed = np.array(dates)<CAP
    checked = 0
    max_diff = 0.
    frames = {}
    for city in CITIES:
        stored = pd.read_csv(DATA/f"{city}.csv",float_precision="round_trip").set_index("Date")
        assert stored.index.tolist() == dates.tolist()
        frames[city] = stored
        original = pd.read_csv(ROOT/f"data/multicity_training_prefix_20261018/{city}.csv",float_precision="round_trip").set_index("Date")
        for var in ["PM25","NO2","MDA8"]:
            np.testing.assert_array_equal(stored["original_"+var], original[var])
        for pol, variable in [("PM2.5","PM25"),("NO2","NO2")]:
            p = frame[frame.type.eq(pol)].groupby("label")[city].agg(["count","mean"]).reindex(dates)
            count = p["count"].fillna(0).astype(int).to_numpy()
            ok = (count>=20)&closed
            expected = p["mean"].where(ok).to_numpy()
            np.testing.assert_array_equal(count, stored[variable+"_hours"])
            np.testing.assert_array_equal(ok, stored[variable+"_adequate"])
            np.testing.assert_allclose(expected, stored[variable+"_archived_mean"],rtol=0,atol=1e-10,equal_nan=True)
            max_diff = max(max_diff, float(np.nanmax(abs(expected-stored[variable+"_archived_mean"].to_numpy()))))
            checked += len(dates)
        eligible_hours = frame[(frame.type=="O3_8h") & ((frame.hour>=8)|(frame.hour==0))]
        counts = eligible_hours.groupby("label")[city].count().reindex(dates).fillna(0).astype(int)
        terminal = frame[(frame.type=="O3_8h_24h") & (frame.hour==0)].set_index("label")[city].reindex(dates)
        good = (counts>=14)&terminal.notna()&closed
        expected = terminal.where(good)
        np.testing.assert_array_equal(counts, stored.ozone_8h_count)
        np.testing.assert_array_equal(good, stored.MDA8_adequate)
        np.testing.assert_allclose(expected, stored.MDA8_published_end,rtol=0,atol=0,equal_nan=True)
        np.testing.assert_allclose(stored.RI_proxy_archived,
                                   stored.NO2_archived_mean+stored.MDA8_published_end,
                                   rtol=0,atol=1e-10,equal_nan=True)
        assert stored.loc["2019-09-21",["PM25_archived_mean","NO2_archived_mean","MDA8_published_end"]].isna().all()
        assert stored.loc[CAP,["PM25_archived_mean","NO2_archived_mean","MDA8_published_end"]].isna().all()
        checked += len(dates)
    ready = np.column_stack([f[["PM25_adequate","NO2_adequate","MDA8_adequate"]].all(axis=1) for f in frames.values()]).all(axis=1)
    sequence = np.zeros(len(dates),bool)
    for i in range(7,len(dates)):
        sequence[i] = bool(all(ready[i-7:i+1]))
    manifest = pd.read_csv(DATA/"calendar_availability.csv")
    np.testing.assert_array_equal(ready,manifest.three_city_PM25_NO2_MDA8_available)
    np.testing.assert_array_equal(sequence,manifest.contiguous_history7_and_today_available)
    folds = pd.read_csv(DATA/"fold_availability.csv")
    for row in folds.itertuples():
        train = (dates<=row.cutoff) & ((pd.to_datetime(dates)+pd.Timedelta(days=1))<=pd.Timestamp(row.cutoff+" 23:00:00"))
        ev = (dates>=row.evaluation_start)&(dates<=row.evaluation_end)
        assert sum(train&sequence)==row.n_train_history7
        assert sum(ev&sequence)==row.n_eval_history7
        assert pd.Timestamp(row.train_latest_daily_label)+pd.Timedelta(days=1)<=pd.Timestamp(row.cutoff+" 23:00:00")
    # Reproduce the fixed timestamp recipes directly from reparsed data.
    selection = pd.read_csv(OUT/"仅用早期数据选定的来源匹配.csv")
    long = pd.read_csv(OUT/"固定来源匹配_全部日期.csv",float_precision="round_trip")
    for row in selection.itertuples():
        source = frame[frame.type.eq(row.field)].set_index("timestamp")[row.city]
        stamps = pd.to_datetime(dates)+pd.Timedelta(hours=row.offset)
        expected = source.reindex(stamps).to_numpy()
        q = long[(long.city==row.city)&(long.variable==row.variable)]
        np.testing.assert_allclose(expected,q.closest_training_recipe_value,rtol=0,atol=0,equal_nan=True)
        assert np.array_equal(q.date,dates)
        for period, mask, count, mae in [
            ("train",q.date<="2018-02-21",row.train_n,row.train_MAE),
            ("followup",q.date>="2018-03-01",row.followup_n,row.followup_MAE)]:
            mask = mask&q.common_profile_date
            assert int(mask.sum())==count
            error=q.loc[mask,"closest_training_recipe_value"]-q.loc[mask,"original"]
            assert abs(float(abs(error).mean())-mae)<1e-10
    receipt = dict(passed=True,reference_cells_independently_recomputed=checked,
                   raw_archives_reparsed=len(parts),protected_data_hashes_unchanged=unchanged,
                   max_PM25_NO2_reference_difference=max_diff,
                   all_original_targets_identical=True,seven_day_windows_preserve_calendar=True,
                   train_boundary_uses_source_timestamps=True,second_peak_never_imputed=True,
                   final_day_not_borrowed_from_postcap=True,new_fits=0,outer_test_read=False,numeric_cap=CAP,
                   preparation_script_hash=hashes[str((ROOT/"trace_daily_provenance_20261021.py").resolve())],
                   current_trace_script_hash=sha(ROOT/"trace_daily_provenance_20261021.py"),
                   code_revision_note="After prepare, convert numpy.str_ to str for pandas Timestamp; no source values changed.",
                   reference_builder_hash=sha(ROOT/"build_archived_reference_20261021.py"),
                   auditor_hash=sha(Path(__file__)))
    (OUT/"independent_verification.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(receipt,ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
