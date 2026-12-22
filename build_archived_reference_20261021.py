"""Build a separate, missingness-preserving pollutant reference, not a label fix."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "diagnostics/daily_provenance_20261021"
OUT = ROOT / "data/archived_day_reference_v1_20261021"
CITIES = ["长沙", "湘潭", "株洲"]
CAP = "2021-02-21"


def dump(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build():
    OUT.mkdir(parents=True, exist_ok=False)
    dump(OUT / "contract_before_build.json", {
        "version": 1,
        "reference_kind": "archived_city_hourly_aggregate",
        "certified_official_city_daily": False,
        "original_targets_overwritten": False,
        "archive_hour_stamp_assumption": "Interval-ending hourly mean per historical HJ663; archive timezone remains as recorded",
        "daily_source_stamps": "D01..D+1 00",
        "PM25_NO2_aggregation": "Arithmetic mean of finite nonnegative city hourly fields; >=20 required; all24 flag also provided",
        "ozone": "Published city O3_8h_24h at D+1 00, requires >=14 finite nonnegative published O3_8h values among D08..D+1 00. Do not take max of city-mean O3_8h as if mean of station maxima.",
        "RI": "NO2_archived_mean + MDA8_published_end, a proxy with different averaging operators within the same day, NOT chemical conservation",
        "station_completeness_unknown": True,
        "source_certification_limit": "City-hour counts cannot certify each station's coverage or fixed station membership",
        "no_short_hour_average_substitution": True,
        "no_original_label_fallback": True,
        "no_interpolation": True,
        "same_day_estimation_availability": "Full day only after D+1 00 report is available; actual publication delay unverified; not advance prediction",
        "numerical_cap": CAP,
        "source_max_allowed_stamp": CAP + " 23:00:00",
        "training_boundary": "For every fold, latest source stamp must fall on or before training cutoff, not merely the daily label",
        "feature_scope": "Pollutants only; no claim that original meteorology time window has been recovered",
        "GAN_scope": "No GAN or predictor fitted here. New reference must be compared in a separate declared experiment, preserving original full scores.",
        "invalid_day_calendar": "Retain every date and NaN; never drop rows before constructing seven-day windows",
    })
    with np.load(SRC / "source_arrays.npz", allow_pickle=False) as a:
        dates, hourly, original = a["dates"], a["hourly"], a["original"]
    assert dates[-1] == CAP
    flat = hourly.reshape(-1, 3, 6)
    frames = {}
    for c, city in enumerate(CITIES):
        rows = []
        for i, date in enumerate(dates):
            date = str(date)
            start = i*24+1
            block = flat[start:start+24, c]
            closed = len(block) == 24
            endpoint = start+23
            pm = block[:, 0]
            no2 = block[:, 2]
            pm_n, no2_n = int(np.isfinite(pm).sum()), int(np.isfinite(no2).sum())
            pm_valid, no2_valid = closed and pm_n >= 20, closed and no2_n >= 20
            ozone_valid_values = flat[i*24+8:i*24+25, c, 4]
            ozone_n = int(np.isfinite(ozone_valid_values).sum())
            ozone_end = flat[endpoint,c,5] if closed else np.nan
            ozone_valid = closed and ozone_n >= 14 and np.isfinite(ozone_end)
            p = float(np.nanmean(pm)) if pm_valid else np.nan
            n = float(np.nanmean(no2)) if no2_valid else np.nan
            o = float(ozone_end) if ozone_valid else np.nan
            rows.append(dict(
                Date=date, city=city,
                original_PM25=original[i,c,0], original_NO2=original[i,c,1], original_MDA8=original[i,c,2],
                PM25_archived_mean=p, NO2_archived_mean=n, MDA8_published_end=o,
                RI_proxy_archived=n+o,
                PM25_hours=pm_n, NO2_hours=no2_n, ozone_8h_count=ozone_n,
                PM25_adequate=pm_valid, NO2_adequate=no2_valid, MDA8_adequate=bool(ozone_valid),
                all24_PM25=closed and pm_n == 24, all24_NO2=closed and no2_n == 24,
                source_window_closed=closed,
                source_stamp_start=str(pd.Timestamp(date)+pd.Timedelta(hours=1)),
                source_stamp_last=str(pd.Timestamp(date)+pd.Timedelta(hours=24)),
                original_cell_provenance="unknown", synthetic_target=False,
                reference_kind="archived_city_hourly_aggregate",
                station_coverage_verified=False,
            ))
        frames[city] = pd.DataFrame(rows)
        frames[city].to_csv(OUT / f"{city}.csv", index=False, encoding="utf-8-sig")
    usable = np.column_stack([f[["PM25_adequate","NO2_adequate","MDA8_adequate"]].all(axis=1) for f in frames.values()]).all(axis=1)
    pm_usable = np.column_stack([f.PM25_adequate for f in frames.values()]).all(axis=1)
    # Eight calendar rows = seven history days plus today's query.
    sequence = pd.Series(usable).rolling(8, min_periods=8).sum().eq(8).to_numpy()
    availability = pd.DataFrame(dict(
        date=dates, three_city_PM25_available=pm_usable,
        three_city_PM25_NO2_MDA8_available=usable,
        contiguous_history7_and_today_available=sequence,
        latest_source_stamp=frames["长沙"].source_stamp_last))
    availability.to_csv(OUT / "calendar_availability.csv", index=False, encoding="utf-8-sig")
    folds = [("2018","2018-02-21","2018-03-01","2019-02-28"),
             ("2019","2019-02-21","2019-03-01","2020-02-29"),
             ("2020","2020-02-22","2020-03-01",CAP)]
    fold_rows = []
    for fold, cutoff, start, end in folds:
        tr = (dates<=cutoff) & (availability.latest_source_stamp.to_numpy()<=cutoff+" 23:00:00")
        ev = (dates>=start) & (dates<=end)
        fold_rows.append(dict(fold=fold, cutoff=cutoff, evaluation_start=start, evaluation_end=end,
                              n_train_pollutants=int((tr&usable).sum()),
                              n_train_history7=int((tr&sequence).sum()),
                              n_eval_calendar=int(ev.sum()), n_eval_pollutants=int((ev&usable).sum()),
                              n_eval_history7=int((ev&sequence).sum()),
                              n_eval_PM25_allcities=int((ev&pm_usable).sum()),
                              train_latest_daily_label=str(dates[tr&usable][-1])))
    fold_frame = pd.DataFrame(fold_rows)
    fold_frame.to_csv(OUT / "fold_availability.csv", index=False, encoding="utf-8-sig")
    dump(OUT / "build_receipt.json", {
        "completed": True, "numeric_cap": CAP, "calendar_days": len(dates),
        "three_city_PM25_days": int(pm_usable.sum()),
        "three_city_all_pollutants_days": int(usable.sum()), "eligible_7day_sequences": int(sequence.sum()),
        "source_arrays_sha256": sha(SRC / "source_arrays.npz"), "builder_sha256": sha(Path(__file__)),
        "written_csv_hashes": {f.name:sha(f) for f in OUT.glob("*.csv")},
        "new_fits": 0, "new_synthetic_samples": 0,
        "original_data_replacements": 0, "source_unavailable_target_replacements": 0,
    })
    print(fold_frame.to_string(index=False))
    print(frames["长沙"][frames["长沙"].Date.isin(["2018-12-01","2019-09-21","2021-01-05",CAP])][
        ["Date","original_PM25","PM25_archived_mean","PM25_hours","NO2_archived_mean","MDA8_published_end"]].to_string(index=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    build()
