"""Source-field/time fingerprint and explicit alternative reference ledger.

No fitting, target substitution, input substitution, or curve shifting.
"""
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
ARC = ROOT / "outputs/copollutant_information_20261020"
PREFIX = ROOT / "data/multicity_training_prefix_20261018"
CAP = "2021-02-21"
CITIES = ["长沙", "湘潭", "株洲"]
FIELDS = ["PM2.5", "PM2.5_24h", "NO2", "NO2_24h", "O3_8h", "O3_8h_24h"]
VARIABLES = ["PM25", "NO2", "MDA8"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding="utf-8")


def read_day(entry):
    assert entry["date"] <= CAP
    array = np.full((24, 3, len(FIELDS)), np.nan)
    if not entry["parsed"]:
        return array, None
    path = Path(entry["reused_path"]) if entry.get("reused_path") else (
        ARC / "raw" / f"china_cities_{entry['date'].replace('-', '')}.csv")
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    assert digest == entry["sha256"]
    frame = pd.read_csv(io.BytesIO(content), usecols=["date", "hour", "type"] + CITIES)
    assert frame.date.astype(str).eq(entry["date"].replace("-", "")).all()
    assert not frame.duplicated(["hour", "type"]).any()
    assert frame.hour.between(0, 23).all()
    for k, field in enumerate(FIELDS):
        q = frame[frame.type.eq(field)]
        values = q[CITIES].to_numpy(float)
        values[values < 0] = np.nan
        array[q.hour.to_numpy(int), :, k] = values
    return array, (str(path.resolve()), digest)


def csv(name, frame):
    frame.to_csv(OUT / name, index=False, encoding="utf-8-sig")


def prepare():
    OUT.mkdir(parents=True, exist_ok=False)
    dump(OUT / "protocol_before_analysis.json", {
        "question": "Do final-table rows resemble hourly aggregates or a published 24-hour field at a fixed timestamp?",
        "numeric_cap": CAP,
        "original_table_unchanged": True,
        "new_fits": 0,
        "training_prefix_for_profile_ranking": ["2015-03-01", "2018-02-21"],
        "historical_followup": ["2018-03-01", CAP],
        "candidate_snapshot_hours_relative_to_date_midnight": list(range(48)),
        "candidate_fields": {"PM25": ["PM2.5", "PM2.5_24h"],
                             "NO2": ["NO2", "NO2_24h"],
                             "MDA8": ["O3_8h", "O3_8h_24h"]},
        "pairing": "Same eligible dates for ALL48 offsets and both fields, per city and variable. Compare robust median/MAE without outlier exclusions.",
        "ranking_rule": "Lowest training-prefix MAE then median absolute error, then earliest offset; historical followup only checks selected recipe.",
        "hourly_aggregate_offsets": [0, 1, 6],
        "mean0": "archive stamps D00..D23",
        "mean1": "archive stamps D01..D+1 00; interval-ending stamp convention",
        "mean6": "archive stamps D06..D+1 05; prior exploratory alignment sensitivity",
        "window_boundary": "Never read D+1 past numeric cap; unsupported aggregate remains missing",
        "alternative_reference": "Separate archived hourly arithmetic mean with counts and validity flags, not official certified city daily result",
        "minimum_coverage": 20,
        "strict_sensitivity_coverage": 24,
        "unverified_source_status": "No scalar numeric closeness or decimal pattern becomes an original/imputed flag.",
        "peak_recovery": "Do not impute or replace 2019-09-21; report whether any planned source supports full mean.",
        "patent_core": "AP/GAN/DI-RI method unchanged. Reference validation precedes new training.",
        "no_outer_test": True,
        "repeated_historical_development": True,
    })
    manifest_path = ARC / "download_manifest.json"
    entries = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    dates = np.array([e["date"] for e in entries])
    assert dates.tolist() == pd.date_range("2015-03-01", CAP).strftime("%Y-%m-%d").tolist()
    hashes = {str(manifest_path.resolve()): sha(manifest_path), str(Path(__file__).resolve()): sha(__file__)}
    arrays = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        for i, (array, src) in enumerate(executor.map(read_day, entries), 1):
            arrays.append(array)
            if src:
                hashes[src[0]] = src[1]
            if i % 500 == 0:
                print(f"Reparsed cached archives: {i}/{len(entries)}", flush=True)
    hourly = np.stack(arrays)
    original = []
    for city in CITIES:
        path = PREFIX / f"{city}.csv"
        labels = pd.read_csv(path, usecols=["Date"], dtype=str)
        assert labels.Date.tolist() == dates.tolist()
        frame = pd.read_csv(path, float_precision="round_trip")
        original.append(frame[VARIABLES].to_numpy(float))
        hashes[str(path.resolve())] = sha(path)
    original = np.stack(original, axis=1)
    np.savez_compressed(OUT / "source_arrays.npz", dates=dates, fields=np.array(FIELDS),
                        cities=np.array(CITIES), original=original, hourly=hourly)
    dump(OUT / "source_hashes.json", hashes)
    dump(OUT / "prepared.json", {"completed": True, "source_files": len(hashes), "days": len(dates)})


def calculate():
    with np.load(OUT / "source_arrays.npz", allow_pickle=False) as z:
        dates, original, hourly = z["dates"], z["original"], z["hourly"]
    n = len(dates)
    flat = hourly.reshape(-1, 3, len(FIELDS))
    # Each row explicitly reports all candidate timestamp fields, including missingness.
    snap = np.full((n, 48, 3, len(FIELDS)), np.nan)
    for offset in range(48):
        index = np.arange(n) * 24 + offset
        valid = index < len(flat)
        snap[valid, offset] = flat[index[valid]]
    rows = []
    selected = []
    selected_daily = []
    for c, city in enumerate(CITIES):
        for k, variable in enumerate(VARIABLES):
            channels = [2*k, 2*k+1]
            all_candidates = snap[:, :, c, channels]
            common = np.isfinite(all_candidates).all(axis=(1, 2))
            # Avoid NumPy advanced-index axis surprises in actual field accesses.
            assert int(common.sum()) > 300
            label = original[:, c, k]
            for period, date_mask in [
                ("training_prefix", dates <= "2018-02-21"),
                ("historical_followup", dates >= "2018-03-01"),
            ]:
                mask = common & date_mask
                for field in channels:
                    for offset in range(48):
                        values = snap[:, offset, c, field]
                        error = values[mask]-label[mask]
                        rows.append(dict(city=city, variable=variable, period=period,
                                         field=FIELDS[field], offset=offset, n=int(mask.sum()),
                                         MAE=float(np.mean(abs(error))), RMSE=float(np.sqrt(np.mean(error**2))),
                                         median_abs=float(np.median(abs(error))),
                                         within_1=float((abs(error)<=1).mean()),
                                         within_5=float((abs(error)<=5).mean())))
            candidates = pd.DataFrame(rows)
            candidates = candidates[(candidates.city.eq(city)) & candidates.variable.eq(variable) &
                                    candidates.period.eq("training_prefix")]
            pick = candidates.sort_values(["MAE", "median_abs", "offset", "field"]).iloc[0]
            v = snap[:, int(pick.offset), c, FIELDS.index(pick.field)]
            follow = next(r for r in rows if r["city"] == city and r["variable"] == variable
                          and r["period"] == "historical_followup" and r["field"] == pick.field
                          and r["offset"] == int(pick.offset))
            selected.append(dict(city=city, variable=variable, field=pick.field, offset=int(pick.offset),
                                 train_n=int(pick.n), train_MAE=pick.MAE, train_median_abs=pick.median_abs,
                                 followup_n=follow["n"], followup_MAE=follow["MAE"],
                                 followup_median_abs=follow["median_abs"], followup_within1=follow["within_1"]))
            for i, date in enumerate(dates):
                selected_daily.append(dict(date=date, city=city, variable=variable,
                                           original=label[i], closest_training_recipe_value=v[i],
                                           source_timestamp=str(pd.Timestamp(str(date))+pd.Timedelta(hours=int(pick.offset))),
                                           field=pick.field, available=bool(np.isfinite(v[i])),
                                           common_profile_date=bool(common[i]),
                                           signed_difference=v[i]-label[i]))
    profile = pd.DataFrame(rows)
    choices = pd.DataFrame(selected)
    daily = pd.DataFrame(selected_daily)
    csv("全部字段与时间_配对核查.csv", profile)
    csv("仅用早期数据选定的来源匹配.csv", choices)
    csv("固定来源匹配_全部日期.csv", daily)

    ledger = []
    aggregate_profiles = []
    for offset in [0, 1, 6]:
        # Preserve the full calendar, no mean is returned without explicit coverage.
        for i, date in enumerate(dates):
            start = i*24+offset
            block = flat[start:start+24]
            for c, city in enumerate(CITIES):
                values = block[:, c, 0]
                count = int(np.isfinite(values).sum())
                closed = len(block) == 24
                accepted = closed and count >= 20
                mean = float(np.nanmean(values)) if count else np.nan
                ledger.append(dict(date=date, city=city, window_start_hour=offset,
                                   source_start=str(pd.Timestamp(str(date))+pd.Timedelta(hours=offset)),
                                   source_last=str(pd.Timestamp(str(date))+pd.Timedelta(hours=offset+23)),
                                   final_table_PM25=original[i,c,0], available_hours=count,
                                   entire_window_inside_cap=closed, valid_ge20=accepted,
                                   valid_all24=closed and count==24,
                                   partial_mean_for_diagnosis_only=mean,
                                   archived_reference=mean if accepted else np.nan,
                                   final_table_provenance="unknown",
                                   original_vs_imputed="unknown",
                                   reference_status=("archived_hourly_aggregate_not_official_daily" if accepted
                                                     else "insufficient_source_coverage"),
                                   anomaly_score_used=False))
    ledger = pd.DataFrame(ledger)
    csv("独立档案参考台账_原表不改.csv", ledger)
    for city, q in ledger.groupby("city"):
        common = q.groupby("date").valid_ge20.all()
        for period, dm in [("training_prefix", q.date<="2018-02-21"),
                           ("historical_followup", q.date>="2018-03-01")]:
            for offset, group in q[dm & q.date.map(common)].groupby("window_start_hour"):
                er = group.archived_reference-group.final_table_PM25
                aggregate_profiles.append(dict(city=city, period=period, offset=int(offset), n=len(group),
                                               MAE=float(abs(er).mean()), RMSE=float(np.sqrt(np.mean(er**2))),
                                               median_abs=float(abs(er).median())))
    csv("三种日均窗口_同日期比较.csv", pd.DataFrame(aggregate_profiles))
    coverage = ledger.groupby(["city", "window_start_hour"]).agg(
        calendar_days=("date","size"), valid_ge20=("valid_ge20","sum"),
        valid_all24=("valid_all24","sum")).reset_index()
    csv("三城档案可用性.csv", coverage)
    peaks = ledger[ledger.date.isin(["2018-12-01", "2019-09-21", "2021-01-05"])]
    csv("三个峰_所有窗口来源.csv", peaks)
    csv("第二峰_固定来源匹配.csv", daily[daily.date.eq("2019-09-21")])
    print(choices.to_string(index=False))
    print(coverage.to_string(index=False))
    print(peaks[peaks.city.eq("长沙")][["date","window_start_hour","available_hours","archived_reference"]].to_string(index=False))
    dump(OUT / "calculated.json", {"completed": True, "new_fits": 0, "original_replacements": 0})


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "prepare":
        prepare()
    elif sys.argv[1] == "calculate":
        calculate()
