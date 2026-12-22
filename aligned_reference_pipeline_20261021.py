"""Explicit archived-reference adapter; calendar gaps are never compressed.

This is a separate research target, not a repair/replacement of supplied labels.
The downstream predictor uses current environmental and neighbour information.
The GAN alone requires seven preceding contiguous, complete calendar days.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from pm25_evaluation import scores

ROOT = Path(__file__).resolve().parent
REF = ROOT / "data/archived_day_reference_v1_20261021"
OLD = ROOT / "data/multicity_training_prefix_20261018"
CAP = "2021-02-21"
CITIES = ["长沙", "湘潭", "株洲"]
PRIMITIVES = ["PM25", "MDA8", "NO2", "BLH", "RH", "SLP", "SSR", "T2m", "TCC",
              "U10", "V10", "U100", "V100", "U500", "V500", "U850", "V850", "TP"]
FULL = PRIMITIVES + ["WS", "DI", "RI_proxy"]
NEIGH = ["XT_same_day_PM", "ZZ_same_day_PM"]
FEATURES = FULL[1:] + NEIGH
FOLDS = [("2018", "2018-02-21", "2018-03-01", "2019-02-28"),
         ("2019", "2019-02-21", "2019-03-01", "2020-02-29"),
         ("2020", "2020-02-22", "2020-03-01", CAP)]


def read_prefix(path):
    # Inspect date column before materializing any numeric values.
    labels = pd.read_csv(path, usecols=["Date"], dtype=str).Date
    dates = pd.to_datetime(labels)
    if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError("Invalid calendar")
    if str(labels.iloc[-1]) > CAP or not dates.diff().iloc[1:].eq(pd.Timedelta(days=1)).all():
        raise ValueError("Access cap or continuous-calendar contract violated")
    f = pd.read_csv(path, float_precision="round_trip")
    assert f.Date.tolist() == labels.tolist()
    return f


def load():
    ref = {c: read_prefix(REF / f"{c}.csv") for c in CITIES}
    source = read_prefix(OLD / "长沙.csv")
    dates = source.Date.to_numpy()
    assert all(np.array_equal(f.Date, dates) for f in ref.values())
    f = source[["Date"] + PRIMITIVES].copy()
    # Explicit separate columns: no implicit label fallback into missing days.
    for col, new in [("PM25", "PM25_archived_mean"), ("NO2", "NO2_archived_mean"),
                     ("MDA8", "MDA8_published_end")]:
        f[col] = ref["长沙"][new]
    before = f.RH.copy()
    f["RH"] = f.RH.clip(0, 100)
    changes = [dict(date=dates[i], column="RH", before=float(before.iloc[i]),
                    after=float(f.RH.iloc[i])) for i in np.flatnonzero(before != f.RH)]
    f["WS"] = np.hypot(f.U10, f.V10)
    f["DI"] = f.BLH * f.WS
    f["RI_proxy"] = f.NO2 + f.MDA8
    for name, city in zip(NEIGH, CITIES[1:]):
        f[name] = ref[city].PM25_archived_mean
    pollutant_complete = np.logical_and.reduce([
        np.isfinite(r[["PM25_archived_mean", "NO2_archived_mean", "MDA8_published_end"]]).all(axis=1)
        for r in ref.values()])
    met_complete = np.isfinite(f[PRIMITIVES[3:]]).all(axis=1).to_numpy()
    domain = ((f[["BLH", "SLP", "SSR", "T2m", "TP"]] >= 0).all(axis=1)
              & f.RH.between(0, 100) & f.TCC.between(0, 1)).to_numpy()
    if not (met_complete & domain).all():
        raise ValueError("Unexpected original meteorology defect: needs separate declared repair")
    complete = pollutant_complete & met_complete & domain
    sequence = pd.Series(complete).rolling(8, min_periods=8).sum().eq(8).to_numpy()
    last = ref["长沙"].source_stamp_last.to_numpy()
    for r in ref.values():
        assert np.array_equal(last, r.source_stamp_last)
    calendar = pd.DataFrame(dict(date=dates, evaluable=complete, gan_history7=sequence,
                                 source_stamp_last=last, pollutant_complete=pollutant_complete,
                                 meteorology_complete=met_complete, meteorology_domain=domain))
    calendar["original_reference_pm25"] = source.PM25
    calendar["archive_reference_pm25"] = f.PM25
    return f, calendar, changes


def fold_ids(calendar, fold):
    _, cutoff, start, stop = fold
    train = ((calendar.date <= cutoff)
             & (calendar.source_stamp_last <= cutoff + " 23:00:00")
             & calendar.evaluable)
    history = train & calendar.gan_history7
    evaluation = calendar.date.between(start, stop)
    return np.flatnonzero(train), np.flatnonzero(history), np.flatnonzero(evaluation)


def inputs(frame):
    """Inference ignores today's Changsha PM target and all provenance columns."""
    x = frame[FEATURES].to_numpy(float)
    if not np.isfinite(x).all():
        raise ValueError("Unavailable current inputs; no hidden imputation")
    return x, frame[NEIGH].mean(axis=1).to_numpy()


def evaluate_calendar(dates, y, p, declared_available):
    """Explicit cohort; split event matching at EVERY excluded calendar date.

    Event counts describe observable segments, not the whole year's episodes.
    Boundary-adjacent events are marked censored rather than called complete.
    """
    d = np.asarray(dates, dtype="datetime64[D]")
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = np.asarray(declared_available, bool)
    if len(d) != len(y) or len(d) != len(p) or len(d) != len(ok):
        raise ValueError("Shape mismatch")
    if not np.all(np.diff(d) == np.timedelta64(1, "D")):
        raise ValueError("Evaluation requires full calendar, including missing days")
    if not np.array_equal(np.isfinite(p), ok) or not np.isfinite(y[ok]).all():
        raise ValueError("Predicted/reference availability differs from predeclared cohort")
    ids = np.flatnonzero(ok)
    if not len(ids):
        raise ValueError("No evaluable rows")
    kind = dict(reference_kind="archive_hourly_aggregate", day_window="D01 through D+1 00")
    m, _ = scores(d[ok].astype(str), y[ok], p[ok], **kind)
    groups = np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1)
    sumkeys = ["n_observed_events", "n_predicted_events", "n_matched_events", "n_missed_events",
               "n_false_predicted_events", "matched_peak_time_absolute_error_sum", "on_time_events"]
    sums = dict.fromkeys(sumkeys, 0)
    events = []
    top = None
    for segment, ix in enumerate(groups):
        sm, se = scores(d[ix].astype(str), y[ix], p[ix], **kind)
        for k in sums:
            sums[k] += sm[k]
        for row in se:
            row.update(segment=segment, segment_start=str(d[ix[0]]), segment_end=str(d[ix[-1]]))
            row["boundary_censored"] = (row["observed_start"] == str(d[ix[0]])
                                        or row["observed_end"] == str(d[ix[-1]]))
            events.append(row)
            if top is None or row["observed_peak"] > top["observed_peak"]:
                top = row
    m.update(sums)
    m.update(calendar_n=len(d), available_n=len(ids), excluded_n=len(d)-len(ids),
             n_contiguous_segments=len(groups),
             n_boundary_censored_events=sum(e["boundary_censored"] for e in events),
             matched_peak_time_mae=(sums["matched_peak_time_absolute_error_sum"] / sums["n_matched_events"]
                                    if sums["n_matched_events"] else None),
             on_time_fraction=sums["on_time_events"] / len(events) if events else None,
             highest_event_matched=top["matched"] if top else None,
             highest_event_offset_days=top["peak_offset_days"] if top else None,
             event_scope="observed contiguous segments only; boundary events censored")
    # Replace metrics computed by the preliminary gappy series with segment-safe ones.
    weights = np.array([max(e["observed_peak"]-75, 1) for e in events])
    cost = np.array([abs(e["peak_offset_days"]) if e["matched"] else 3 for e in events])
    on = np.array([e["matched"] and e["peak_offset_days"] == 0 for e in events])
    m["weighted_timing_cost"] = float(weights @ cost / weights.sum()) if events else None
    m["weighted_on_time_fraction"] = float(weights @ on / weights.sum()) if events else None
    m["event_peak_amplitude_rmse"] = (float(np.sqrt(np.mean([
        e["amplitude_error_at_observed_peak"]**2 for e in events]))) if events else None)
    return m, events


def self_checks():
    f, c, _ = load()
    tr, seq, _ = fold_ids(c, FOLDS[0])
    assert c.date.iloc[tr[-1]] == "2018-02-20"
    for i in seq:
        assert c.evaluable.iloc[i-7:i+1].all()
        assert pd.Timestamp(c.date.iloc[i])-pd.Timestamp(c.date.iloc[i-7]) == pd.Timedelta(days=7)
    query = f.iloc[tr[:9]].copy()
    x, b = inputs(query)
    query.PM25 = np.nan
    xx, bb = inputs(query)
    assert np.array_equal(x, xx) and np.array_equal(b, bb)
    dates = pd.date_range("2019-01-01", periods=4).strftime("%Y-%m-%d")
    m, e = evaluate_calendar(dates, [100, np.nan, 100, 20],
                             [100, np.nan, 100, 20], [True, False, True, True])
    assert m["n_observed_events"] == 2 and m["n_contiguous_segments"] == 2
    assert m["excluded_n"] == 1 and m["n_matched_events"] == 2
    assert not c.evaluable[c.date.eq("2019-09-21")].item()
    return dict(passed=True, target_hidden_does_not_change_inputs=True,
                gaps_never_compressed=True, excluded_days_split_events=True,
                source_time_controls_cutoff=True, disputed_peak_not_filled=True)
