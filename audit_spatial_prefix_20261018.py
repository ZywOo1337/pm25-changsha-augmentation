"""Read-only three-city prefix and independent historical local46 rebuild.

Reads only the new <=2021-02-21 CSV prefixes and the old training NPZ/reference.
Does not open workbooks, old validation arrays, later observations, or fit models.
"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'data/multicity_training_prefix_20261018'
OLD = ROOT/'outputs/sequence_context_20261018'
OUT = ROOT/'diagnostics/spatial_information_review_20261018'
CAP = '2021-02-21'
SOURCES = {}
HEADERS = ['Date', 'PM25', 'MDA8', 'NO2', 'BLH', 'RH', 'SLP', 'SSR', 'T2m', 'TCC',
           'U10', 'V10', 'U100', 'V100', 'U500', 'V500', 'U850', 'V850', 'TP', 'anomaly_score']
ENV = HEADERS[2:-1]+['WS', 'DI', 'RI_proxy']
HISTORY = ['PM25_lag1', 'PM25_lag2', 'PM25_lag3', 'PM25_past_mean3', 'PM25_past_mean7', 'PM25_past_std7']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path = Path(path).resolve()
    digest = sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)] == digest
    SOURCES[str(path)] = digest
    return path


def read(path):
    return json.loads(track(path).read_text(encoding='utf-8-sig'))


def main():
    assert not (OUT/'准备收据.json').exists(), 'Do not overwrite a preparation audit.'
    manifest = read(DATA/'source_manifest.json')
    assert manifest['completed'] and manifest['numeric_cap'] == CAP and manifest['new_fits'] == 0
    assert manifest['script_sha256'] == sha(track(ROOT/'extract_multicity_prefix_20261018.py'))
    assert len(manifest['workbooks']) == 3
    entries = {entry['city']: entry for entry in manifest['workbooks']}
    assert set(entries) == {'长沙', '湘潭', '株洲'}
    assert len({entry['source_sha256'] for entry in entries.values()}) == 3
    expected_dates = pd.date_range('2015-03-01', CAP).strftime('%Y-%m-%d').to_numpy(str)
    data, city_checks = {}, []
    for city in ['长沙', '湘潭', '株洲']:
        path = DATA/f'{city}.csv'
        entry = entries[city]
        assert sha(track(path)) == entry['prefix_sha256']
        assert Path(entry['prefix_path']).resolve() == path.resolve()
        # Verify textual dates/headers before converting any field to numeric.
        textual = pd.read_csv(path, dtype=str, keep_default_na=False)
        assert textual.columns.tolist() == HEADERS == entry['headers']
        np.testing.assert_array_equal(textual.Date.to_numpy(str), expected_dates)
        assert len(textual) == 2185 == entry['rows']
        assert textual.Date.is_unique and textual.Date.is_monotonic_increasing
        assert textual.Date.iloc[0] == entry['first_date'] == '2015-03-01'
        assert textual.Date.iloc[-1] == entry['last_date'] == CAP
        assert entry['postcap_pollutant_weather_values_read'] == 0
        frame = pd.read_csv(path, float_precision='round_trip')
        values = frame[HEADERS[1:]].to_numpy(float)
        assert values.shape == (2185, 19) and np.isfinite(values).all()
        data[city] = frame
        city_checks.append(dict(city=city, rows=2185, columns=20, numeric_fields=19,
                               start='2015-03-01', end=CAP, missing_numeric_cells=0,
                               nonfinite_numeric_cells=0, unique_continuous_dates=True,
                               prefix_sha256=entry['prefix_sha256']))
    numerical = {city: frame[HEADERS[1:]].to_numpy(float) for city, frame in data.items()}
    pairwise = []
    for city_a, city_b in [('长沙', '湘潭'), ('长沙', '株洲'), ('湘潭', '株洲')]:
        assert not np.array_equal(numerical[city_a], numerical[city_b]), 'City numeric prefixes are identical.'
        pairwise.append(dict(city_a=city_a, city_b=city_b, identical_numeric_prefix=False,
                             equal_PM25_cells=int(np.sum(data[city_a].PM25.to_numpy()==data[city_b].PM25.to_numpy()))))
    # Independent formulas, without importing the old builder or its runner.
    local = data['长沙'].copy()
    local['RH'] = local.RH.clip(0, 100)
    local['WS'] = np.hypot(local.U10, local.V10)
    local['DI'] = local.BLH*local.WS
    local['RI_proxy'] = local.NO2+local.MDA8
    previous = local.PM25.shift(1)
    for lag in [1, 2, 3]:
        local[f'PM25_lag{lag}'] = local.PM25.shift(lag)
    local['PM25_past_mean3'] = previous.rolling(3, min_periods=3).mean()
    local['PM25_past_mean7'] = previous.rolling(7, min_periods=7).mean()
    local['PM25_past_std7'] = previous.rolling(7, min_periods=7).std(ddof=0)
    ids = np.arange(7, 2185)
    env = local[ENV].to_numpy(float)
    independent_X = np.column_stack([env[ids], local.iloc[ids][HISTORY].to_numpy(float), env[ids]-env[ids-1]])
    independent_y = local.PM25.to_numpy(float)[ids]
    reference = read(OLD/'training_reference.json')
    names = ENV+HISTORY+['change1_'+name for name in ENV]
    assert names == reference['feature_names']
    with np.load(track(OLD/'training_arrays.npz'), allow_pickle=False) as values:
        old = {key: values[key].copy() for key in values.files}
    assert independent_X.shape == (2178, 46) and independent_y.shape == (2178,)
    np.testing.assert_array_equal(old['endpoint_ids'], ids)
    np.testing.assert_array_equal(old['dates'], expected_dates[ids])
    np.testing.assert_array_equal(old['X_raw'], independent_X)
    np.testing.assert_array_equal(old['y_raw'], independent_y)
    np.testing.assert_array_equal(old['X_normalized'], (independent_X-old['X_mean'])/old['X_scale'])
    np.testing.assert_array_equal(old['y_normalized'], (independent_y-reference['reference']['y_min'])/reference['reference']['y_span'])
    # A witness of possible neighbor feature indexing, without choosing a model or evaluating it.
    neighbor_checks = []
    for city in ['湘潭', '株洲']:
        pm = data[city].PM25.to_numpy(float)
        lagged = np.column_stack([pm[ids-1], pm[ids-2], pm[ids-3], pm[ids-1]-pm[ids-2]])
        assert lagged.shape == (2178, 4) and np.isfinite(lagged).all()
        assert (ids[:, None]-np.array([1, 2, 3]) < ids[:, None]).all()
        neighbor_checks.append(dict(city=city, four_lag_columns=True, max_lag_feature_date='2021-02-20',
                                    endpoint_values_not_in_lag_features=True))
    for name in ['audit_spatial_prefix_20261018.py', 'run_experiment.py', 'full_environment_gan.py',
                 'run_seasonal_hybrid_pilot_20261017.py', 'run_peak_environment_delta_20261018.py']:
        track(ROOT/name)
    # All source files must remain unchanged throughout this read-only check.
    for path, digest in SOURCES.items():
        assert sha(path) == digest, path
    result = dict(verified=True, time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                  audit_fits=0, audit_optimizer_steps=0, workbooks_reopened=0,
                  raw_supplied_full_csv_read=False, old_validation_arrays_read=False,
                  maximum_numeric_date=CAP, source_workbook_cell_extraction_independently_replayed=False,
                  prefix_hashes_and_extractor_source_verified=True, source_workbook_identity_from_manifest_only=True,
                  city_identity_limit='City labels follow user-supplied filenames; no independent location or station column.',
                  city_checks=city_checks, pairwise_prefix_checks=pairwise,
                  local46_independently_rebuilt=True, local46_cells=2178*46,
                  local46_bitwise_max_error=0., local_target_cells=2178, local_target_bitwise_max_error=0.,
                  local_training_normalization_exact=True, endpoint_dates=['2015-03-08', CAP],
                  neighbor_lag_index_checks=neighbor_checks, sources_verified=len(SOURCES),
                  auditor_sha256=sha(__file__), model_protocol_not_yet_audited=True,
                  upstream_CTGAN_imputation_scope_unverified=True, actual_city_daily_release_time_unverified=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'prefix_source_hashes.json').write_text(json.dumps(SOURCES, ensure_ascii=False, indent=2), encoding='utf-8')
    (OUT/'准备收据.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
