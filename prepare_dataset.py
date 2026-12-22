"""Read the supplied workbook with the bundled artifact Python; preserve the source."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_SOURCE = Path(r"E:\Wechatfiles\xwechat_files\LOCAL_USER\msg\file\2026-10\cities_长株潭_长沙_ctgan_imputed_anomaly.xlsx")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "data")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    raw = pd.read_excel(args.source, sheet_name="Sheet1")
    dates = pd.to_datetime(raw["Date"].astype(str), format="%Y%m%d", errors="raise")
    if dates.duplicated().any():
        raise ValueError("Duplicate dates must be resolved explicitly.")
    data = raw.assign(date=dates).sort_values("date").reset_index(drop=True)
    if not data.date.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError("Gaps in the daily series: windows cannot bridge them.")
    data.to_csv(args.out / "supplied_data.csv", index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
    audit = {
        "source": str(args.source.resolve()),
        "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
        "sheet": "Sheet1", "rows": len(raw), "columns": list(raw.columns),
        "start": str(dates.min().date()), "end": str(dates.max().date()),
        "missing_by_column": raw.isna().sum().astype(int).to_dict(),
        "duplicate_dates": int(dates.duplicated().sum()),
        "pollution_days_gt_75": int((raw.PM25 > 75).sum()),
        "rh_out_of_bounds": data.loc[~data.RH.between(0, 100), ["Date", "RH"]].to_dict("records"),
        "exclude_from_predictors": ["Date", "anomaly_score"],
        "data_status": "User-designated final CTGAN-imputed dataset; upstream fitting scope and cell masks unavailable.",
        "mda8_mapping": "O3 maximum daily 8-hour average by conventional definition; file-specific units not independently documented.",
        "chemistry_proxy": "RI_proxy=NO2+MDA8; not daily-mean O3 RI.",
        "assumed_units": {"PM25": "ug/m3", "NO2": "ug/m3", "MDA8": "ug/m3", "BLH": "m", "U10": "m/s", "V10": "m/s", "T2m": "K"},
    }
    (args.out / "source_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"rows": len(data), "start": audit["start"], "end": audit["end"], "output": str(args.out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
