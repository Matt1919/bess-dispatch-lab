"""Official AEMO monthly prices: explicit interval-ending timestamps, no imputation."""
import argparse
import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen, Request
import numpy as np
import pandas as pd
from .core import validate_prices

BASE = "https://www.nemweb.com.au/Reports/CURRENT/WebData/NEM/PRICEANDDEMAND/"
SOURCE_PAGE = "https://www.aemo.com.au/energy-systems/electricity/national-electricity-market-nem/data-nem/aggregated-data"
PERMISSION = "https://www.aemo.com.au/privacy-and-legal-notices/copyright-permissions"
ROOT = Path(__file__).resolve().parents[1]


def aggregate_month(raw, region, year, month):
    df = pd.read_csv(io.BytesIO(raw))
    required = {"REGION", "SETTLEMENTDATE", "RRP", "PERIODTYPE"}
    if not required.issubset(df.columns):
        raise ValueError("Unexpected AEMO CSV schema")
    if not df.REGION.eq(region).all() or not df.PERIODTYPE.eq("TRADE").all():
        raise ValueError("Unexpected region or period type")
    ends = pd.to_datetime(df.SETTLEMENTDATE, errors="raise")
    start = pd.Timestamp(year=year, month=month, day=1)
    stop = start + pd.offsets.MonthBegin(1)
    expected = pd.date_range(start+pd.Timedelta(minutes=5), stop, freq="5min")
    if len(ends) != len(expected) or not np.array_equal(ends.to_numpy(), expected.to_numpy()):
        raise ValueError("Missing, duplicate or unordered 5-minute interval ends")
    prices = pd.to_numeric(df.RRP, errors="raise").to_numpy()
    if not np.isfinite(prices).all():
        raise ValueError("Non-finite AEMO RRP")
    # Holding grid power constant across six 5-minute settlements gives the same
    # cash flow as using their arithmetic mean for the 30-minute control block.
    starts = ends-pd.Timedelta(minutes=5)
    series = pd.Series(prices, index=starts)
    blocks = series.resample("30min", label="left", closed="left")
    if not blocks.count().eq(6).all():
        raise ValueError("Every control block needs exactly six settlement prices")
    out = blocks.mean().rename("price_aud_mwh").rename_axis("timestamp").reset_index()
    return validate_prices(out)


def download_year(year=2025, region="NSW1", output=None):
    if region not in {"NSW1", "QLD1", "VIC1", "SA1", "TAS1"}:
        raise ValueError("Unsupported NEM region")
    output = Path(output or ROOT/"data"/"aemo")
    cache = output/"raw"
    cache.mkdir(parents=True, exist_ok=True)
    records, frames = [], []
    for month in range(1, 13):
        filename = f"PRICE_AND_DEMAND_{year}{month:02d}_{region}.CSV"
        path, url = cache/filename, BASE+filename
        if not path.exists():
            print(f"Downloading {filename}", flush=True)
            with urlopen(Request(url, headers={"User-Agent": "BESS-Dispatch-Lab/0.2 (research demonstration)"}), timeout=45) as response:
                raw = response.read(2_000_001)
            if len(raw) > 2_000_000:
                raise ValueError("Unexpectedly large monthly response")
            frame = aggregate_month(raw, region, year, month)
            path.write_bytes(raw)
        else:
            raw = path.read_bytes()
            frame = aggregate_month(raw, region, year, month)
        frames.append(frame)
        records.append(dict(url=url, file=filename, raw_sha256=hashlib.sha256(raw).hexdigest(),
                            raw_rows=len(frame)*6, control_rows=len(frame)))
    result = validate_prices(pd.concat(frames, ignore_index=True))
    result.to_csv(output/f"{region}_{year}_30min.csv", index=False, float_format="%.8f")
    metadata = dict(author="Australian Energy Market Operator (AEMO)", source_page=SOURCE_PAGE,
                    copyright_permissions=PERMISSION, region=region, year=year,
                    retrieved_at_utc=datetime.now(timezone.utc).isoformat(),
                    market_timezone="AEST / UTC+10, no daylight saving",
                    source_timestamps="5-minute interval END", output_timestamps="30-minute control block START",
                    transformation="Shift interval ends back 5 minutes; arithmetic mean of six RRP observations per block",
                    price_unit="AUD/MWh", rows=len(result), files=records,
                    caveat="Final/revised historical prices, not a point-in-time release archive")
    (output/"provenance.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--region", default="NSW1")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = download_year(args.year, args.region, args.output)
    print(f"Validated {len(data)} half-hour blocks: {data.timestamp.min()} to {data.timestamp.max()}")
