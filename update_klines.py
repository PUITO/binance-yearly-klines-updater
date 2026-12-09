#!/usr/bin/env python3
"""
Daily updater for Binance Klines to Hugging Face Dataset.
Fetches from https://data.binance.vision (bulk historical/daily archives).
Note: Standard intervals are 1m/3m/5m/15m/30m etc. 10m is not supported by Binance; using 15m instead of 10m.
Stores data by year: {year}/{interval}/{symbol}.parquet (zstd compressed, optimized dtypes).
Updates only new daily data for the current year.
Note: From 2025-01-01 SPOT timestamps are in microseconds.
"""

import os
import io
import zipfile
import requests
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from datetime import datetime, timedelta, timezone
from huggingface_hub import HfApi, hf_hub_download
import tempfile
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configuration
HF_TOKEN = os.getenv("HF_TOKEN")
HF_REPO = "puito123/binance-klines-yearly"
SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
    "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "LINKUSDT", "DOTUSDT",
    "MATICUSDT", "LTCUSDT", "BCHUSDT", "NEARUSDT", "APTUSDT",
    "ATOMUSDT", "ETCUSDT", "TRXUSDT", "UNIUSDT", "XLMUSDT"
]
INTERVALS = ["3m", "5m", "15m", "30m"]  # 10m not available; 15m used
BASE_URL = "https://data.binance.vision/data/spot/daily/klines"
COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "trades", "taker_buy_base",
    "taker_buy_quote", "ignore"
]
DTYPES = {
    "open_time": "int64",
    "open": "float32",
    "high": "float32",
    "low": "float32",
    "close": "float32",
    "volume": "float32",
    "close_time": "int64",
    "quote_volume": "float32",
    "trades": "int32",
    "taker_buy_base": "float32",
    "taker_buy_quote": "float32",
    "ignore": "float32",
}

def get_yesterday():
    return (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d")

def download_daily_kline(symbol, interval, date_str):
    url = f"{BASE_URL}/{symbol}/{interval}/{symbol}-{interval}-{date_str}.zip"
    logger.info(f"Downloading {url}")
    try:
        r = requests.get(url, timeout=60)
        if r.status_code == 404:
            logger.warning(f"File not found: {url}")
            return None
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            csv_name = z.namelist()[0]
            with z.open(csv_name) as f:
                df = pd.read_csv(f, header=None, names=COLUMNS)
                df = df.astype(DTYPES)
                df["symbol"] = symbol
                df["interval"] = interval
                # Handle microsecond timestamps from 2025 onwards
                unit = "us" if df["open_time"].iloc[0] > 10**15 else "ms"
                df["year"] = pd.to_datetime(df["open_time"], unit=unit, utc=True).dt.year
                return df
    except Exception as e:
        logger.error(f"Error downloading {symbol} {interval} {date_str}: {e}")
        return None

def load_existing_year_file(api, year, interval, symbol):
    path = f"{year}/{interval}/{symbol}.parquet"
    try:
        local = hf_hub_download(
            repo_id=HF_REPO, filename=path, repo_type="dataset", token=HF_TOKEN
        )
        df = pd.read_parquet(local)
        return df
    except Exception:
        return pd.DataFrame()

def save_and_upload(api, df, year, interval, symbol):
    if df.empty:
        return
    path = f"{year}/{interval}/{symbol}.parquet"
    df = df.sort_values("open_time").drop_duplicates(subset=["open_time"])
    with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as tmp:
        table = pa.Table.from_pandas(df)
        pq.write_table(table, tmp.name, compression="zstd", compression_level=9)
        api.upload_file(
            path_or_fileobj=tmp.name,
            path_in_repo=path,
            repo_id=HF_REPO,
            repo_type="dataset",
            token=HF_TOKEN,
            commit_message=f"Update {year}/{interval}/{symbol} with new data"
        )
        os.unlink(tmp.name)
    logger.info(f"Uploaded {path} ({len(df)} rows)")

def ensure_repo(api):
    try:
        api.create_repo(repo_id=HF_REPO, repo_type="dataset", private=False, exist_ok=True)
        logger.info(f"Repo {HF_REPO} ready")
    except Exception as e:
        logger.warning(f"Repo create/check: {e}")

def main():
    if not HF_TOKEN:
        raise ValueError("HF_TOKEN environment variable required")
    api = HfApi(token=HF_TOKEN)
    ensure_repo(api)
    date_str = get_yesterday()
    year = int(date_str[:4])
    logger.info(f"Updating data for {date_str} (year {year})")
    for symbol in SYMBOLS:
        for interval in INTERVALS:
            new_df = download_daily_kline(symbol, interval, date_str)
            if new_df is None or new_df.empty:
                continue
            existing = load_existing_year_file(api, year, interval, symbol)
            combined = pd.concat([existing, new_df], ignore_index=True)
            save_and_upload(api, combined, year, interval, symbol)
    logger.info("Daily update completed")

if __name__ == "__main__":
    main()
