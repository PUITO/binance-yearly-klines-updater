#!/usr/bin/env python3
"""
Daily updater for Binance klines (3m, 5m, 10m, 30m) from data-api.binance.vision
to Hugging Face dataset puito123/binance-klines-yearly (stored by year).

For 10m: resampled from 5m data (Binance does not natively support 10m).
Optimized Parquet with zstd compression, float32 prices/volumes.
"""
import os
import time
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from huggingface_hub import HfApi, hf_hub_download

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

HF_TOKEN = os.getenv("HF_TOKEN")
REPO_ID = "puito123/binance-klines-yearly"
BASE_URL = "https://data-api.binance.vision/api/v3/klines"
INTERVALS = ["3m", "5m", "10m", "30m"]
# Symbols currently in the dataset
SYMBOLS = [
    "ADAUSDT", "APTUSDT", "ATOMUSDT", "AVAXUSDT", "BCHUSDT", "BNBUSDT",
    "BTCUSDT", "DOGEUSDT", "DOTUSDT", "ETCUSDT", "ETHUSDT", "LINKUSDT",
    "LTCUSDT", "NEARUSDT", "SOLUSDT", "TRXUSDT", "UNIUSDT", "XLMUSDT", "XRPUSDT"
]
COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"
]
DTYPES = {
    "open_time": "int64", "open": "float32", "high": "float32", "low": "float32",
    "close": "float32", "volume": "float32", "close_time": "int64",
    "quote_volume": "float32", "trades": "int32",
    "taker_buy_base": "float32", "taker_buy_quote": "float32"
}

api = HfApi(token=HF_TOKEN)
session = requests.Session()


def fetch_klines(symbol: str, interval: str, start_time: int | None = None) -> pd.DataFrame:
    """Fetch klines from data-api.binance.vision. For 10m we fetch 5m and resample later."""
    actual_interval = "5m" if interval == "10m" else interval
    all_data = []
    params = {"symbol": symbol, "interval": actual_interval, "limit": 1000}
    if start_time is not None:
        # For 10m, start a bit earlier to have enough for resampling
        params["startTime"] = start_time - (10 * 60 * 1000) if interval == "10m" else start_time

    for _ in range(20):  # safety limit
        try:
            resp = session.get(BASE_URL, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            if not data:
                break
            all_data.extend(data)
            if len(data) < 1000:
                break
            params["startTime"] = data[-1][0] + 1
            time.sleep(0.15)  # rate limit courtesy
        except Exception as e:
            log.warning(f"Fetch fail {symbol} {actual_interval}: {e}")
            break

    if not all_data:
        return pd.DataFrame()

    df = pd.DataFrame(all_data, columns=COLUMNS).drop(columns=["ignore"])
    for c, dt in DTYPES.items():
        df[c] = df[c].astype(dt)

    df["open_time"] = df["open_time"].astype("int64")
    df["close_time"] = df["close_time"].astype("int64")

    if interval == "10m":
        df = resample_to_10m(df)

    df["symbol"] = symbol
    df["interval"] = interval
    df["year"] = pd.to_datetime(df["open_time"], unit="ms", utc=True).dt.year
    return df


def resample_to_10m(df5m: pd.DataFrame) -> pd.DataFrame:
    """Resample 5m klines to 10m (OHLCV aggregation)."""
    if df5m.empty:
        return df5m
    df5m = df5m.set_index(pd.to_datetime(df5m["open_time"], unit="ms", utc=True))
    # Aggregate rules for OHLCV
    agg = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
        "close_time": "last",
        "quote_volume": "sum",
        "trades": "sum",
        "taker_buy_base": "sum",
        "taker_buy_quote": "sum",
    }
    df10 = df5m.resample("10min", label="left", closed="left").agg(agg).dropna(subset=["open"])
    df10 = df10.reset_index()
    df10["open_time"] = (df10["index"].astype("int64") // 10**6).astype("int64")
    df10 = df10.drop(columns=["index"])
    # Ensure dtypes
    for c, dt in DTYPES.items():
        if c in df10.columns:
            df10[c] = df10[c].astype(dt)
    return df10


def get_last_open_time(symbol: str, interval: str) -> int | None:
    """Get the latest open_time already stored for this symbol/interval (search recent years)."""
    current_year = datetime.now(timezone.utc).year
    for year in range(current_year, current_year - 4, -1):
        filename = f"{year}/{interval}/{symbol}.parquet"
        try:
            path = hf_hub_download(
                repo_id=REPO_ID, filename=filename, repo_type="dataset", token=HF_TOKEN
            )
            df = pd.read_parquet(path, columns=["open_time"])
            if not df.empty:
                return int(df["open_time"].max())
        except Exception:
            continue
    return None


def process_one(symbol: str, interval: str) -> str:
    last_ot = get_last_open_time(symbol, interval)
    start_time = (last_ot + 1) if last_ot is not None else None
    log.info(f"Processing {symbol} {interval} from {start_time}")

    new_df = fetch_klines(symbol, interval, start_time)
    if new_df.empty:
        return f"{symbol} {interval}: no new data"

    updated_years = []
    for year, year_df in new_df.groupby("year"):
        filename = f"{year}/{interval}/{symbol}.parquet"
        try:
            path = hf_hub_download(
                repo_id=REPO_ID, filename=filename, repo_type="dataset", token=HF_TOKEN
            )
            existing = pd.read_parquet(path)
        except Exception:
            existing = pd.DataFrame()

        if not existing.empty:
            combined = pd.concat([existing, year_df], ignore_index=True)
        else:
            combined = year_df

        combined = (
            combined.drop_duplicates(subset=["open_time"])
            .sort_values("open_time")
            .reset_index(drop=True)
        )
        # Drop helper columns before saving
        save_df = combined.drop(columns=["symbol", "interval", "year"], errors="ignore")

        local_path = f"/tmp/{symbol}_{interval}_{year}.parquet"
        table = pa.Table.from_pandas(save_df, preserve_index=False)
        pq.write_table(table, local_path, compression="zstd", compression_level=6)

        api.upload_file(
            path_or_fileobj=local_path,
            path_in_repo=filename,
            repo_id=REPO_ID,
            repo_type="dataset",
            commit_message=f"Update {year}/{interval}/{symbol} (+{len(year_df)} bars)",
        )
        os.remove(local_path)
        updated_years.append(str(year))

    return f"{symbol} {interval}: updated years {','.join(updated_years)}"


def main():
    if not HF_TOKEN:
        raise RuntimeError("HF_TOKEN environment variable is required")

    log.info(f"Starting update for {len(SYMBOLS)} symbols × {len(INTERVALS)} intervals")
    tasks = [(s, i) for i in INTERVALS for s in SYMBOLS]

    with ThreadPoolExecutor(max_workers=3) as ex:  # conservative concurrency
        futures = {ex.submit(process_one, s, i): (s, i) for s, i in tasks}
        for fut in as_completed(futures):
            try:
                log.info(fut.result())
            except Exception as e:
                log.error(f"Error on {futures[fut]}: {e}")

    log.info("Daily update finished successfully")


if __name__ == "__main__":
    main()
