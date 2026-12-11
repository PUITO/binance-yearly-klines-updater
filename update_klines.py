#!/usr/bin/env python3
"""Yearly Binance klines updater from data-api.binance.vision to HF dataset puito123/binance-klines-multi-tf"""
import os, time, logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from huggingface_hub import HfApi, hf_hub_download

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)
HF_TOKEN = os.getenv("HF_TOKEN")
REPO_ID = "puito123/binance-klines-multi-tf"
BASE_URL = "https://data-api.binance.vision/api/v3/klines"
INTERVALS = ["3m", "5m", "15m", "30m"]
SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "LINKUSDT", "DOTUSDT", "MATICUSDT", "LTCUSDT", "BCHUSDT", "NEARUSDT", "APTUSDT", "ATOMUSDT", "ETCUSDT", "TRXUSDT", "UNIUSDT", "XLMUSDT"]
COLUMNS = ["open_time","open","high","low","close","volume","close_time","quote_volume","trades","taker_buy_base","taker_buy_quote","ignore"]
DTYPES = {"open_time":"int64","open":"float32","high":"float32","low":"float32","close":"float32","volume":"float32","close_time":"int64","quote_volume":"float32","trades":"int32","taker_buy_base":"float32","taker_buy_quote":"float32"}

api = HfApi(token=HF_TOKEN)
session = requests.Session()

def fetch_klines(symbol, interval, start_time=None):
    all_data = []
    params = {"symbol": symbol, "interval": interval, "limit": 1000}
    if start_time: params["startTime"] = start_time
    for _ in range(15):
        try:
            resp = session.get(BASE_URL, params=params, timeout=20)
            resp.raise_for_status()
            data = resp.json()
            if not data: break
            all_data.extend(data)
            if len(data) < 1000: break
            params["startTime"] = data[-1][0] + 1
            time.sleep(0.1)
        except Exception as e:
            log.warning(f"Fetch fail {symbol} {interval}: {e}")
            break
    if not all_data: return pd.DataFrame()
    df = pd.DataFrame(all_data, columns=COLUMNS).drop(columns=["ignore"])
    for c, dt in DTYPES.items(): df[c] = df[c].astype(dt)
    df["symbol"] = symbol
    df["interval"] = interval
    df["year"] = pd.to_datetime(df["open_time"], unit="ms", utc=True).dt.year
    return df

def get_last_open_time(symbol, interval):
    current_year = datetime.now(timezone.utc).year
    for year in range(current_year, current_year-3, -1):
        filename = f"{year}/{interval}/{symbol}.parquet"
        try:
            path = hf_hub_download(repo_id=REPO_ID, filename=filename, repo_type="dataset", token=HF_TOKEN)
            df = pd.read_parquet(path, columns=["open_time"])
            if not df.empty: return int(df["open_time"].max())
        except: continue
    return None

def process_one(symbol, interval):
    last_ot = get_last_open_time(symbol, interval)
    start_time = (last_ot + 1) if last_ot else None
    new_df = fetch_klines(symbol, interval, start_time)
    if new_df.empty: return f"{symbol} {interval}: no new"
    for year, year_df in new_df.groupby("year"):
        filename = f"{year}/{interval}/{symbol}.parquet"
        try:
            path = hf_hub_download(repo_id=REPO_ID, filename=filename, repo_type="dataset", token=HF_TOKEN)
            existing = pd.read_parquet(path)
        except: existing = pd.DataFrame()
        combined = pd.concat([existing, year_df], ignore_index=True) if not existing.empty else year_df
        combined = combined.drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)
        local = f"/tmp/{symbol}_{interval}_{year}.parquet"
        table = pa.Table.from_pandas(combined.drop(columns=["year"], errors="ignore"), preserve_index=False)
        pq.write_table(table, local, compression="zstd", compression_level=6)
        api.upload_file(path_or_fileobj=local, path_in_repo=filename, repo_id=REPO_ID, repo_type="dataset", commit_message=f"Update {year}/{interval}/{symbol}")
        os.remove(local)
    return f"{symbol} {interval}: updated"

def main():
    if not HF_TOKEN: raise RuntimeError("HF_TOKEN required")
    tasks = [(s, i) for i in INTERVALS for s in SYMBOLS]
    with ThreadPoolExecutor(max_workers=4) as ex:
        futures = {ex.submit(process_one, s, i): (s, i) for s, i in tasks}
        for fut in as_completed(futures):
            try: log.info(fut.result())
            except Exception as e: log.error(e)
    log.info("Update finished")

if __name__ == "__main__":
    main()
