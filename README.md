# Binance Yearly Klines Updater

Daily automated pipeline to fetch Binance Spot klines (3m, 5m, 15m, 30m) from [data.binance.vision](https://data.binance.vision) and update the Hugging Face dataset `puito123/binance-klines-yearly`.

## Features
- Data stored **by year** to keep file sizes manageable: `{year}/{interval}/{symbol}.parquet`
- Optimized Parquet (float32, zstd compression level 9)
- Incremental daily updates (yesterday's daily archive)
- Symbols: top ~20 USDT pairs

## Note on intervals
Binance does not support a native **10m** kline interval. Standard supported intervals include 1m, 3m, 5m, 15m, 30m, etc. This pipeline uses **3m, 5m, 15m, 30m**.

## Setup
1. Add repository secret `HF_TOKEN` with your Hugging Face access token (write permission for datasets).
2. The workflow runs daily at 06:00 UTC and can be triggered manually.

## Data source
https://data.binance.vision/data/spot/daily/klines/{symbol}/{interval}/{symbol}-{interval}-{YYYY-MM-DD}.zip

## HF Dataset
https://huggingface.co/datasets/puito123/binance-klines-yearly
