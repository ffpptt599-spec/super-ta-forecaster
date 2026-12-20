"""
BTC Quant Autonomous - Data Pipeline
Sources: Kraken public API (primary), eToro live quote (via connector when available)
"""
from __future__ import annotations
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def fetch_kraken_ohlc(pair: str = "XBTUSD", interval: int = 60, max_retries: int = 3) -> pd.DataFrame:
    """Fetch OHLCV from Kraken public API. interval in minutes (1,5,15,30,60,240,1440,...)."""
    url = f"https://api.kraken.com/0/public/OHLC?pair={pair}&interval={interval}"
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                payload = json.load(resp)
            if payload.get("error"):
                raise RuntimeError(f"Kraken error: {payload['error']}")
            key = list(payload["result"].keys())[0]
            rows = payload["result"][key]
            df = pd.DataFrame(
                rows,
                columns=["ts", "open", "high", "low", "close", "vwap", "volume", "count"],
            )
            df["ts"] = pd.to_datetime(df["ts"], unit="s", utc=True)
            for c in ["open", "high", "low", "close", "vwap", "volume"]:
                df[c] = pd.to_numeric(df[c], errors="coerce")
            df["count"] = pd.to_numeric(df["count"], errors="coerce").astype("Int64")
            df = df.dropna(subset=["open", "high", "low", "close"]).sort_values("ts").reset_index(drop=True)
            df = df.drop_duplicates(subset=["ts"], keep="last")
            return df
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("Failed to fetch Kraken OHLC")


def fetch_kraken_ticker(pair: str = "XBTUSD") -> dict:
    url = f"https://api.kraken.com/0/public/Ticker?pair={pair}"
    with urllib.request.urlopen(url, timeout=15) as resp:
        payload = json.load(resp)
    if payload.get("error"):
        raise RuntimeError(payload["error"])
    key = list(payload["result"].keys())[0]
    t = payload["result"][key]
    return {
        "ask": float(t["a"][0]),
        "bid": float(t["b"][0]),
        "last": float(t["c"][0]),
        "volume_today": float(t["v"][0]),
        "volume_24h": float(t["v"][1]),
        "vwap_today": float(t["p"][0]),
        "vwap_24h": float(t["p"][1]),
        "low_24h": float(t["l"][1]),
        "high_24h": float(t["h"][1]),
        "open": float(t["o"]),
        "source": "kraken",
        "as_of": datetime.now(timezone.utc).isoformat(),
    }


def quality_check(df: pd.DataFrame) -> dict:
    """Basic data quality report."""
    gaps = df["ts"].diff().dt.total_seconds().dropna()
    report = {
        "rows": len(df),
        "start": str(df["ts"].iloc[0]) if len(df) else None,
        "end": str(df["ts"].iloc[-1]) if len(df) else None,
        "nulls": int(df.isna().sum().sum()),
        "duplicates_ts": int(df["ts"].duplicated().sum()),
        "median_gap_sec": float(gaps.median()) if len(gaps) else None,
        "max_gap_sec": float(gaps.max()) if len(gaps) else None,
        "price_min": float(df["close"].min()) if len(df) else None,
        "price_max": float(df["close"].max()) if len(df) else None,
        "ok": len(df) > 50 and df["close"].isna().sum() == 0,
    }
    return report


def save_ohlc(df: pd.DataFrame, name: str) -> Path:
    path = DATA_DIR / f"{name}.csv"
    df.to_csv(path, index=False)
    return path


def load_ohlc(name: str) -> Optional[pd.DataFrame]:
    csv_path = DATA_DIR / f"{name}.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        return df
    return None


def update_historical(interval: int = 60, name: str = "btc_hourly") -> tuple[pd.DataFrame, dict]:
    df = fetch_kraken_ohlc(interval=interval)
    qc = quality_check(df)
    if not qc["ok"]:
        raise RuntimeError(f"Data quality failed: {qc}")
    save_ohlc(df, name)
    return df, qc


if __name__ == "__main__":
    print("Fetching hourly...")
    df_h, qc_h = update_historical(60, "btc_hourly")
    print(qc_h)
    print("Fetching daily...")
    df_d, qc_d = update_historical(1440, "btc_daily")
    print(qc_d)
    ticker = fetch_kraken_ticker()
    print("Ticker:", ticker)
    with open(DATA_DIR / "latest_ticker.json", "w") as f:
        json.dump(ticker, f, indent=2)
