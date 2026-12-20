"""
Market regime detection — causal only (no future data).
Regimes: bullish, bearish, sideways, high_vol, low_vol (combined labels).
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def add_regime_features(df: pd.DataFrame, price_col: str = "close") -> pd.DataFrame:
    out = df.copy()
    c = out[price_col]
    ret = np.log(c / c.shift(1))
    out["sma_20"] = c.rolling(20, min_periods=20).mean()
    out["sma_50"] = c.rolling(50, min_periods=50).mean()
    out["sma_100"] = c.rolling(100, min_periods=100).mean()
    mom_20 = c / c.shift(20) - 1
    vol_20 = ret.rolling(20, min_periods=10).std()
    vol_med = vol_20.rolling(100, min_periods=50).median()
    out["vol_20"] = vol_20
    out["vol_regime"] = np.where(vol_20 > vol_med * 1.25, "high_vol", "low_vol")
    trend = np.where(
        (out["sma_20"] > out["sma_50"]) & (mom_20 > 0.02),
        "bullish",
        np.where(
            (out["sma_20"] < out["sma_50"]) & (mom_20 < -0.02),
            "bearish",
            "sideways",
        ),
    )
    out["trend_regime"] = trend
    out["regime"] = out["trend_regime"].astype(str) + "|" + out["vol_regime"].astype(str)
    return out


def current_regime(df: pd.DataFrame) -> dict:
    if len(df) == 0 or "regime" not in df.columns:
        return {"regime": "unknown", "trend": "unknown", "vol": "unknown"}
    last = df.iloc[-1]
    return {
        "regime": str(last.get("regime", "unknown")),
        "trend": str(last.get("trend_regime", "unknown")),
        "vol": str(last.get("vol_regime", "unknown")),
        "as_of_ts": str(last.get("ts", "")),
    }
