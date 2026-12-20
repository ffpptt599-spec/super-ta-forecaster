"""Daily feature set for non-overlapping 24h (1-day) ahead prediction."""
from __future__ import annotations
import numpy as np
import pandas as pd
from regime import add_regime_features


def build_daily_features(df: pd.DataFrame) -> tuple:
    out = df.sort_values("ts").reset_index(drop=True).copy()
    c = out["close"]
    v = out["volume"]

    out["ret_1"] = np.log(c / c.shift(1))
    out["ret_5"] = np.log(c / c.shift(5))
    out["ret_10"] = np.log(c / c.shift(10))
    out["ret_20"] = np.log(c / c.shift(20))

    out["mom_5"] = c / c.shift(5) - 1
    out["mom_20"] = c / c.shift(20) - 1
    out["mom_60"] = c / c.shift(60) - 1

    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).rolling(14, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    out["rsi_14"] = 100 - (100 / (1 + rs))

    out["vol_10"] = out["ret_1"].rolling(10, min_periods=5).std()
    out["vol_20"] = out["ret_1"].rolling(20, min_periods=10).std()
    out["vol_60"] = out["ret_1"].rolling(60, min_periods=20).std()
    out["vol_ratio"] = v / v.rolling(20, min_periods=10).mean()

    out["sma_20"] = c.rolling(20, min_periods=20).mean()
    out["sma_50"] = c.rolling(50, min_periods=50).mean()
    out["dist_sma20"] = c / out["sma_20"] - 1
    out["dist_sma50"] = c / out["sma_50"] - 1
    out["sma_cross"] = (out["sma_20"] > out["sma_50"]).astype(float)

    tr = pd.concat([
        out["high"] - out["low"],
        (out["high"] - c.shift(1)).abs(),
        (out["low"] - c.shift(1)).abs(),
    ], axis=1).max(axis=1)
    out["atr_pct"] = tr.rolling(14, min_periods=14).mean() / c

    out = add_regime_features(out)
    out["target_ret"] = np.log(c.shift(-1) / c)

    feature_cols = [
        "ret_1", "ret_5", "ret_10", "ret_20",
        "mom_5", "mom_20", "mom_60",
        "rsi_14",
        "vol_10", "vol_20", "vol_60",
        "vol_ratio",
        "dist_sma20", "dist_sma50", "sma_cross",
        "atr_pct",
    ]
    out = out.dropna(subset=feature_cols + ["target_ret", "regime"]).reset_index(drop=True)
    return out, feature_cols
