"""
Feature engineering: technical indicators, multi-timeframe, volatility, volume, regime.
No look-ahead: all features use only past information.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).rolling(period, min_periods=period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ef = ema(series, fast)
    es = ema(series, slow)
    line = ef - es
    sig = line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    hist = line - sig
    return line, sig, hist


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def build_features(df: pd.DataFrame, horizon: int = 24) -> tuple:
    """
    Build feature matrix for 24h-ahead return prediction.
    horizon: number of bars ahead (for hourly data horizon=24 => ~24h).
    Target is future log-return over next `horizon` bars.
    """
    out = df.copy()
    c = out["close"]
    v = out["volume"]

    out["ret_1"] = np.log(c / c.shift(1))
    out["ret_4"] = np.log(c / c.shift(4))
    out["ret_12"] = np.log(c / c.shift(12))
    out["ret_24"] = np.log(c / c.shift(24))

    out["mom_12"] = c / c.shift(12) - 1
    out["mom_24"] = c / c.shift(24) - 1
    out["mom_48"] = c / c.shift(48) - 1

    out["rsi_14"] = rsi(c, 14)
    out["rsi_7"] = rsi(c, 7)

    macd_line, macd_sig, macd_hist = macd(c)
    out["macd"] = macd_line
    out["macd_signal"] = macd_sig
    out["macd_hist"] = macd_hist

    out["atr_14"] = atr(out, 14)
    out["atr_pct"] = out["atr_14"] / c
    out["vol_24"] = out["ret_1"].rolling(24, min_periods=12).std()
    out["vol_72"] = out["ret_1"].rolling(72, min_periods=24).std()

    out["vol_ma_24"] = v.rolling(24, min_periods=12).mean()
    out["vol_ratio"] = v / out["vol_ma_24"].replace(0, np.nan)
    out["vol_z"] = (v - out["vol_ma_24"]) / v.rolling(24, min_periods=12).std().replace(0, np.nan)

    out["sma_20"] = c.rolling(20, min_periods=20).mean()
    out["sma_50"] = c.rolling(50, min_periods=50).mean()
    out["ema_12"] = ema(c, 12)
    out["ema_26"] = ema(c, 26)
    out["dist_sma20"] = c / out["sma_20"] - 1
    out["dist_sma50"] = c / out["sma_50"] - 1
    out["sma_cross"] = (out["sma_20"] > out["sma_50"]).astype(float)

    out["regime_vol"] = (out["vol_24"] > out["vol_24"].rolling(100, min_periods=50).median()).astype(float)
    out["regime_trend"] = np.sign(out["sma_20"] - out["sma_50"])

    out["hl_range"] = (out["high"] - out["low"]) / c
    out["close_pos"] = (c - out["low"]) / (out["high"] - out["low"]).replace(0, np.nan)

    out["target_ret"] = np.log(c.shift(-horizon) / c)
    out["target_dir"] = (out["target_ret"] > 0).astype(float)
    out["target_vol"] = out["ret_1"].shift(-horizon).rolling(horizon, min_periods=horizon // 2).std()

    feature_cols = [
        "ret_1", "ret_4", "ret_12", "ret_24",
        "mom_12", "mom_24", "mom_48",
        "rsi_14", "rsi_7",
        "macd", "macd_signal", "macd_hist",
        "atr_pct", "vol_24", "vol_72",
        "vol_ratio", "vol_z",
        "dist_sma20", "dist_sma50", "sma_cross",
        "regime_vol", "regime_trend",
        "hl_range", "close_pos",
    ]
    out = out.dropna(subset=feature_cols + ["target_ret"]).reset_index(drop=True)
    return out, feature_cols


def detect_regime(df: pd.DataFrame) -> str:
    if len(df) < 50:
        return "unknown"
    last = df.iloc[-1]
    vol = last.get("vol_24", np.nan)
    vol_med = df["vol_24"].tail(100).median()
    trend = last.get("regime_trend", 0)
    if pd.isna(vol) or pd.isna(vol_med):
        return "unknown"
    high_vol = vol > vol_med * 1.2
    if high_vol and trend < 0:
        return "high_vol_bear"
    if high_vol and trend > 0:
        return "high_vol_bull"
    if not high_vol and trend < 0:
        return "low_vol_bear"
    if not high_vol and trend > 0:
        return "low_vol_bull"
    return "neutral"
