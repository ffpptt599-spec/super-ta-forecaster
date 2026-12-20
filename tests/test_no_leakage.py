"""Tests for causal features and purged splits."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from daily_features import build_daily_features
from features import build_features
from validation import purged_walk_forward


def _synth_ohlcv(n=800, seed=0):
    rng = np.random.default_rng(seed)
    close = 10000 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    return pd.DataFrame({
        "ts": pd.date_range("2020-01-01", periods=n, freq="D", tz="UTC"),
        "open": close,
        "high": close * 1.01,
        "low": close * 0.99,
        "close": close,
        "volume": rng.uniform(100, 1000, n),
    })


def test_daily_target_is_next_day():
    df = _synth_ohlcv()
    feat, cols = build_daily_features(df)
    base = df.sort_values("ts").reset_index(drop=True)
    for i in [0, 50, 100]:
        ts = feat.iloc[i]["ts"]
        pos = base.index[base["ts"] == ts][0]
        actual = np.log(base.loc[pos + 1, "close"] / base.loc[pos, "close"])
        assert np.isclose(feat.iloc[i]["target_ret"], actual)


def test_features_do_not_use_future_prices():
    df = _synth_ohlcv()
    feat, cols = build_daily_features(df)
    df2 = df.copy()
    df2.loc[df2.index[-5]:, "close"] *= 10
    feat2, _ = build_daily_features(df2)
    n = min(len(feat), len(feat2)) - 10
    for c in cols:
        a = feat[c].iloc[:n].values
        b = feat2[c].iloc[:n].values
        assert np.allclose(a, b, equal_nan=True), c


def test_purged_splits_no_index_overlap():
    df = _synth_ohlcv(1000)
    feat, cols = build_daily_features(df)
    res = purged_walk_forward(
        feat, feat["target_ret"], feat["ts"], cols,
        horizon=1, n_splits=4, min_train=200, embargo=1,
    )
    assert len(res["folds"]) >= 2
    for f in res["folds"]:
        assert f["train_n"] > 0 and f["test_n"] > 0
        assert f["train_end"] <= f["test_start"]


def test_hourly_target_horizon_24():
    rng = np.random.default_rng(1)
    n = 800
    close = 50000 + np.cumsum(rng.normal(0, 50, n))
    df = pd.DataFrame({
        "ts": pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC"),
        "open": close, "high": close + 10, "low": close - 10,
        "close": close, "volume": 10.0, "vwap": close, "count": 1,
    })
    feat, cols = build_features(df, horizon=24)
    assert len(feat) > 20
    base = df.reset_index(drop=True)
    ts = feat.iloc[10]["ts"]
    pos = int(base.index[base["ts"] == ts][0])
    actual = np.log(base.loc[pos + 24, "close"] / base.loc[pos, "close"])
    assert np.isclose(feat.iloc[10]["target_ret"], actual)


if __name__ == "__main__":
    test_daily_target_is_next_day()
    test_features_do_not_use_future_prices()
    test_purged_splits_no_index_overlap()
    test_hourly_target_horizon_24()
    print("All leakage/robustness tests passed.")
