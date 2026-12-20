# BTC Quant Autonomous (v0.1)

Autonomous research system for 24-hour Bitcoin price forecasting.

## What works today

- **Data pipeline**: Kraken public OHLC (hourly + daily), quality checks, CSV storage.
- **Feature engineering**: RSI, MACD, ATR, momentum, volume ratios, multi-horizon returns, simple regime flags. Strictly causal (no look-ahead).
- **Models**: Ridge, RandomForest, HistGradientBoosting. Walk-forward expanding-window validation. Auto-selects best by directional accuracy (primary) and MAE.
- **Forecast engine**: 24h expected price, range, directional probabilities, regime, factors, uncertainty.
- **Persistence**: forecasts/ and metrics/ JSON history; model artifacts via joblib.
- **Live quote**: Kraken ticker (+ eToro connector available in Grok).

## Quick start

```bash
pip install -r requirements.txt
PYTHONPATH=src python scripts/run_forecast.py
```

## Structure

```
src/
  data_pipeline.py   # fetch + QC
  features.py        # indicators + matrix
  models.py          # train / walk-forward / select
  forecast_engine.py # end-to-end cycle + history
scripts/run_forecast.py
tests/test_pipeline.py
data/                # CSV caches
models/              # joblib + meta
forecasts/           # timestamped JSON
metrics/             # validation snapshots
```

## Validation (first real run, 2026-12-20)

- Source: Kraken XBTUSD hourly, 721 bars (~30d)
- Samples after features: 646
- Walk-forward (5 folds):
  - RandomForest: dir_acc ≈ 0.571, MAE ≈ 0.0476 (log-return)
  - HistGB: dir_acc ≈ 0.560
  - Ridge: dir_acc ≈ 0.454
- Selected: **random_forest**

Directional accuracy modestly above 50% on a short, high-vol window. Treat as research signal, not production edge.

## Limitations

- ~30 days of hourly history from free Kraken endpoint (longer history requires pagination or paid feeds).
- No XGBoost/LightGBM in default env (HistGB is the gradient-boosting option).
- Probability calibration is Gaussian heuristic, not isotonic/platt on held-out.
- No persistent scheduled runner inside pure serverless free tiers; Grok Automations or external cron recommended.
- Vercel: suitable for lightweight API serving of latest forecast JSON; heavy retrain should stay offline/cron.

## License

Research / educational. Not financial advice. No trading automation included.
