# BTC Quant Autonomous (v0.2 research)

Long-horizon research system for **24-hour BTC forecast quality**, not a trading bot.

## Audit conclusions (binding)

Independent validation on the short hourly window showed **RandomForest did not beat always-down** on MAE/dir_acc. This release implements stricter validation and **allows the system to select a baseline** when ML has no confirmed edge.

## Data

| Source | File | Span | Rows |
|--------|------|------|------|
| Coinbase Exchange public candles | `data/btc_daily_coinbase.csv` | 2016-01-01 → 2026-12-20 | 4007 daily |
| Metadata + SHA256 | `data/btc_daily_coinbase.meta.json` | fetched 2026-12-20 | |
| Kraken hourly (short) | `data/btc_hourly.csv` | ~30 days | 721 |

## Validation

Purged expanding walk-forward with embargo; non-overlapping daily targets; temporal hold-out (180d); baselines always-up/down/zero/prev_ret; metrics by regime.

**Selected policy on research window:** `zero` — No confirmed ML edge.

Hold-out: zero MAE 0.0166; ML not selected.

Probabilities remain **uncalibrated** heuristics until enough mature forecasts exist.
