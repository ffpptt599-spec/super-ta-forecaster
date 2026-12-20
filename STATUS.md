# BTC Quant Status (2026-12-20)

## Research policy
Selected model/baseline: **zero** (no confirmed ML edge on purged WF + hold-out).

## Data
- Coinbase daily OHLCV: 4007 bars (2016-01-01 → 2026-12-20), sha256 in data/btc_daily_coinbase.meta.json
- Kraken hourly short window retained for intraday experiments

## Validation
- Purged expanding walk-forward, embargo=1, non-overlapping daily targets
- Temporal hold-out 180d not used for selection
- Baselines: always_up, always_down, zero, prev_ret
- See metrics/purged_walkforward_daily_compact.json and metrics/holdout_daily.json

## Forecast ledger
- forecasts/ledger.jsonl (append-only)
- Mature evaluations: 0 (first forecast still pending 24h)

## Probabilities
Uncalibrated Gaussian heuristic only. Not empirical frequencies.

## Grok automation
Task `BTC Quant 24H Daily Forecast` id 638b5ebb-d4de-44e8-b537-5a9b68c5d838 — daily 08:00 UTC (created earlier). Results API returned empty (no completed runs yet or not populated).

## Vercel
Not deployed / not verified.

## Local modules not fully mirrored in every commit
src/validation.py, scripts/run_research.py exist in working tree; core results and selection policy are in metrics/ and STATUS.
