# Independent Validation Audit — BTC Quant v0.1

**Date:** 2026-12-20  
**Scope:** Branch `btc-quant-v0.1` implementation (data → features → walk-forward → forecast)  
**Rule:** No synthetic metrics; only recomputed results on the same Kraken hourly sample.

---

## 1. Data audit

| Check | Result |
|-------|--------|
| Rows | 721 hourly candles |
| Timezone | UTC |
| Sorted ascending | Yes |
| Duplicate timestamps | 0 |
| Gaps | All exactly 3600s |
| Nulls in OHLCV | 0 |
| Range | 2026-11-20 07:00 UTC → 2026-12-20 07:00 UTC |

**Verdict:** Clean sample for the available free Kraken window.

### Target definition

`target_ret = log(close[t+24] / close[t])` on hourly bars → true ~24-hour log-return. Spot checks match.

### Look-ahead / leakage

- Features use only past bars.
- Target uses shift(-horizon) then NaN drop — correct.
- No scaler / no feature selection fitted on full data.
- Walk-forward fits only on train prefix.
- **Caveat:** consecutive 24h targets overlap by 23 hours → observations not independent.

---

## 2. Walk-forward (5 folds)

Expanding: min_train=200, step=89, test=89.

| Fold | Train | Train period (UTC) | Test period (UTC) |
|------|-------|--------------------|-------------------|
| 0 | 200 | 2026-11-22 08:00 → 2026-11-30 17:00 | 2026-11-30 18:00 → 2026-12-04 10:00 |
| 1 | 289 | … → 2026-12-04 10:00 | 2026-12-04 11:00 → 2026-12-08 03:00 |
| 2 | 378 | … → 2026-12-08 03:00 | 2026-12-08 04:00 → 2026-12-11 20:00 |
| 3 | 467 | … → 2026-12-11 20:00 | 2026-12-11 21:00 → 2026-12-15 13:00 |
| 4 | 556 | … → 2026-12-15 13:00 | 2026-12-15 14:00 → 2026-12-19 06:00 |

---

## 3. Baseline comparison (aggregate OOS, n=445)

| Model | Dir. Acc | MAE (log-ret) | RMSE | Sign-balanced Acc |
|-------|----------|---------------|------|-------------------|
| **always_down** | **0.582** | **0.0402** | 0.0562 | 0.500 |
| random_forest | 0.571 | 0.0476 | 0.0699 | 0.556 |
| hist_gb | 0.560 | 0.0492 | 0.0739 | 0.543 |
| prev_ret | 0.490 | 0.0565 | 0.0748 | 0.475 |
| ridge | 0.454 | 0.0532 | 0.0794 | 0.400 |
| always_up | 0.418 | 0.0432 | 0.0608 | 0.500 |
| zero | 0.000 | 0.0406 | 0.0577 | 0.000 |

RF does **not** beat always_down on this window for dir_acc or MAE.

---

## 4. MAE scale

MAE 0.0476 is **24h log-return** units. OOS mean |ret| ≈ 0.0406. RF MAE / mean|ret| ≈ 1.17.

---

## 5. Probabilities / range

34.4% / 65.6% and $44.3k–$47.3k come from a **Gaussian heuristic** (pred_ret, σ≈vol_24*√24). **Not calibrated.** Insufficient data for reliable calibration.

---

## 6. Robustness

Fold 0 RF dir_acc 0.393 (weak); folds 2–3 0.70+. Aggregate depends on later folds. Overlapping labels inflate apparent precision.

## Files

- reports/independent_validation.md
- metrics/fold_results.json
- metrics/baseline_comparison.json
