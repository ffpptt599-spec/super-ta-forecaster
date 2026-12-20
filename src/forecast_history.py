"""Immutable forecast log + maturity evaluation."""
from __future__ import annotations
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

HISTORY_DIR = Path(__file__).resolve().parents[1] / "forecasts"
HISTORY_DIR.mkdir(parents=True, exist_ok=True)
LEDGER = HISTORY_DIR / "ledger.jsonl"


def append_forecast(record: dict) -> None:
    record = dict(record)
    record.setdefault("published_at_utc", datetime.now(timezone.utc).isoformat())
    record.setdefault("status", "pending")
    with open(LEDGER, "a") as f:
        f.write(json.dumps(record) + "\n")


def load_ledger() -> list:
    if not LEDGER.exists():
        return []
    rows = []
    with open(LEDGER) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def evaluate_mature(current_price: float, now: Optional[datetime] = None, horizon_hours: int = 24) -> list:
    now = now or datetime.now(timezone.utc)
    evals = []
    for row in load_ledger():
        if row.get("status") == "evaluated":
            continue
        try:
            t0 = datetime.fromisoformat(row["timestamp_utc"].replace("Z", "+00:00"))
        except Exception:
            continue
        age_h = (now - t0).total_seconds() / 3600
        if age_h < horizon_hours * 0.95:
            continue
        pred = row.get("forecast_price_24h")
        start = row.get("current_price")
        if pred is None or start is None:
            continue
        err = current_price - pred
        dir_ok = (pred > start and current_price > start) or (pred < start and current_price < start)
        ev = {
            "forecast_id": row.get("forecast_id") or row.get("timestamp_utc"),
            "forecast_time": row["timestamp_utc"],
            "start_price": start,
            "predicted_price": pred,
            "actual_price": current_price,
            "abs_error": abs(err),
            "error": err,
            "directional_correct": bool(dir_ok),
            "model": row.get("model_name"),
            "regime": row.get("market_regime"),
            "age_hours": round(age_h, 2),
            "evaluated_at_utc": now.isoformat(),
            "status": "evaluated",
        }
        evals.append(ev)
    ev_path = HISTORY_DIR / "evaluations.jsonl"
    with open(ev_path, "a") as f:
        for e in evals:
            f.write(json.dumps(e) + "\n")
    return evals


def summary_stats() -> dict:
    ledger = load_ledger()
    ev_path = HISTORY_DIR / "evaluations.jsonl"
    evals = []
    if ev_path.exists():
        with open(ev_path) as f:
            for line in f:
                if line.strip():
                    evals.append(json.loads(line))
    return {
        "n_published": len(ledger),
        "n_evaluated": len(evals),
        "n_pending": max(0, len(ledger) - len(evals)),
    }
