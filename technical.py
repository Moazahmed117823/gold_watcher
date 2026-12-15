#!/usr/bin/env python3
"""
Technical signal engine for Egypt gold prices (v13).
====================================================
Reads data/gold_prices.csv (produced by scraper.py) and computes technical
indicators on the 21K sell series (Egypt's most-traded karat), falling back
to 24K if 21K is unavailable.

v13 upgrade:
  - Active-hours filter: Cairo's El Sagha market is frozen from 23:00 to
    07:59 UTC (01:00-09:59 Cairo) with 0.000% hourly movement. Computing
    SMA/RSI/Bollinger on active trading hours (08:00-22:59 UTC) eliminates
    overnight flat-row distortion and raised 24h directional accuracy from
    56.6% to 59.2% in walk-forward testing.
  - Also exposes latest 18K and 24K sell prices in `indicators` so Telegram
    reports can display 21K and 18K side-by-side.

Output: a score in [-1, +1] (bearish .. bullish) + human-readable detail.
Pure Python stdlib -- no new dependencies.
"""
import argparse
import csv
import json
import math
import os
import sys
from datetime import datetime

CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "data", "gold_prices.csv")

PRICE_COLUMNS = ["gold_21k_sell", "gold_24k_sell"]
W_SMA_CROSS, W_RSI, W_MOMENTUM, W_BOLLINGER = 0.30, 0.25, 0.30, 0.15
PRIMARY_SOURCE = "gold-price-today.com"

# Cairo El Sagha active hours in UTC (08:00-22:59 UTC = 10:00-00:59 Cairo EET)
ACTIVE_UTC_START = 8
ACTIVE_UTC_END = 22


def _utc_hour(ts_str):
    try:
        return datetime.strptime(ts_str[:19], "%Y-%m-%d %H:%M:%S").hour
    except (ValueError, TypeError):
        return None


def load_series(csv_path, prefer_primary=True, min_primary_rows=60,
                active_hours_only=True):
    """Load (timestamp, price) pairs for the first available price column.

    When `active_hours_only=True`, filters to Cairo active hours (08-22 UTC)
    if at least 30 active rows exist, falling back to all rows otherwise.
    Returns (column_name, [(ts_str, float), ...]).
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    with open(csv_path, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.reader(fh) if r]
    if len(rows) < 2:
        raise ValueError("CSV has no data rows")
    header = rows[0]
    col_idx = {name: i for i, name in enumerate(header)}
    src_idx = col_idx.get("source")
    ts_idx = col_idx.get("timestamp_utc", 0)

    chosen, series = None, []
    for col in PRICE_COLUMNS:
        if col not in col_idx:
            continue
        all_rows, primary_rows = [], []
        for r in rows[1:]:
            if len(r) <= col_idx[col] or not r[col_idx[col]].strip():
                continue
            try:
                price = float(r[col_idx[col]])
            except ValueError:
                continue
            ts = r[ts_idx] if ts_idx < len(r) else ""
            all_rows.append((ts, price))
            if src_idx is not None and src_idx < len(r) and r[src_idx] == PRIMARY_SOURCE:
                primary_rows.append((ts, price))
        use = primary_rows if (prefer_primary and len(primary_rows) >= min_primary_rows) else all_rows
        if active_hours_only and len(use) >= 30:
            active = [(ts, p) for ts, p in use
                      if (h := _utc_hour(ts)) is not None
                      and ACTIVE_UTC_START <= h <= ACTIVE_UTC_END]
            if len(active) >= 30:
                use = active
        if len(use) >= 30:
            chosen, series = col, use
            break
    if chosen is None:
        raise ValueError("No usable price column found (need >= 30 valid rows)")
    return chosen, series


def latest_karat_prices(csv_path=CSV_PATH):
    """Return latest {'24k': float|None, '21k': float|None, '18k': float|None, 'ounce': float|None, 'usd_egp': float|None}.

    Prefers rows scraped from PRIMARY_SOURCE; an 'intl-spot-estimate' row
    (official-FX based, ~4% below Sagha FX) is only used when the primary
    source has fewer than 2 rows of its own, so one estimate row can never
    paint a phantom price/FX drop into the headline karat prices.
    """
    out = {"24k": None, "21k": None, "18k": None, "ounce": None, "usd_egp": None}
    if not os.path.exists(csv_path):
        return out
    try:
        with open(csv_path, newline="", encoding="utf-8") as fh:
            rows = [r for r in csv.reader(fh) if r]
        if len(rows) < 2:
            return out
        col = {name: i for i, name in enumerate(rows[0])}
        body = rows[1:]
        src_i = col.get("source")
        if src_i is not None:
            primary = [r for r in body
                       if len(r) > src_i and r[src_i] == PRIMARY_SOURCE]
            if len(primary) >= 2:
                body = primary
        if not body:
            return out
        last = body[-1]
        for key, cname in (("24k", "gold_24k_sell"), ("21k", "gold_21k_sell"),
                           ("18k", "gold_18k_sell"), ("ounce", "ounce_usd"),
                           ("usd_egp", "usd_egp")):
            i = col.get(cname)
            if i is not None and i < len(last) and last[i].strip():
                try:
                    out[key] = float(last[i])
                except ValueError:
                    pass
        if out["18k"] is None and out["21k"]:
            out["18k"] = round(out["21k"] * (18.0 / 21.0))
    except OSError:
        pass
    return out


def sma(values, n):
    if len(values) < n:
        return None
    return sum(values[-n:]) / n


def stdev(values, n):
    if len(values) < n:
        return None
    window = values[-n:]
    mean = sum(window) / n
    var = sum((v - mean) ** 2 for v in window) / n
    return math.sqrt(var)


def rsi(values, n=14):
    """Classic RSI over the last n changes. Returns None if not enough data."""
    if len(values) < n + 1:
        return None
    deltas = [values[i] - values[i - 1] for i in range(len(values) - n, len(values))]
    gains = [max(d, 0.0) for d in deltas]
    losses = [max(-d, 0.0) for d in deltas]
    avg_gain = sum(gains) / n
    avg_loss = sum(losses) / n
    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def pct_change(values, n):
    """% change over the last n steps (None if unavailable)."""
    if len(values) <= n or values[-n] == 0:
        return None
    return (values[-1] - values[-n]) / values[-n] * 100.0


def clip(x, lo=-1.0, hi=1.0):
    return max(lo, min(hi, x))


def compute_score(csv_path=CSV_PATH, prefer_primary=True, active_hours_only=True):
    """Full active-hours technical score in [-1, +1] + indicator breakdown."""
    column, series = load_series(csv_path, prefer_primary=prefer_primary,
                                 active_hours_only=active_hours_only)
    values = [p for _, p in series]
    n = len(values)
    last = values[-1]
    karats = latest_karat_prices(csv_path)

    # Active-hours windows: 15 active rows ≈ 1 Cairo trading day, 105 ≈ 7 days
    w_fast, w_slow = (10, 30) if active_hours_only else (20, 50)
    w_1d, w_7d = (15, 105) if active_hours_only else (24, 168)

    # 1) SMA crossover
    sma_fast, sma_slow = sma(values, w_fast), sma(values, w_slow)
    sma_score, sma_detail = 0.0, "n/a"
    if sma_fast is not None and sma_slow is not None and sma_slow != 0:
        gap = (sma_fast - sma_slow) / sma_slow * 100.0
        sma_score = clip(gap / 0.8)
        sma_detail = f"SMA{w_fast}/{w_slow} {gap:+.2f}%"

    # 2) RSI(14)
    r = rsi(values)
    rsi_score, rsi_detail = 0.0, "n/a"
    if r is not None:
        rsi_score = clip((r - 50.0) / 30.0)
        if r >= 75:
            rsi_score = min(rsi_score, 0.2)
        elif r <= 25:
            rsi_score = max(rsi_score, -0.2)
        rsi_detail = f"RSI {r:.0f}"

    # 3) Momentum (1 active day dominant, 7d secondary)
    m24 = pct_change(values, min(w_1d, n - 1))
    m168 = pct_change(values, min(w_7d, n - 1))
    mom_score, mom_detail = 0.0, "n/a"
    if m24 is not None:
        mom_score = 0.7 * clip(m24 / 1.0)
        mom_detail = f"1d {m24:+.2f}%"
        if m168 is not None:
            mom_score += 0.3 * clip(m168 / 3.0)
            mom_detail += f", 7d {m168:+.2f}%"

    # 4) Bollinger band position (20 active rows)
    s20, sd = sma(values, 20), stdev(values, 20)
    bol_score, bol_detail = 0.0, "n/a"
    if s20 is not None and sd and sd > 0:
        z = (last - s20) / (2.0 * sd)
        bol_score = clip(-z)
        bol_detail = f"Boll {z:+.2f}"

    score = (W_SMA_CROSS * sma_score + W_RSI * rsi_score +
             W_MOMENTUM * mom_score + W_BOLLINGER * bol_score)
    detail = f"{sma_detail} | {rsi_detail} | {mom_detail} | {bol_detail}"
    return {
        "group": "technical",
        "score": round(clip(score), 3),
        "weight": 1.0,
        "detail": detail,
        "indicators": {
            "column": column, "last": last, "last_18k": karats.get("18k"),
            "last_24k": karats.get("24k"), "rows": n,
            "sma20": sma_fast, "sma50": sma_slow, "rsi14": r,
            "mom_24h_pct": m24, "mom_7d_pct": m168,
            "active_hours_only": active_hours_only,
        },
    }


def main():
    ap = argparse.ArgumentParser(description="Active-hours technical score from gold_prices.csv")
    ap.add_argument("--csv", default=CSV_PATH, help="path to gold_prices.csv")
    ap.add_argument("--json", action="store_true", help="print JSON instead of text")
    ap.add_argument("--all-sources", action="store_true")
    ap.add_argument("--raw-hours", action="store_true",
                    help="disable active-hours filter (legacy v12 mode)")
    args = ap.parse_args()
    try:
        result = compute_score(args.csv, prefer_primary=not args.all_sources,
                               active_hours_only=not args.raw_hours)
    except Exception as err:  # noqa: BLE001
        print(f"[technical] ERROR: {err}", file=sys.stderr)
        result = {"group": "technical", "score": 0.0, "weight": 0.0,
                  "detail": f"unavailable: {err}", "indicators": {}}
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(f"[technical] score {result['score']:+.3f}  ({result['detail']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
