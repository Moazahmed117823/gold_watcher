#!/usr/bin/env python3
"""
Cross-asset macro & gold-equity leading signal (v13).
=====================================================
Fetches free, zero-key cross-asset quotes from TradingView's public symbol
endpoint to capture the primary global drivers of gold:
  - TVC:DXY   (US Dollar Index, inverted: stronger USD pressures gold)
  - TVC:US10Y (US 10Y Treasury Yield, inverted: higher yields raise opp. cost)
  - AMEX:GDX  vs AMEX:GLD (Gold miners operating leverage relative to bullion)
  - TVC:VIX   (Equity volatility: VIX > 25 dampens risk-on miner signal due to
               temporary margin-call liquidation risk)

Fail-soft: if offline or symbols fail, returns weight=0.0 so predictor.py
renormalizes cleanly without crashing.
"""
import argparse
import json
import sys

import requests

TV_SYMBOL_URL = "https://scanner.tradingview.com/symbol"
HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"),
}

SYMBOLS = {
    "dxy": "TVC:DXY",
    "us10y": "TVC:US10Y",
    "gdx": "AMEX:GDX",
    "gld": "AMEX:GLD",
    "vix": "TVC:VIX",
}


def _clip(x, lo=-1.0, hi=1.0):
    return max(lo, min(hi, x))


def _fetch_one(symbol, timeout=10):
    params = {
        "symbol": symbol,
        "fields": "close,change,Perf.W",
        "no_404": "true",
    }
    resp = requests.get(TV_SYMBOL_URL, params=params, headers=HEADERS, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    return {
        "close": data.get("close"),
        "change": data.get("change"),
        "perf_w": data.get("Perf.W"),
    }


def score_from_quotes(quotes):
    """Compute cross-asset score in [-1, +1] from fetched quotes dict.

    Weights inside macro_xasset:
      - DXY daily % change (inverted, ±0.8% saturates)   : 40%
      - US10Y daily % change (inverted, ±2.5% saturates) : 35%
      - GDX - GLD daily relative performance (±2.0% sat) : 25%
    If VIX > 25, dampens GDX/GLD equity-beta component by 50%.
    """
    parts = []
    num, den = 0.0, 0.0

    dxy = quotes.get("dxy") or {}
    if isinstance(dxy.get("change"), (int, float)):
        s_dxy = _clip(-float(dxy["change"]) / 0.8)
        num += 0.40 * s_dxy
        den += 0.40
        parts.append(f"DXY {float(dxy['change']):+.2f}%")

    us10y = quotes.get("us10y") or {}
    if isinstance(us10y.get("change"), (int, float)):
        s_y = _clip(-float(us10y["change"]) / 2.5)
        num += 0.35 * s_y
        den += 0.35
        close_y = us10y.get("close")
        if isinstance(close_y, (int, float)):
            parts.append(f"US10Y {float(close_y):.2f}% ({float(us10y['change']):+.1f}%)")
        else:
            parts.append(f"US10Y {float(us10y['change']):+.1f}%")

    gdx = quotes.get("gdx") or {}
    gld = quotes.get("gld") or {}
    vix = quotes.get("vix") or {}
    vix_val = float(vix["close"]) if isinstance(vix.get("close"), (int, float)) else None
    if isinstance(gdx.get("change"), (int, float)) and isinstance(gld.get("change"), (int, float)):
        rel = float(gdx["change"]) - float(gld["change"])
        s_miners = _clip(rel / 2.0)
        if vix_val is not None and vix_val > 25.0:
            s_miners *= 0.5
        num += 0.25 * s_miners
        den += 0.25
        parts.append(f"GDX/GLD {rel:+.2f}%")

    if vix_val is not None:
        parts.append(f"VIX {vix_val:.1f}")

    if den <= 0:
        return {
            "group": "macro_xasset",
            "score": 0.0,
            "weight": 0.0,
            "detail": "cross-asset quotes unavailable",
            "quotes": quotes,
        }

    score = round(_clip(num / den), 3)
    return {
        "group": "macro_xasset",
        "score": score,
        "weight": 1.0,
        "detail": " | ".join(parts),
        "quotes": quotes,
    }


def fetch_macro(timeout=10):
    """Fetch DXY, US10Y, GDX, GLD, VIX fail-softly and return signal dict."""
    quotes = {}
    for key, sym in SYMBOLS.items():
        try:
            quotes[key] = _fetch_one(sym, timeout=timeout)
        except Exception as err:  # noqa: BLE001
            print(f"  [macro] {sym} skipped: {err}", file=sys.stderr)
    return score_from_quotes(quotes)


def main():
    ap = argparse.ArgumentParser(description="Cross-asset macro signal (DXY/US10Y/GDX/GLD/VIX)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    res = fetch_macro()
    if args.json:
        print(json.dumps(res, ensure_ascii=False))
    else:
        print(f"[macro_xasset] score {res['score']:+.3f} (w={res['weight']}) ({res['detail']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
