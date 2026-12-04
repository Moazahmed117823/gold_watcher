#!/usr/bin/env python3
"""
Cross-asset macro & gold-equity leading signal (v13.1).
=======================================================
Fetches free, zero-key cross-asset quotes to capture the primary global
drivers of gold:
  - DXY   (US Dollar Index, inverted: stronger USD pressures gold)
  - US10Y (US 10Y Treasury Yield, inverted: higher yields raise opp. cost)
  - GDX vs GLD (Gold miners operating leverage relative to bullion)
  - VIX   (Equity volatility: VIX > 25 dampens risk-on miner signal due to
           temporary margin-call liquidation risk)

Resilience pipeline (v13.1):
  1. Single TradingView batch POST (/global/scan) — avoids 5 rapid GET 403s.
  2. Polite per-symbol TradingView GET for any missing ticker.
  3. Yahoo Finance v8 public chart API fallback for any still-missing ticker.

Fail-soft: if offline or all sources fail, returns weight=0.0 so predictor.py
renormalizes cleanly without crashing.
"""
import argparse
import json
import sys
import time

import requests

TV_SCAN_URL = "https://scanner.tradingview.com/global/scan"
TV_SYMBOL_URL = "https://scanner.tradingview.com/symbol"
YF_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"

HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"),
    "Accept": "application/json",
}

SYMBOLS = {
    "dxy": "TVC:DXY",
    "us10y": "TVC:US10Y",
    "gdx": "AMEX:GDX",
    "gld": "AMEX:GLD",
    "vix": "TVC:VIX",
}

YAHOO_SYMBOLS = {
    "dxy": "DX-Y.NYB",
    "us10y": "^TNX",
    "gdx": "GDX",
    "gld": "GLD",
    "vix": "^VIX",
}


def _clip(x, lo=-1.0, hi=1.0):
    return max(lo, min(hi, x))


def _fetch_tv_batch(timeout=10):
    """Fetch all 5 symbols in a single TradingView POST request."""
    payload = {
        "symbols": {"tickers": list(SYMBOLS.values()), "query": {"types": []}},
        "columns": ["close", "change", "Perf.W"],
    }
    resp = requests.post(TV_SCAN_URL, json=payload, headers=HEADERS, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    rev = {v: k for k, v in SYMBOLS.items()}
    quotes = {}
    for row in data.get("data") or []:
        sym = row.get("s")
        vals = row.get("d") or []
        key = rev.get(sym)
        if key and len(vals) >= 2 and isinstance(vals[0], (int, float)):
            quotes[key] = {
                "close": vals[0],
                "change": vals[1],
                "perf_w": vals[2] if len(vals) >= 3 else None,
                "source": "tv_batch",
            }
    return quotes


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
        "source": "tv_get",
    }


def parse_yahoo_chart(payload):
    """Parse Yahoo Finance v8 chart JSON into {close, change, perf_w, source}."""
    results = ((payload or {}).get("chart") or {}).get("result") or []
    if not results:
        return None
    r0 = results[0] or {}
    meta = r0.get("meta") or {}
    closes = (((r0.get("indicators") or {}).get("quote") or [{}])[0].get("close")) or []
    valid = [float(c) for c in closes if isinstance(c, (int, float))]
    close = meta.get("regularMarketPrice")
    if not isinstance(close, (int, float)) and valid:
        close = valid[-1]
    prev = meta.get("chartPreviousClose") or meta.get("previousClose")
    if len(valid) >= 2:
        prev = valid[-2]
    if not isinstance(close, (int, float)) or not isinstance(prev, (int, float)) or prev == 0:
        return None
    change_pct = (float(close) - float(prev)) / float(prev) * 100.0
    perf_w = None
    if len(valid) >= 5 and valid[0] != 0:
        perf_w = round((float(close) - valid[0]) / valid[0] * 100.0, 3)
    return {
        "close": round(float(close), 4),
        "change": round(change_pct, 4),
        "perf_w": perf_w,
        "source": "yahoo",
    }


def _fetch_yahoo_one(ticker, timeout=10):
    url = YF_CHART_URL.format(ticker=ticker)
    resp = requests.get(
        url,
        params={"range": "5d", "interval": "1d"},
        headers=HEADERS,
        timeout=timeout,
    )
    resp.raise_for_status()
    return parse_yahoo_chart(resp.json())


def score_from_quotes(quotes):
    """Compute cross-asset score in [-1, +1] from fetched quotes dict.

    Weights inside macro_xasset:
      - DXY daily % change (inverted, +/-0.8% saturates)   : 40%
      - US10Y daily % change (inverted, +/-2.5% saturates) : 35%
      - GDX - GLD daily relative performance (+/-2.0% sat) : 25%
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
    # 1) Single TradingView batch POST
    try:
        quotes.update(_fetch_tv_batch(timeout=timeout))
    except Exception as err:  # noqa: BLE001
        print(f"  [macro] TV batch skipped: {err}", file=sys.stderr)

    # 2) Polite per-symbol TradingView GET for any missing ticker
    missing = [k for k in SYMBOLS if k not in quotes]
    for i, key in enumerate(missing):
        if i > 0:
            time.sleep(0.35)
        try:
            q = _fetch_one(SYMBOLS[key], timeout=timeout)
            if isinstance(q.get("change"), (int, float)):
                quotes[key] = q
        except Exception as err:  # noqa: BLE001
            print(f"  [macro] TV {SYMBOLS[key]} skipped: {err}", file=sys.stderr)

    # 3) Yahoo Finance v8 fallback for any still-missing ticker
    still_missing = [k for k in YAHOO_SYMBOLS if k not in quotes]
    for key in still_missing:
        try:
            q = _fetch_yahoo_one(YAHOO_SYMBOLS[key], timeout=timeout)
            if q and isinstance(q.get("change"), (int, float)):
                quotes[key] = q
        except Exception as err:  # noqa: BLE001
            print(f"  [macro] Yahoo {YAHOO_SYMBOLS[key]} skipped: {err}", file=sys.stderr)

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
