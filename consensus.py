#!/usr/bin/env python3
"""
Multi-timeframe XAU/USD consensus via TradingView's public scanner (v13).
=========================================================================
v13 upgrade: replaces the noisy 1-minute (`|1`) rating with a blended
multi-timeframe consensus aligned to a 24-hour prediction horizon:
  - 1-hour (`Recommend.All|60`)  : 40%
  - 4-hour (`Recommend.All|240`) : 40%
  - Daily  (`Recommend.All`)     : 20%

Free, no API key, one GET request. Score in [-1, +1].
"""
import argparse
import json
import sys

import requests

TV_URL = (
    "https://scanner.tradingview.com/symbol"
    "?symbol=OANDA%3AXAUUSD"
    "&fields=Recommend.All%7C60,Recommend.All%7C240,Recommend.All,"
    "Recommend.MA%7C60,Recommend.Other%7C60,close,Perf.W,change%7C60"
    "&no_404=true"
)

MTF_WEIGHTS = (("Recommend.All|60", 0.40),
               ("Recommend.All|240", 0.40),
               ("Recommend.All", 0.20))

HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"),
}


def _label(value):
    if value is None:
        return "n/a"
    if value >= 0.5:
        return "strong buy"
    if value >= 0.15:
        return "buy"
    if value > -0.15:
        return "neutral"
    if value > -0.5:
        return "sell"
    return "strong sell"


def blend_mtf(data):
    """Blend available 1H/4H/1D TradingView ratings -> (score, tf_map)."""
    num, den, tfs = 0.0, 0.0, {}
    for field, w in MTF_WEIGHTS:
        v = data.get(field)
        if isinstance(v, (int, float)):
            fv = max(-1.0, min(1.0, float(v)))
            num += w * fv
            den += w
            tfs[field] = fv
    if den <= 0:
        # Backward-compat fallback if a mock or response only has |1
        v1 = data.get("Recommend.All|1")
        if isinstance(v1, (int, float)):
            fv = max(-1.0, min(1.0, float(v1)))
            return fv, {"Recommend.All|1": fv}
        raise ValueError(f"unexpected payload: {data}")
    return num / den, tfs


def fetch_consensus(timeout=15, retries=2):
    """Return {'group': 'consensus', 'score': float, 'weight': 1.0, 'detail': str}."""
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(TV_URL, headers=HEADERS, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            overall, tfs = blend_mtf(data)
            close = data.get("close")
            if close is None:
                close = data.get("close|1")
            perf_w = data.get("Perf.W")
            chg60 = data.get("change|60")
            h1 = tfs.get("Recommend.All|60")
            h4 = tfs.get("Recommend.All|240")
            d1 = tfs.get("Recommend.All")
            parts = [f"XAU {_label(overall)} ({overall:+.2f})"]
            tf_bits = []
            if h1 is not None:
                tf_bits.append(f"1H {h1:+.2f}")
            if h4 is not None:
                tf_bits.append(f"4H {h4:+.2f}")
            if d1 is not None:
                tf_bits.append(f"1D {d1:+.2f}")
            if tf_bits:
                parts.append(" / ".join(tf_bits))
            if close is not None:
                parts.append(f"spot ${float(close):,.1f}")
            return {
                "group": "consensus",
                "score": round(max(-1.0, min(1.0, overall)), 3),
                "weight": 1.0,
                "detail": " | ".join(parts),
                "close": close,
                "perf_7d_pct": perf_w,
                "chg_1h": chg60,
                "raw": {"overall": overall, "tfs": tfs,
                        "close": close, "perf_w": perf_w, "chg60": chg60},
            }
        except Exception as err:  # noqa: BLE001
            last_err = err
            print(f"  [consensus] attempt {attempt}/{retries} failed: {err}",
                  file=sys.stderr)
    raise RuntimeError(f"TradingView consensus unavailable: {last_err}")


def main():
    ap = argparse.ArgumentParser(description="Multi-timeframe TradingView XAU/USD consensus")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    try:
        result = fetch_consensus()
    except Exception as err:  # noqa: BLE001
        print(f"[consensus] ERROR: {err}", file=sys.stderr)
        result = {"group": "consensus", "score": 0.0, "weight": 0.0,
                  "detail": f"unavailable: {err}"}
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(f"[consensus] score {result['score']:+.3f}  ({result['detail']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
