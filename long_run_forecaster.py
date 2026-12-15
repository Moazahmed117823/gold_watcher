#!/usr/bin/env python3
"""
Long-run multi-scenario Egypt gold forecaster (v13).
====================================================
Generates 90-day and 12-month probability-weighted Egypt 21K & 18K gold
scenarios using the exact local pricing identity:

    21K (EGP/g) = (XAU/USD / 31.1034768) * (21/24) * USD_EGP_official * (1 + gap)
    18K (EGP/g) = 21K * (18/21)

Scenarios incorporate:
  - US Fed FOMC & real-yield trajectory (Bear hawkish hikes vs Bull dovish cuts)
  - Central Bank of Egypt (CBE) MPC rate & EGP carry / parallel-gap stress
  - Cross-asset backdrop (DXY, US10Y, GDX/GLD miner leverage, VIX)
  - Upcoming tier-1 macro catalysts from data/event_calendar.json

Logs every run to data/scenarios_history.csv for 30d/90d self-grading and
can send a clean bilingual (EN/AR) Telegram outlook weekly.

Usage:
    python long_run_forecaster.py --dry-run
    python long_run_forecaster.py --json
    python long_run_forecaster.py --send
"""
import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone

import local_premium
import macro_feeds
import regime_engine
import technical

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "data", "gold_prices.csv")
PRED_PATH = os.path.join(BASE_DIR, "data", "predictions.csv")
SCENARIOS_PATH = os.path.join(BASE_DIR, "data", "scenarios_history.csv")
GRAMS_PER_OUNCE = 31.1034768

SCENARIOS_HEADER = [
    "timestamp_utc", "spot_21k", "spot_18k", "spot_xau", "official_fx",
    "sagha_fx", "parallel_gap_pct", "macro_score",
    "bear_21k", "base_21k", "bull_21k", "tail_21k",
    "expected_21k", "expected_18k", "next_event",
]


def egp_per_gram(xau_usd, official_fx, gap_pct, karat=21):
    """Exact Egypt local gram price from XAU/USD, official FX, and Sagha gap %."""
    sagha_fx = official_fx * (1.0 + gap_pct / 100.0)
    return round((xau_usd / GRAMS_PER_OUNCE) * (karat / 24.0) * sagha_fx)


def build_scenarios(spot_xau, official_fx, gap_pct, macro_score=0.0,
                    now_utc=None):
    """Compute 4 probability-weighted 6-12m Egypt 21K & 18K scenarios.

    Macro tilt shifts Bear/Bull probabilities smoothly by up to ±8% based on
    live DXY/US10Y/GDX/GLD cross-asset momentum.
    """
    now_utc = now_utc or datetime.now(timezone.utc)
    tilt = max(-0.08, min(0.08, 0.08 * float(macro_score or 0.0)))

    p_bear = round(max(0.10, 0.25 - tilt), 2)
    p_bull = round(max(0.10, 0.25 + tilt), 2)
    p_tail = 0.10
    p_base = round(1.0 - p_bear - p_bull - p_tail, 2)

    specs = [
        {
            "key": "bear",
            "name_en": "Bear (Hawkish Fed + Tight CBE)",
            "name_ar": "سلبي (تشديد الفيدرالي + تثبيت/رفع المركزي)",
            "prob": p_bear,
            "xau": round(spot_xau * 0.90, 0),
            "fx": round(official_fx * 0.95, 2),
            "gap": max(0.5, round(gap_pct * 0.4, 2)),
        },
        {
            "key": "base",
            "name_en": "Base (Gradual Pivot + Stable EGP)",
            "name_ar": "أساسي (تيسير تدريجي + استقرار نسبي للجنيه)",
            "prob": p_base,
            "xau": round(spot_xau * 1.18, 0),
            "fx": round(official_fx * 1.04, 2),
            "gap": round(max(1.5, min(3.5, gap_pct)), 2),
        },
        {
            "key": "bull",
            "name_en": "Bull (Fed Cuts + Strong CB Buying)",
            "name_ar": "إيجابي (خفض الفائدة الأمريكية + شراء البنوك المركزية)",
            "prob": p_bull,
            "xau": round(spot_xau * 1.32, 0),
            "fx": round(official_fx * 1.06, 2),
            "gap": round(max(2.5, gap_pct + 0.5), 2),
        },
        {
            "key": "tail",
            "name_en": "Tail Stress (Geopolitical + FX Gap)",
            "name_ar": "سيناريو ضغط حاد (توتر إقليمي + اتساع فجوة الدولار)",
            "prob": p_tail,
            "xau": round(spot_xau * 1.28, 0),
            "fx": round(official_fx * 1.12, 2),
            "gap": round(max(6.0, gap_pct + 4.5), 2),
        },
    ]

    for s in specs:
        s["p21"] = egp_per_gram(s["xau"], s["fx"], s["gap"], karat=21)
        s["p18"] = egp_per_gram(s["xau"], s["fx"], s["gap"], karat=18)

    exp_21k = round(sum(s["prob"] * s["p21"] for s in specs))
    exp_18k = round(sum(s["prob"] * s["p18"] for s in specs))
    nxt_ev, days = regime_engine.next_upcoming_event(now_utc)

    return {
        "timestamp_utc": now_utc.strftime("%Y-%m-%d %H:%M:%S"),
        "spot_21k": egp_per_gram(spot_xau, official_fx, gap_pct, 21),
        "spot_18k": egp_per_gram(spot_xau, official_fx, gap_pct, 18),
        "spot_xau": round(spot_xau, 2),
        "official_fx": round(official_fx, 2),
        "sagha_fx": round(official_fx * (1.0 + gap_pct / 100.0), 2),
        "parallel_gap_pct": round(gap_pct, 2),
        "macro_score": round(float(macro_score or 0.0), 3),
        "expected_21k": exp_21k,
        "expected_18k": exp_18k,
        "scenarios": specs,
        "next_event_en": (f"{nxt_ev['name_en']} ({nxt_ev['utc'][:10]}, in {days:.0f}d)"
                          if nxt_ev else "None scheduled"),
        "next_event_ar": (f"{nxt_ev['name_ar']} ({nxt_ev['utc'][:10]}، بعد {days:.0f} يوم)"
                          if nxt_ev else "لا يوجد حدث مجدول"),
    }


def format_message(data, lang="en"):
    """Clean, easy-to-read EN/AR Telegram long-run outlook."""
    if lang == "ar":
        lines = [
            "التوقعات طويلة الأجل للذهب في مصر (6-12 شهراً)",
            f"السعر الحالي: عيار 21 = {data['spot_21k']:,} ج | عيار 18 = {data['spot_18k']:,} ج",
            f"الأوقية: ${data['spot_xau']:,.0f} | دولار الصاغة: {data['sagha_fx']:.2f} (الفجوة {data['parallel_gap_pct']:+.2f}%)",
            "",
            "السيناريوهات المحتملة (عيار 21 / عيار 18):",
        ]
        for s in data["scenarios"]:
            pct = int(round(s["prob"] * 100))
            lines.append(
                f"• {s['name_ar']} ({pct}%): {s['p21']:,} ج / {s['p18']:,} ج"
            )
        lines.extend([
            "",
            f"المتوسط المرجح: عيار 21 ≈ {data['expected_21k']:,} ج | عيار 18 ≈ {data['expected_18k']:,} ج",
            f"الحدث القادم: {data['next_event_ar']}",
            "تحليل استرشادي للسيناريوهات وليس نصيحة استثمارية.",
        ])
        return "\n".join(lines)

    lines = [
        "Egypt Gold Long-Run Outlook (6-12 Months)",
        f"Current: 21K {data['spot_21k']:,} EGP | 18K {data['spot_18k']:,} EGP",
        f"XAU: ${data['spot_xau']:,.0f} | Sagha FX: {data['sagha_fx']:.2f} (gap {data['parallel_gap_pct']:+.2f}%)",
        "",
        "Scenario Paths (21K / 18K):",
    ]
    for s in data["scenarios"]:
        pct = int(round(s["prob"] * 100))
        lines.append(
            f"• {s['name_en']} ({pct}%): {s['p21']:,} / {s['p18']:,} EGP"
        )
    lines.extend([
        "",
        f"Probability-Weighted Target: 21K ~{data['expected_21k']:,} | 18K ~{data['expected_18k']:,} EGP",
        f"Next Major Catalyst: {data['next_event_en']}",
        "Scenario projection, not financial advice.",
    ])
    return "\n".join(lines)


def _log_run(data, path=SCENARIOS_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new_file = not os.path.exists(path)
    by_k = {s["key"]: s["p21"] for s in data["scenarios"]}
    row = {
        "timestamp_utc": data["timestamp_utc"],
        "spot_21k": data["spot_21k"],
        "spot_18k": data["spot_18k"],
        "spot_xau": data["spot_xau"],
        "official_fx": data["official_fx"],
        "sagha_fx": data["sagha_fx"],
        "parallel_gap_pct": data["parallel_gap_pct"],
        "macro_score": data["macro_score"],
        "bear_21k": by_k.get("bear", ""),
        "base_21k": by_k.get("base", ""),
        "bull_21k": by_k.get("bull", ""),
        "tail_21k": by_k.get("tail", ""),
        "expected_21k": data["expected_21k"],
        "expected_18k": data["expected_18k"],
        "next_event": data["next_event_en"],
    }
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new_file:
            w.writerow(SCENARIOS_HEADER)
        w.writerow([row.get(c, "") for c in SCENARIOS_HEADER])


def _last_logged_official_fx(pred_path=None):
    """Latest official USD/EGP logged in predictions.csv, or None.

    Offline fallback for --offline runs: the daily agent logs the official
    rate it saw into every predictions.csv row, so yesterday's value is a
    good offline stand-in for today's official FX. Never touches network.
    """
    pred_path = pred_path or os.path.join(
        os.path.dirname(CSV_PATH), "predictions.csv")
    try:
        with open(pred_path, newline="", encoding="utf-8") as fh:
            rows = [r for r in csv.DictReader(fh)
                    if (r.get("usdegp_official") or "").strip()]
        if not rows:
            return None
        return float(rows[-1]["usdegp_official"])
    except (OSError, ValueError, TypeError, KeyError):
        return None


def run_forecast(csv_path=CSV_PATH, fetch_live_macro=True):
    karats = technical.latest_karat_prices(csv_path)
    spot_xau = karats.get("ounce") or 3700.0
    sagha_fx = karats.get("usd_egp") or 55.0
    off_fx = None
    if fetch_live_macro:
        # live pass only: --offline must make ZERO http calls
        off_fx = local_premium.official_usdegp()
    if off_fx is None:
        # offline (or live fetch failed): derive the official rate from the
        # last logged prediction row, falling back to the Sagha rate itself
        # (gap 0) so the scenario math still has a sane base.
        off_fx = (_last_logged_official_fx(
            os.path.join(os.path.dirname(csv_path), "predictions.csv"))
            or sagha_fx)
    gap_pct = (sagha_fx / off_fx - 1.0) * 100.0 if off_fx else 0.0
    macro_score = 0.0
    if fetch_live_macro:
        try:
            m = macro_feeds.fetch_macro()
            if m.get("weight", 0) > 0:
                macro_score = m["score"]
        except Exception:  # noqa: BLE001
            pass
    return build_scenarios(spot_xau, off_fx, gap_pct, macro_score=macro_score)


def main():
    ap = argparse.ArgumentParser(description="Long-run Egypt gold scenario forecaster")
    ap.add_argument("--dry-run", action="store_true", help="do not write CSV or send Telegram")
    ap.add_argument("--json", action="store_true", help="output JSON")
    ap.add_argument("--send", action="store_true", help="send EN/AR outlook via Telegram")
    ap.add_argument("--offline", action="store_true", help="skip live macro/FX HTTP fetches")
    args = ap.parse_args()

    data = run_forecast(fetch_live_macro=not args.offline)
    en_msg = format_message(data, "en")
    ar_msg = format_message(data, "ar")

    if args.json:
        print(json.dumps(data, ensure_ascii=False))
    else:
        print(en_msg)
        print("\n" + "-" * 48 + "\n")
        print(ar_msg)

    if not args.dry_run:
        _log_run(data)
        if args.send:
            try:
                import predictor
                predictor.send_telegram({"en": en_msg, "ar": ar_msg})
            except Exception as err:  # noqa: BLE001
                print(f"  [long_run] telegram send failed: {err}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
