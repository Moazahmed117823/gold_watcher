#!/usr/bin/env python3
"""
Deterministic 5-regime dynamic weight switcher for gold_watcher (v13).
======================================================================
Selects the active market regime and weight vector across all 7 signal groups:
  oz_mom24, technical, consensus, fx_mr, gap_mr, macro_xasset, news

Priority order (highest first):
  1. tier1_event      : ±4h around scheduled FOMC, CBE MPC, US CPI/NFP
  2. fx_stress        : |24h USD/EGP move| >= 1.0% immediately, or
                        |move| >= 0.6% / |parallel gap Z| >= 1.5 confirmed
                        for 2 consecutive runs (prev_fx_stress or the
                        previous run was already fx_stress)
  3. overnight_catchup: 23:00-08:00 UTC (Cairo Sagha closed; SGE/LBMA active)
  4. london_ny_overlap: 12:00-16:00 UTC (peak global liquidity / 180-220% ATR)
  5. normal_cairo     : standard Cairo active session

Also applies optional slow-calibrated offsets from tuning.json (when present)
and widens the FLAT band by ±4 pts during pre-event binary risk windows.
"""
import json
import os
from datetime import datetime, timezone

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CALENDAR_PATH = os.path.join(BASE_DIR, "data", "event_calendar.json")

GROUPS = ("oz_mom24", "technical", "consensus", "fx_mr",
          "gap_mr", "macro_xasset", "news")

REGIME_WEIGHTS = {
    "normal_cairo": {
        "oz_mom24": 0.25, "technical": 0.22, "consensus": 0.15,
        "fx_mr": 0.15, "gap_mr": 0.08, "macro_xasset": 0.10, "news": 0.05,
    },
    "overnight_catchup": {
        "oz_mom24": 0.35, "technical": 0.10, "consensus": 0.20,
        "fx_mr": 0.10, "gap_mr": 0.05, "macro_xasset": 0.15, "news": 0.05,
    },
    "london_ny_overlap": {
        "oz_mom24": 0.28, "technical": 0.20, "consensus": 0.20,
        "fx_mr": 0.08, "gap_mr": 0.04, "macro_xasset": 0.15, "news": 0.05,
    },
    "fx_stress": {
        "oz_mom24": 0.20, "technical": 0.12, "consensus": 0.08,
        "fx_mr": 0.28, "gap_mr": 0.20, "macro_xasset": 0.07, "news": 0.05,
    },
    "tier1_event": {
        "oz_mom24": 0.15, "technical": 0.10, "consensus": 0.15,
        "fx_mr": 0.15, "gap_mr": 0.05, "macro_xasset": 0.20, "news": 0.20,
    },
}

REGIME_LABELS = {
    "normal_cairo":      ("Normal Cairo Session", "جلسة القاهرة العادية"),
    "overnight_catchup": ("Overnight / Pre-Open Catch-Up", "فجوة الإغلاق الليلي / ما قبل الافتتاح"),
    "london_ny_overlap": ("London-NY Peak Liquidity", "ذروة سيولة لندن ونيويورك"),
    "fx_stress":         ("Egypt FX / Sagha Stress", "تقلب دولار الصاغة / ضغط العملة"),
    "tier1_event":       ("Tier-1 Central Bank / Macro Event", "حدث اقتصادي / بنك مركزي رئيسي"),
}


def load_events(calendar_path=CALENDAR_PATH):
    """Load scheduled macro events -> list of (datetime_utc, event_dict)."""
    if not os.path.exists(calendar_path):
        return []
    try:
        with open(calendar_path, encoding="utf-8") as fh:
            raw = json.load(fh).get("events") or []
    except (OSError, ValueError):
        return []
    out = []
    for ev in raw:
        try:
            dt = datetime.strptime(ev["utc"], "%Y-%m-%d %H:%M:%S").replace(
                tzinfo=timezone.utc)
            out.append((dt, ev))
        except (KeyError, ValueError, TypeError):
            continue
    out.sort(key=lambda x: x[0])
    return out


def active_tier1_event(now_utc, window_hours=4.0, calendar_path=CALENDAR_PATH):
    """Return (event_dict, hours_until) if within ±window_hours of a tier-1 event."""
    for dt, ev in load_events(calendar_path):
        if int(ev.get("tier", 1)) != 1:
            continue
        delta_h = (dt - now_utc).total_seconds() / 3600.0
        if abs(delta_h) <= window_hours:
            return ev, round(delta_h, 1)
    return None, None


def next_upcoming_event(now_utc, calendar_path=CALENDAR_PATH):
    """Return (event_dict, days_until) for the next scheduled tier-1 event."""
    for dt, ev in load_events(calendar_path):
        delta_h = (dt - now_utc).total_seconds() / 3600.0
        if delta_h >= -1.0:
            return ev, max(0.0, delta_h / 24.0)
    return None, None


def _renorm(weights):
    total = sum(max(0.0, v) for v in weights.values()) or 1.0
    return {k: round(max(0.0, v) / total, 4) for k, v in weights.items()}


def select_regime(now_utc=None, fx_chg_24h=None, gap_z=None,
                  prev_regime=None, base_up=62, base_down=35,
                  calibrated_weights=None, calendar_path=CALENDAR_PATH,
                  prev_fx_stress=False):
    """Determine active regime, dynamic weights, and event-adjusted thresholds.

    2-run confirmation hysteresis for fx_stress: a |24h FX| in [0.6, 1.0)
    (or |gap Z| >= 1.5) only selects fx_stress when the previous run also
    signalled stress (`prev_fx_stress=True`) or already sat in fx_stress
    (`prev_regime == "fx_stress"`).  A move >= 1.0% enters immediately.
    All confirmation arguments default off so existing callers and tests
    keep working unchanged.

    Returns dict with keys:
      regime, label_en, label_ar, weights, up_threshold, down_threshold,
      event_en, event_ar, next_event_en, next_event_ar
    """
    now_utc = now_utc or datetime.now(timezone.utc)
    ev, hrs_until = active_tier1_event(now_utc, calendar_path=calendar_path)
    nxt, days_until = next_upcoming_event(now_utc, calendar_path=calendar_path)

    fx_abs = abs(float(fx_chg_24h)) if isinstance(fx_chg_24h, (int, float)) else 0.0
    gz_abs = abs(float(gap_z)) if isinstance(gap_z, (int, float)) else 0.0

    # Priority 1: Tier-1 macro / central bank window (±4h)
    if ev is not None:
        regime = "tier1_event"
    # Priority 2: FX / Parallel-dollar stress. >=1.0% FX is immediate; the
    # softer 0.6% / Z>=1.5 rule needs 2-run confirmation (real hysteresis:
    # the old "fx_stress_pending" value was never produced, so the rule
    # could never fire from a non-stress regime).
    elif fx_abs >= 1.0 or (
        (fx_abs >= 0.6 or gz_abs >= 1.5)
        and (prev_fx_stress or prev_regime == "fx_stress")
    ):
        regime = "fx_stress"
    # Priority 3: Cairo closed / overnight catch-up (23:00-08:00 UTC)
    elif now_utc.hour >= 23 or now_utc.hour <= 8:
        regime = "overnight_catchup"
    # Priority 4: London-NY peak liquidity overlap (12:00-16:00 UTC)
    elif 12 <= now_utc.hour <= 16:
        regime = "london_ny_overlap"
    else:
        regime = "normal_cairo"

    weights = dict(REGIME_WEIGHTS[regime])

    # Blend 30% slow-calibrated global offsets when provided (keeps regime structure dominant)
    if isinstance(calibrated_weights, dict):
        blended = {}
        for g in GROUPS:
            cw = calibrated_weights.get(g)
            if isinstance(cw, (int, float)) and cw > 0:
                blended[g] = 0.70 * weights[g] + 0.30 * float(cw)
            else:
                blended[g] = weights[g]
        weights = _renorm(blended)
    else:
        weights = _renorm(weights)

    # Pre-event binary risk guard: widen FLAT band by ±4 pts in the 2h before decision
    up_th, dn_th = int(base_up), int(base_down)
    if regime == "tier1_event" and hrs_until is not None and 0.0 <= hrs_until <= 2.0:
        up_th = min(70, up_th + 4)
        dn_th = max(30, dn_th - 4)

    label_en, label_ar = REGIME_LABELS[regime]
    ev_en = f"{ev['name_en']} ({hrs_until:+.1f}h)" if ev else None
    ev_ar = f"{ev['name_ar']} ({hrs_until:+.1f} س)" if ev else None
    nxt_en = (f"{nxt['name_en']} on {nxt['utc'][:10]} (in {days_until:.0f}d)"
              if nxt else None)
    nxt_ar = (f"{nxt['name_ar']} يوم {nxt['utc'][:10]} (بعد {days_until:.0f} يوم)"
              if nxt else None)

    return {
        "regime": regime,
        "label_en": label_en,
        "label_ar": label_ar,
        "weights": weights,
        "up_threshold": up_th,
        "down_threshold": dn_th,
        "event_en": ev_en,
        "event_ar": ev_ar,
        "next_event_en": nxt_en,
        "next_event_ar": nxt_ar,
    }
