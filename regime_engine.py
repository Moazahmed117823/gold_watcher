#!/usr/bin/env python3
"""
Deterministic 2-state dynamic weight switcher for gold_watcher (v14).
======================================================================
v14 replaces the 5-regime matrix (normal_cairo / overnight_catchup /
london_ny_overlap / fx_stress / tier1_event) with two clean session
states chosen purely by UTC hour (the Cairo El Sagha trading window):

  frozen : 23:00-08:59 UTC - Sagha closed; the local price cannot
           reprice, so the self-gating stale-catchup gap dominates
           (0.50) and the trend family is split 50/50 between
           technical and consensus (0.125 each).
  open   : 09:00-22:59 UTC - Sagha open; local technicals and global
           consensus carry the trend (0.275 each), stale gap 0.10.

oz_mom24 / fx_mr / gap_mr stay computed and shadow-logged at weight 0.0
so their predictions.csv columns keep populating for live monitoring.

Tier-1 events no longer switch regimes or widen thresholds: within
+/-2.0h of a scheduled event the merged raw score is SHRUNK by
event_shrink = 0.5 (else 1.0), pushing marginal calls to NEUTRAL.

Legacy call compatibility: select_regime() still accepts fx_chg_24h,
gap_z, prev_regime, prev_fx_stress and calibrated_weights - they are
ignored by the v14 matrix (no fx_stress switching, no calibrated
blending, so the walk-forward-verified weights stay exact).
"""
import json
import os
from datetime import datetime, timezone

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CALENDAR_PATH = os.path.join(BASE_DIR, "data", "event_calendar.json")

GROUPS = ("stale", "technical", "consensus", "news", "macro_xasset",
          "oz_mom24", "fx_mr", "gap_mr")

REGIME_WEIGHTS = {
    "frozen": {
        "stale": 0.50, "technical": 0.125, "consensus": 0.125,
        "news": 0.15, "macro_xasset": 0.10,
        "oz_mom24": 0.0, "fx_mr": 0.0, "gap_mr": 0.0,
    },
    "open": {
        "stale": 0.10, "technical": 0.275, "consensus": 0.275,
        "news": 0.20, "macro_xasset": 0.15,
        "oz_mom24": 0.0, "fx_mr": 0.0, "gap_mr": 0.0,
    },
}

REGIME_LABELS = {
    "frozen": ("Frozen Sagha / Overnight Catch-Up",
               "الصاغة مجمدة (ليل) / فجوة التقاطع"),
    "open":   ("Open Cairo Session", "جلسة القاهرة المفتوحة"),
}

EVENT_SHRINK_WINDOW_H = 2.0   # +/- hours around a tier-1 event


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
    """Determine the active session state, v14 weights, and event shrink.

    The regime is picked by UTC hour only: 23:00-08:59 -> "frozen",
    09:00-22:59 -> "open".  Within +/-2.0h of a scheduled tier-1 event
    the returned event_shrink is 0.5 (else 1.0); predictor.py applies it
    to the merged raw score INSTEAD of the old threshold widening.

    fx_chg_24h / gap_z / prev_regime / prev_fx_stress / calibrated_weights
    are accepted for call compatibility with v13 callers and tests but are
    intentionally IGNORED: the v14 matrix is hour-driven only, the weights
    are the exact walk-forward-verified values (no calibrated blending),
    and there is no fx_stress state any more.

    Returns dict with keys:
      regime, label_en, label_ar, weights, event_shrink,
      up_threshold, down_threshold, event_en, event_ar,
      next_event_en, next_event_ar
    """
    now_utc = now_utc or datetime.now(timezone.utc)
    hour = now_utc.hour
    regime = "frozen" if (hour >= 23 or hour <= 8) else "open"
    weights = _renorm(dict(REGIME_WEIGHTS[regime]))

    ev, hrs_until = active_tier1_event(now_utc, calendar_path=calendar_path)
    nxt, days_until = next_upcoming_event(now_utc, calendar_path=calendar_path)
    event_shrink = 1.0
    if ev is not None and abs(hrs_until) <= EVENT_SHRINK_WINDOW_H:
        event_shrink = 0.5

    up_th, dn_th = int(base_up), int(base_down)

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
        "event_shrink": event_shrink,
        "up_threshold": up_th,
        "down_threshold": dn_th,
        "event_en": ev_en,
        "event_ar": ev_ar,
        "next_event_en": nxt_en,
        "next_event_ar": nxt_ar,
    }
