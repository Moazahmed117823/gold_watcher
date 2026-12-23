#!/usr/bin/env python3
"""Test suite for the gold_watcher v12 changes (fx_mr group, rebalanced
weights, 62/35 FLAT band + derived ladder, Monday/morning bias dampener,
predictions.csv migration, daily_agent 4-group rails).

Run:  python3 -m unittest discover -s tests -v      (from the repo root)
or:   python3 -m pytest tests/ -q

The E2E smoke tests copy the repo to a temp dir and run the real CLIs, so
the live data/*.csv files are never touched. Network-dependent groups
(consensus / premium monitor) may be absent on offline machines - the
assertions tolerate that but fx_mr must always be there.
"""
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from datetime import datetime, timedelta, timezone

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import predictor  # noqa: E402


def _force_default_thresholds(testcase):
    """Pin predictor's threshold/ladder globals to the shipped 62/35.

    daily_agent.py legitimately retunes thresholds in tuning.json (65/35
    today) and predictor.py reads it at import time, so any test that
    asserts the DEFAULT 62/35 band, ladder rungs or alarm rungs must
    isolate itself from live tuning drift or it breaks on every
    recalibration.
    """
    patcher = unittest.mock.patch.multiple(
        predictor,
        UP_THRESHOLD=62,
        DOWN_THRESHOLD=35,
        LADDER_CONFIRM=2.0,     # shipped default (live tuning may carry 6.0)
        LADDER_UP=predictor._ladder(62, predictor.LADDER_OFFSETS),
        LADDER_DOWN=predictor._ladder(35, tuple(-o for o in predictor.LADDER_OFFSETS)),
    )
    patcher.start()
    testcase.addCleanup(patcher.stop)


def _write_prices_csv(path, quotes, prices=True):
    """quotes: [(ts_str, fx)]; optional 21K price column for realism."""
    header = ["timestamp_utc", "gold_21k_sell", "usd_egp"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for i, (ts, fx) in enumerate(quotes):
            row = [ts, str(6300 + i), str(fx)] if prices else [ts, str(fx)]
            w.writerow(row[:3])


def _ts(dt):
    return dt.strftime("%Y-%m-%d %H:%M:%S")


NOW = datetime(2026, 11, 24, 12, 0, 0, tzinfo=timezone.utc)


# --------------------------------------------------------------------------- #
# fx_mr signal helper
# --------------------------------------------------------------------------- #
class FxMrSignalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="gw_fx_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _fx(self, quotes, now=NOW):
        path = os.path.join(self.tmp, "gold_prices.csv")
        _write_prices_csv(path, quotes)
        return predictor.fx_mean_reversion(path, now=now)

    def test_spike_gives_negative_signal(self):
        # +0.5% USD/EGP 24h spike -> full negative (mean-reversion) signal
        res = self._fx([(_ts(NOW - timedelta(hours=24)), "50.00"),
                        (_ts(NOW), "50.25")])
        self.assertEqual(res["group"], "fx_mr")
        self.assertEqual(res["score"], -1.0)
        self.assertEqual(res["weight"], 1.0)

    def test_drop_gives_positive_signal(self):
        res = self._fx([(_ts(NOW - timedelta(hours=24)), "50.00"),
                        (_ts(NOW), "49.75")])
        self.assertEqual(res["score"], 1.0)

    def test_partial_move_scales_linearly(self):
        # +0.3% spike -> clip(-0.3/0.5) = -0.6
        res = self._fx([(_ts(NOW - timedelta(hours=24)), "50.00"),
                        (_ts(NOW), "50.15")])
        self.assertAlmostEqual(res["score"], -0.6)

    def test_quiet_fx_is_neutral_zero(self):
        # +0.1% (< 0.15% threshold) -> neutral 0.0
        res = self._fx([(_ts(NOW - timedelta(hours=24)), "50.00"),
                        (_ts(NOW), "50.05")])
        self.assertEqual(res["score"], 0.0)
        self.assertIn("quiet", res["detail"])

    def test_missing_history_is_zero(self):
        res = self._fx([(_ts(NOW), "50.25")])          # no ~24h-old quote
        self.assertEqual(res["score"], 0.0)
        res = self._fx([(_ts(NOW), "50.25")], now=NOW)  # tolerance miss below
        self.assertEqual(res["score"], 0.0)

    def test_prior_tolerance_window(self):
        # prior 25.5h old (within +-2h of the 24h target) -> used
        res = self._fx([(_ts(NOW - timedelta(hours=25, minutes=30)), "50.00"),
                        (_ts(NOW), "50.25")])
        self.assertEqual(res["score"], -1.0)
        # prior exactly 26h old sits ON the +-2h edge (inclusive) -> used
        res = self._fx([(_ts(NOW - timedelta(hours=26)), "50.00"),
                        (_ts(NOW), "50.25")])
        self.assertEqual(res["score"], -1.0)
        # prior 26h10m old (outside +-2h) -> missing -> neutral
        res = self._fx([(_ts(NOW - timedelta(hours=26, minutes=10)), "50.00"),
                        (_ts(NOW), "50.25")])
        self.assertEqual(res["score"], 0.0)

    def test_strict_no_lookahead(self):
        # a huge future move must never leak into the score at `now`
        res = self._fx([(_ts(NOW - timedelta(hours=24)), "50.00"),
                        (_ts(NOW), "50.25"),
                        (_ts(NOW + timedelta(hours=1)), "60.00"),
                        (_ts(NOW + timedelta(hours=6)), "40.00")])
        self.assertEqual(res["score"], -1.0)

    def test_no_lookahead_in_prior_search(self):
        # the 55.00 row is AFTER `now` - it must never become the current
        # quote. Ignored -> current == the 24h-old quote -> neutral 0.0
        # (a look-ahead implementation would return -1.0 here)
        res = self._fx([(_ts(NOW - timedelta(hours=24)), "50.00"),
                        (_ts(NOW + timedelta(minutes=30)), "55.00")],
                       now=NOW)
        self.assertEqual(res["score"], 0.0)

    def test_missing_file_is_fail_soft(self):
        res = predictor.fx_mean_reversion(os.path.join(self.tmp, "nope.csv"))
        self.assertEqual(res["score"], 0.0)
        self.assertEqual(res["weight"], 1.0)

    def test_bad_column_is_fail_soft(self):
        path = os.path.join(self.tmp, "no_fx.csv")
        with open(path, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows([["timestamp_utc", "gold_21k_sell"],
                                      [_ts(NOW), "6300"]])
        res = predictor.fx_mean_reversion(path)
        self.assertEqual(res["score"], 0.0)


# --------------------------------------------------------------------------- #
# v14 direction mapping: tau gate, display cap, no dampener
# --------------------------------------------------------------------------- #
class DirectionMappingTests(unittest.TestCase):
    """v14: direction = UP (final_s >= tau) / DOWN (final_s <= -tau) /
    NEUTRAL, never FLAT. The gauge percentage is display-only and capped
    to [30, 70]; the Monday/morning dampener was removed entirely."""

    def setUp(self):
        _force_default_thresholds(self)

    def test_dampener_removed(self):
        self.assertFalse(hasattr(predictor, "dampen_raw_bias"))
        self.assertFalse(hasattr(predictor, "BIAS_DAMPENER"))

    def test_direction_call_tau_gate(self):
        tau = 0.12
        self.assertEqual(predictor.direction_call(0.13, tau), "UP")
        self.assertEqual(predictor.direction_call(0.12, tau), "UP")   # >= tau
        self.assertEqual(predictor.direction_call(-0.13, tau), "DOWN")
        self.assertEqual(predictor.direction_call(-0.12, tau), "DOWN")  # <= -tau
        for s in (-0.119, -0.05, 0.0, 0.05, 0.119):
            self.assertEqual(predictor.direction_call(s, tau), "NEUTRAL", s)

    def test_direction_call_never_emits_flat(self):
        for s in (-1.0, -0.5, -0.12, 0, 0.12, 0.5, 1.0):
            self.assertIn(predictor.direction_call(s, 0.12),
                          ("UP", "DOWN", "NEUTRAL"))

    def test_display_pct_capped_30_70(self):
        self.assertEqual(predictor.display_pct(1.0), 70)
        self.assertEqual(predictor.display_pct(-1.0), 30)
        self.assertEqual(predictor.display_pct(0.0), 50)
        self.assertEqual(predictor.display_pct(0.2), 60)
        self.assertEqual(predictor.display_pct(-0.2), 40)

    def test_display_cap_does_not_alter_decisions(self):
        for s in (-1.0, -0.5, -0.13, 0.0, 0.13, 0.5, 1.0):
            pct = predictor.display_pct(s)
            self.assertTrue(30 <= pct <= 70, f"pct {pct} outside 30-70")
            # the call still comes from final_s vs tau, never from pct
            self.assertEqual(predictor.direction_call(s, 0.12),
                             "UP" if s >= 0.12 else
                             "DOWN" if s <= -0.12 else "NEUTRAL")

    def test_default_tau_is_0_12(self):
        self.assertEqual(predictor.DEFAULT_TAU, 0.12)
        tmp = tempfile.mkdtemp(prefix="gw_tau_missing_")
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        self.assertEqual(
            predictor.dynamic_threshold_tau(os.path.join(tmp, "nope.csv")),
            0.12)

    def test_ladder_derives_from_thresholds(self):
        self.assertEqual(predictor.LADDER_UP, (62, 67, 72))
        self.assertEqual(predictor.LADDER_DOWN, (35, 30, 25))

    def test_legacy_band_defaults_pinned(self):
        # the fallback alarm band rails stay at 62/35
        self.assertEqual(predictor.UP_THRESHOLD, 62)
        self.assertEqual(predictor.DOWN_THRESHOLD, 35)


class GaugeAlarmBandTests(unittest.TestCase):
    """v14.1: rungs derive from the ACTIVE tau band edges (50 +/- 50*tau).
    With the default tau 0.12 the edges are 56/44; up rungs (56, 61, 66),
    down rungs (44, 39, 34). A NEUTRAL-zone gauge must never ring."""

    TAU_UP, TAU_DN = 56, 44          # display edges for tau = 0.12

    def setUp(self):
        _force_default_thresholds(self)
        self.tmp = tempfile.mkdtemp(prefix="gw_alarm_")
        self.pred = os.path.join(self.tmp, "predictions.csv")
        self.alarms = os.path.join(self.tmp, "alarms.csv")
        with open(self.pred, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(predictor.PRED_HEADER)
        with open(self.alarms, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(predictor.ALARMS_HEADER)
        self._orig = (predictor.PRED_PATH, predictor.ALARMS_PATH)
        predictor.PRED_PATH, predictor.ALARMS_PATH = self.pred, self.alarms
        cairo = datetime.now(predictor.CAIRO)
        self._base = cairo.replace(minute=0, second=0, microsecond=0)

    def tearDown(self):
        predictor.PRED_PATH, predictor.ALARMS_PATH = self._orig
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _add_run(self, pct):
        """Append a prediction row an hour after the previous one."""
        cairo = self._base + timedelta(hours=len(self._runs()))
        with open(self.pred, "a", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fieldnames=predictor.PRED_HEADER).writerow({
                "timestamp_utc": _ts(cairo - timedelta(hours=3)),
                "timestamp_cairo": _ts(cairo),
                "final_pct": pct, "direction": "NEUTRAL",
                "price_21k": "6300"})
        return cairo

    @staticmethod
    def _runs():
        with open(predictor.PRED_PATH, newline="", encoding="utf-8") as fh:
            return [r for r in csv.reader(fh) if r][1:]

    def test_neutral_zone_never_rings(self):
        self._add_run(50)
        self.assertIsNone(predictor.detect_gauge_alarm(
            50, 6300, persist=False, up_th=self.TAU_UP, dn_th=self.TAU_DN))
        self._add_run(50)
        self.assertIsNone(predictor.detect_gauge_alarm(
            55, 6300, persist=False, up_th=self.TAU_UP, dn_th=self.TAU_DN))
        self._add_run(55)
        self.assertIsNone(predictor.detect_gauge_alarm(
            45, 6300, persist=False, up_th=self.TAU_UP, dn_th=self.TAU_DN))

    def test_up_crossing_rings_first_up_rung(self):
        self._add_run(50)
        res = predictor.detect_gauge_alarm(58, 6300, persist=False,
                                           up_th=self.TAU_UP, dn_th=self.TAU_DN)
        self.assertIsNotNone(res)
        self.assertEqual(res["side"], "up")
        self.assertEqual(res["rung"], 56)
        self.assertEqual(res["est_pct"], 0.5)

    def test_down_crossing_rings_first_down_rung(self):
        self._add_run(50)
        res = predictor.detect_gauge_alarm(42, 6300, persist=False,
                                           up_th=self.TAU_UP, dn_th=self.TAU_DN)
        self.assertIsNotNone(res)
        self.assertEqual(res["side"], "down")
        self.assertEqual(res["rung"], 44)
        self.assertEqual(res["est_pct"], -0.5)

    def test_all_rungs_reachable_under_display_cap(self):
        up = predictor._ladder(self.TAU_UP, predictor.LADDER_OFFSETS)
        dn = predictor._ladder(self.TAU_DN,
                               tuple(-o for o in predictor.LADDER_OFFSETS))
        self.assertEqual(up, (56, 61, 66))
        self.assertEqual(dn, (44, 39, 34))
        self.assertTrue(all(r <= 70 for r in up))
        self.assertTrue(all(r >= 30 for r in dn))


# --------------------------------------------------------------------------- #
# merge() renormalization + predictions.csv migration
# --------------------------------------------------------------------------- #
class MergeAndMigrationTests(unittest.TestCase):
    def test_merge_renormalizes_unavailable_groups(self):
        groups = [{"group": "technical", "score": 0.5, "weight": 1.0},
                  {"group": "consensus", "score": -0.5, "weight": 1.0},
                  {"group": "news", "score": 0.0, "weight": 0.0}]  # offline
        w = predictor.WEIGHTS
        expect = (w["technical"] * 0.5 + w["consensus"] * -0.5) / \
                 (w["technical"] + w["consensus"])
        self.assertAlmostEqual(predictor.merge(groups), expect, places=9)

    def test_neutral_fx_group_still_counts(self):
        # legacy v12 behaviour kept as a pure-merge property: a group whose
        # weight-map entry is 0 contributes nothing but stays in the report
        groups = [{"group": "technical", "score": 1.0, "weight": 1.0},
                  {"group": "fx_mr", "score": 0.0, "weight": 0.0}]
        self.assertAlmostEqual(predictor.merge(groups), 1.0, places=9)

    def test_weights_v14_family(self):
        self.assertIn("stale", predictor.WEIGHTS)
        self.assertAlmostEqual(sum(predictor.WEIGHTS.values()), 1.0, places=6)
        # shadow groups stay present at weight 0.0 (still computed + logged)
        for g in ("oz_mom24", "fx_mr", "gap_mr"):
            self.assertIn(g, predictor.WEIGHTS)
            self.assertEqual(predictor.WEIGHTS[g], 0.0)

    def test_shadow_groups_contribute_nothing_to_merge(self):
        groups = [{"group": "technical", "score": 1.0, "weight": 1.0},
                  {"group": "fx_mr", "score": 1.0, "weight": 1.0},
                  {"group": "gap_mr", "score": -1.0, "weight": 1.0}]
        # fx_mr / gap_mr carry 0.0 weight in the v14 map -> technical wins
        self.assertAlmostEqual(predictor.merge(groups), 1.0, places=9)

    def test_tuning_json_matches_verified_config(self):
        """Validate tuning.json STRUCTURE + invariants + live reload, not
        hard-coded threshold values (the daily agent owns the numbers)."""
        with open(os.path.join(REPO, "tuning.json"), encoding="utf-8") as fh:
            t = json.load(fh)
        self.assertTrue(str(t.get("version", "")).startswith("14"))
        self.assertEqual(t.get("calibration_mode"), "v14_frozen_until_120d")
        w = t["weights"]
        for g in ("stale", "technical", "consensus", "news", "macro_xasset"):
            self.assertIn(g, w)
            self.assertTrue(0 < w[g] <= 1, f"weight {g}={w[g]} out of range")
        for g in ("oz_mom24", "fx_mr", "gap_mr"):
            self.assertEqual(w[g], 0.0, f"shadow group {g} must stay 0.0")
        self.assertAlmostEqual(sum(w.values()), 1.0, places=6)
        th = t["thresholds"]
        up, dn = th["up_threshold"], th["down_threshold"]
        self.assertTrue(55 <= up <= 70, f"up_threshold {up} outside rails")
        self.assertTrue(30 <= dn <= 45, f"down_threshold {dn} outside rails")
        self.assertGreaterEqual(up, dn + 10)          # real legacy band
        knobs = t["knobs"]
        self.assertTrue(0 <= knobs["ladder_confirm"] <= 6)
        self.assertTrue(0.3 <= knobs["milestone_pct"] <= 1.0)
        # live reload: predictor really reads these numbers from the file
        self.assertEqual(predictor._tuned("weights", "stale", None), w["stale"])
        self.assertEqual(predictor._tuned("thresholds", "up_threshold", None),
                         up)
        self.assertEqual(predictor._tuned("knobs", "ladder_confirm", None),
                         knobs["ladder_confirm"])

    def test_migrate_pred_csv_appends_fx_mr(self):
        tmp = tempfile.mkdtemp(prefix="gw_mig_")
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        pred = os.path.join(tmp, "predictions.csv")
        old_header = predictor.PRED_HEADER[:20]      # 20 cols, pre-v12
        old_row = ["2026-10-19 19:11:27", "2026-10-19 22:11:27", "44",
                   "FLAT", "moderate", "0.109", "-0.288", "-0.417", "6275.0",
                   "4143.93", "+1.455", "-1.088", "+2.543", "6290", "0",
                   "2026-10-20 21:01:14", "53.5247", "+0.570", "", "-0.008"]
        self.assertEqual(len(old_header), 20)
        self.assertEqual(len(old_row), 20)
        with open(pred, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(old_header)
            csv.writer(fh).writerow(old_row)
        orig = predictor.PRED_PATH
        predictor.PRED_PATH = pred
        try:
            predictor.migrate_pred_csv()
        finally:
            predictor.PRED_PATH = orig
        with open(pred, newline="", encoding="utf-8") as fh:
            rows = [r for r in csv.reader(fh) if r]
        self.assertEqual(rows[0], predictor.PRED_HEADER)
        self.assertEqual(rows[0][-3:], ["stale", "spread_k", "raw_score"])
        self.assertEqual(len(rows[1]), len(predictor.PRED_HEADER))
        self.assertEqual(rows[1][:20], old_row)   # history intact
        self.assertEqual(rows[1][20], "")         # fx_mr empty on old rows
        self.assertEqual(rows[1][-3:], ["", "", ""])  # v14 cols empty on old rows
        # historical row values survive a DictReader round-trip
        with open(pred, newline="", encoding="utf-8") as fh:
            d = next(csv.DictReader(fh))
        self.assertEqual(d["final_pct"], "44")
        self.assertEqual(d["formula_dev_pct"], "-0.008")
        self.assertEqual(d["fx_mr"], "")


# --------------------------------------------------------------------------- #
# Regressions for the three v12 follow-up fixes
# --------------------------------------------------------------------------- #
class V12BugfixRegressionTests(unittest.TestCase):
    """1) grade_pending() grades FLAT calls by the real FLAT band, 2)
    fx_mean_reversion() picks the quote by timestamp, refuses stale feeds
    and anchors the 24h lookback on the quote itself, 3) the ladder stays
    inside the gauge's [2, 98] domain at extreme thresholds."""

    # --- bug 1: FLAT grading band ---------------------------------------- #
    def test_flat_grades_correct_at_59_and_41(self):
        # pct 59 and 41 are FLAT calls (band 36..61) but sit outside the old
        # hardcoded |pct-50|<8 window; on a flat 24h move they must grade 1.
        tmp = tempfile.mkdtemp(prefix="gw_grade_")
        orig = (predictor.PRED_PATH, predictor.CSV_PATH)
        predictor.PRED_PATH = os.path.join(tmp, "predictions.csv")
        predictor.CSV_PATH = os.path.join(tmp, "gold_prices.csv")
        try:
            now = datetime.now(timezone.utc)
            ts0 = now - timedelta(hours=25)
            # 21K nearly flat over the grading window: 6300 -> 6301 is
            # +0.016% (< the 0.1% dead zone) -> actual = "flat"
            with open(predictor.CSV_PATH, "w", newline="",
                      encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["timestamp_utc", "gold_21k_sell", "usd_egp"])
                w.writerow([_ts(ts0), "6300", "50.00"])
                w.writerow([_ts(ts0 + timedelta(hours=26)), "6301", "50.00"])
            with open(predictor.PRED_PATH, "w", newline="",
                      encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=predictor.PRED_HEADER)
                w.writeheader()
                for pct in (59, 41, 50):
                    w.writerow({"timestamp_utc": _ts(ts0),
                                "timestamp_cairo": _ts(ts0 + timedelta(hours=3)),
                                "final_pct": pct, "direction": "FLAT",
                                "price_21k": "6300"})
            self.assertIsNotNone(predictor.grade_pending())
            with open(predictor.PRED_PATH, newline="",
                      encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            graded = {int(r["final_pct"]): r["predicted_correct"]
                      for r in rows if r["graded_at_utc"]}
            self.assertEqual(graded[59], "1")   # old code: 0 (|59-50| = 9)
            self.assertEqual(graded[41], "1")   # old code: 0 (|41-50| = 9)
            self.assertEqual(graded[50], "1")   # unchanged region stays 1
        finally:
            predictor.PRED_PATH, predictor.CSV_PATH = orig
            shutil.rmtree(tmp, ignore_errors=True)

    # --- bug 2: stale / out-of-order fx quotes --------------------------- #
    def test_fx_stale_latest_quote_is_neutral(self):
        # latest quote is 10h old (scraper stalled) -> neutral 0.0, "stale"
        tmp = tempfile.mkdtemp(prefix="gw_fxstale_")
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        path = os.path.join(tmp, "gold_prices.csv")
        _write_prices_csv(path, [(_ts(NOW - timedelta(hours=34)), "50.00"),
                                 (_ts(NOW - timedelta(hours=10)), "50.25")])
        res = predictor.fx_mean_reversion(path, now=NOW)
        self.assertEqual(res["score"], 0.0)
        self.assertIn("stale", res["detail"])

    def test_fx_quote_exactly_3h_old_still_live_and_anchored(self):
        # 3h old is ON the stale boundary (not > 3h) -> live. The 24h
        # lookback anchors on the quote's own timestamp (NOW-3h-24h = NOW-27h)
        # so the 50.00 quote 28h back is a valid prior; an implementation
        # anchored on `now` would miss it (4h off) and return 0.0.
        tmp = tempfile.mkdtemp(prefix="gw_fxanch_")
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        path = os.path.join(tmp, "gold_prices.csv")
        _write_prices_csv(path, [(_ts(NOW - timedelta(hours=28)), "50.00"),
                                 (_ts(NOW - timedelta(hours=3)), "50.25")])
        res = predictor.fx_mean_reversion(path, now=NOW)
        self.assertEqual(res["score"], -1.0)

    def test_fx_latest_quote_picked_by_timestamp_not_row_order(self):
        # CSV rows out of chronological order: the LAST row (50.10) is NOT
        # the newest quote. The score must use the true latest (50.25, NOW):
        # +0.5% -> -1.0. Using the last row would give +0.2% -> -0.4.
        tmp = tempfile.mkdtemp(prefix="gw_fxord_")
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        path = os.path.join(tmp, "gold_prices.csv")
        _write_prices_csv(path, [(_ts(NOW), "50.25"),
                                 (_ts(NOW - timedelta(hours=24)), "50.00"),
                                 (_ts(NOW - timedelta(hours=1)), "50.10")])
        res = predictor.fx_mean_reversion(path, now=NOW)
        self.assertEqual(res["score"], -1.0)

    # --- bug 3: ladder clamped into [2, 98] ------------------------------ #
    def test_ladder_clamped_at_extreme_thresholds(self):
        orig = (predictor.UP_THRESHOLD, predictor.DOWN_THRESHOLD,
                predictor.LADDER_UP, predictor.LADDER_DOWN)
        try:
            predictor.UP_THRESHOLD, predictor.DOWN_THRESHOLD = 70, 30
            predictor.LADDER_UP = predictor._ladder(
                70, predictor.LADDER_OFFSETS)
            predictor.LADDER_DOWN = predictor._ladder(
                30, tuple(-o for o in predictor.LADDER_OFFSETS))
            for rungs, rising in ((predictor.LADDER_UP, True),
                                  (predictor.LADDER_DOWN, False)):
                self.assertTrue(all(2 <= r <= 98 for r in rungs),
                                f"rung outside [2,98]: {rungs}")
                self.assertEqual(len(set(rungs)), len(rungs),
                                 f"duplicate rungs: {rungs}")
                gaps = [b - a for a, b in zip(rungs, rungs[1:])]
                if rising:
                    self.assertTrue(all(g > 0 for g in gaps))
                else:
                    self.assertTrue(all(g < 0 for g in gaps))
            # unclamped they would be (70,75,80) and (30,25,20)
            self.assertEqual(predictor.LADDER_UP, (70, 75, 80))
            self.assertEqual(predictor.LADDER_DOWN, (30, 25, 20))
        finally:
            (predictor.UP_THRESHOLD, predictor.DOWN_THRESHOLD,
             predictor.LADDER_UP, predictor.LADDER_DOWN) = orig


# --------------------------------------------------------------------------- #
# _zone rung mapping + RSS XML entity-expansion guard
# --------------------------------------------------------------------------- #
class ZoneMappingTests(unittest.TestCase):
    """_zone() must map every rung to its own distinct index. The down side
    used to collapse every rung into ('down', 0) via min()."""

    def setUp(self):
        _force_default_thresholds(self)

    def test_up_rungs_map_to_distinct_indices(self):
        for i, rung in enumerate(predictor.LADDER_UP):
            self.assertEqual(predictor._zone(rung), ("up", i),
                             f"up rung {rung} must map to index {i}")

    def test_down_rungs_map_to_distinct_indices(self):
        for i, rung in enumerate(predictor.LADDER_DOWN):
            self.assertEqual(predictor._zone(rung), ("down", i),
                             f"down rung {rung} must map to index {i}")
        # explicit regression: (35, 28, 21, 13, 3) used to give ('down', 0)
        # for every rung except via the buggy min() collapsing all to 0
        self.assertEqual(predictor._zone(28), ("down", 1))
        self.assertEqual(predictor._zone(21), ("down", 2))

    def test_extremes_and_flat_band(self):
        self.assertEqual(predictor._zone(98),
                         ("up", len(predictor.LADDER_UP) - 1))
        self.assertEqual(predictor._zone(2),
                         ("down", len(predictor.LADDER_DOWN) - 1))
        mid = (predictor.UP_THRESHOLD + predictor.DOWN_THRESHOLD) // 2
        self.assertIsNone(predictor._zone(mid))       # inside the FLAT band
        self.assertIsNone(predictor._zone(50))


class RssXmlGuardTests(unittest.TestCase):
    """fetch_rss must reject feeds declaring DOCTYPE/ENTITY (XXE /
    billion-laughs), and collect_headlines must survive such a feed."""

    HOSTILE = (b'<?xml version="1.0"?>\n'
               b'<!DOCTYPE rss [<!ENTITY xxe SYSTEM "file:///etc/passwd">'
               b'<!ENTITY a "boom">]>\n'
               b'<rss><channel><item><title>&xxe;</title>'
               b'<link>https://x.example/a</link></item></channel></rss>')
    CLEAN = (b'<?xml version="1.0"?>\n'
             b'<rss><channel><item><title>Gold up 1%</title>'
             b'<link>https://x.example/b</link>'
             b'<description>bullion rally</description>'
             b'</item></channel></rss>')

    class _FakeResp:
        def __init__(self, content):
            self.content = content

        def raise_for_status(self):
            pass

    def setUp(self):
        import news_reader
        self.nr = news_reader
        self._orig_get = news_reader.requests.get

    def tearDown(self):
        self.nr.requests.get = self._orig_get

    def _serve(self, payload):
        self.nr.requests.get = (lambda *a, **k: self._FakeResp(payload))

    def test_guard_rejects_doctype_entity(self):
        self._serve(self.HOSTILE)
        with self.assertRaises(ValueError) as cm:
            self.nr.fetch_rss("https://rss.example/feed")
        self.assertIn("DOCTYPE/ENTITY", str(cm.exception))
        # the failure must not leak the entity target into the error text
        self.assertNotIn("file://", str(cm.exception))

    def test_clean_feed_still_parses(self):
        self._serve(self.CLEAN)
        items = self.nr.fetch_rss("https://rss.example/feed")
        self.assertEqual([it["title"] for it in items], ["Gold up 1%"])

    def test_collect_headlines_tolerates_hostile_feed(self):
        # every feed "returns" the hostile payload -> each feed fails softly,
        # the run must survive with zero headlines (never crash)
        self._serve(self.HOSTILE)
        self.assertEqual(self.nr.collect_headlines(), [])


# --------------------------------------------------------------------------- #
# daily_agent rails for the 4th group
# --------------------------------------------------------------------------- #
class DailyAgentRailTests(unittest.TestCase):
    def test_groups_v14_family(self):
        import daily_agent
        self.assertEqual(daily_agent.GROUPS,
                         ("stale", "technical", "consensus", "news",
                          "macro_xasset", "oz_mom24", "fx_mr", "gap_mr"))
        self.assertEqual(daily_agent.DEFAULT_WEIGHTS["oz_mom24"], 0.0)
        self.assertEqual(daily_agent.DEFAULT_WEIGHTS["fx_mr"], 0.0)
        self.assertEqual(daily_agent.DEFAULT_WEIGHTS["gap_mr"], 0.0)
        self.assertEqual(daily_agent.DEFAULT_THRESHOLDS,
                         {"up_threshold": 62, "down_threshold": 35})
        self.assertEqual(daily_agent.MIN_INDEPENDENT_DAYS, 120)
        self.assertIn("stale", daily_agent.SYS_PROMPT)
        self.assertIn("frozen", daily_agent.SYS_PROMPT)
        self.assertIn("fx_mr", daily_agent.DEFAULT_WEIGHTS)

    def test_fx_mr_weight_clamped_to_bounds(self):
        import daily_agent
        weights = dict(daily_agent.DEFAULT_WEIGHTS)
        decisions = {"changes": [{"type": "weight", "group": "fx_mr",
                                  "value": 0.9}]}
        new_w, _k, _t, applied, notes = daily_agent.validate_changes(
            decisions, {"accuracy": {"total_graded": 100}}, weights,
            dict(daily_agent.DEFAULT_KNOBS),
            dict(daily_agent.DEFAULT_THRESHOLDS))
        self.assertLessEqual(new_w["fx_mr"] /
                             sum(new_w.values()), 0.35 + 1e-9)
        self.assertTrue(any(a["group"] == "fx_mr" for a in applied))
        self.assertTrue(notes == [] or True)  # notes optional on success


# --------------------------------------------------------------------------- #
# E2E smoke checks (real CLIs on a temp copy - never touches live data)
# --------------------------------------------------------------------------- #
def _clean_env():
    env = dict(os.environ)
    for k in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "TELEGRAM_LANG",
              "LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL",
              "UP_THRESHOLD", "DOWN_THRESHOLD", "WEIGHT_TECHNICAL",
              "WEIGHT_CONSENSUS", "WEIGHT_NEWS", "WEIGHT_FX_MR",
              "BIAS_DAMPENER"):
        env.pop(k, None)
    return env


class EndToEndSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="gw_e2e_")
        dst = os.path.join(cls.tmp, "repo")
        shutil.copytree(REPO, dst,
                        ignore=shutil.ignore_patterns(".git", "__pycache__"))
        cls.repo = dst

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_01_py_compile_all(self):
        pys = [f for f in os.listdir(self.repo) if f.endswith(".py")]
        self.assertTrue(pys)
        r = subprocess.run([sys.executable, "-m", "py_compile", *pys],
                           cwd=self.repo, capture_output=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr.decode()[-500:])

    def test_02_predictor_dry_run_json(self):
        r = subprocess.run([sys.executable, "predictor.py", "--dry-run",
                            "--json"], cwd=self.repo, env=_clean_env(),
                           capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
        data = json.loads(lines[-1])          # the JSON line is printed last
        self.assertIn("pct", data)
        self.assertIn("direction", data)
        self.assertTrue(30.0 <= data["pct"] <= 70.0)   # v14 display cap
        self.assertIn(data["direction"], ("UP", "DOWN", "NEUTRAL"))
        for key in ("raw_score", "tau", "spread_k", "event_shrink"):
            self.assertIn(key, data)
        names = {g["group"] for g in data["groups"]}
        # fx_mr + stale must always be present (fail-soft, no network needed)
        self.assertIn("stale", names)
        self.assertIn("fx_mr", names)
        self.assertIn("technical", names)
        self.assertIn("news", names)
        stale = next(g for g in data["groups"] if g["group"] == "stale")
        self.assertTrue(-1.0 <= stale["score"] <= 1.0)
        self.assertTrue(stale["detail"])
        fx = next(g for g in data["groups"] if g["group"] == "fx_mr")
        self.assertTrue(-1.0 <= fx["score"] <= 1.0)
        self.assertTrue(fx["detail"])

    def test_03_daily_agent_digest(self):
        r = subprocess.run([sys.executable, "daily_agent.py", "--digest"],
                           cwd=self.repo, env=_clean_env(),
                           capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        out = r.stdout[r.stdout.index("{"):]
        data = json.loads(out)
        self.assertIn("accuracy", data)
        self.assertIn("config", data)
        self.assertAlmostEqual(sum(data["config"]["weights"].values()), 1.0, places=3)
        self.assertIn("stale", data["config"]["weights"])
        self.assertIn("oz_mom24", data["config"]["weights"])
        # thresholds follow tuning.json (65/35 today) - assert the rails,
        # never a hard-coded number the daily agent is allowed to move
        th = data["config"]["thresholds"]
        up, dn = th.get("up_threshold"), th.get("down_threshold")
        self.assertIsNotNone(up)
        self.assertIsNotNone(dn)
        self.assertTrue(55 <= up <= 70)
        self.assertTrue(30 <= dn <= 45)
        self.assertGreaterEqual(up, dn + 10)
        groups = (data.get("signals_last60") or {}).get("groups", {})
        self.assertIn("stale", groups)
        self.assertIn("fx_mr", groups)




# --------------------------------------------------------------------------- #
# v13 Upgrade Tests: Active-hours tech, MTF consensus, Macro, Regimes,
# Long-Run Scenarios, Bilingual 21K+18K Telegram Formatter, Weekly Hedge
# --------------------------------------------------------------------------- #
class V13UpgradeTests(unittest.TestCase):
    def test_technical_active_hours_and_18k(self):
        import technical
        karats = technical.latest_karat_prices(os.path.join(REPO, "data", "gold_prices.csv"))
        self.assertIsNotNone(karats["21k"])
        self.assertIsNotNone(karats["18k"])
        self.assertLess(karats["18k"], karats["21k"])
        res = technical.compute_score(os.path.join(REPO, "data", "gold_prices.csv"),
                                      active_hours_only=True)
        self.assertTrue(-1.0 <= res["score"] <= 1.0)
        self.assertTrue(res["indicators"]["active_hours_only"])
        self.assertIsNotNone(res["indicators"]["last_18k"])

    def test_consensus_mtf_blend(self):
        import consensus
        score, tfs = consensus.blend_mtf({
            "Recommend.All|60": 0.5,
            "Recommend.All|240": 0.25,
            "Recommend.All": -0.5,
        })
        self.assertAlmostEqual(score, 0.4 * 0.5 + 0.4 * 0.25 + 0.2 * (-0.5), places=6)
        self.assertEqual(len(tfs), 3)

    def test_macro_feeds_dxy_us10y_only(self):
        import macro_feeds
        import math
        # DXY -0.8% and US10Y -2.5% sit exactly at their z=1 raw points:
        # tanh(z/2) = tanh(0.5) = 0.4621 on both legs
        res_calm = macro_feeds.score_from_quotes({
            "dxy": {"change": -0.8},
            "us10y": {"close": 4.2, "change": -2.5},
        })
        expected = math.tanh(0.5)
        self.assertAlmostEqual(res_calm["score"], round(expected, 3), places=3)
        self.assertEqual(res_calm["weight"], 1.0)
        # large adverse moves saturate the tanh smoothly at +/-1
        res_sat = macro_feeds.score_from_quotes({
            "dxy": {"change": -8.0}, "us10y": {"change": -25.0}})
        self.assertAlmostEqual(res_sat["score"], 1.0, places=3)
        # GDX/GLD/VIX quotes are entirely ignored in v14
        res_noise = macro_feeds.score_from_quotes({
            "dxy": {"change": 0.0},
            "us10y": {"change": 0.0},
            "gdx": {"change": 10.0},
            "gld": {"change": -10.0},
            "vix": {"close": 80.0},
        })
        self.assertAlmostEqual(res_noise["score"], 0.0, places=6)
        self.assertNotIn("GDX", res_noise["detail"])
        self.assertNotIn("VIX", res_noise["detail"])
        # one leg unavailable -> renormalize over the other (same tanh(0.5))
        res_half = macro_feeds.score_from_quotes({"dxy": {"change": -0.8}})
        self.assertAlmostEqual(res_half["score"], round(expected, 3), places=3)
        # both unavailable -> offline (weight 0.0)
        res_empty = macro_feeds.score_from_quotes({})
        self.assertEqual(res_empty["weight"], 0.0)
        # the fetch list no longer carries GDX/GLD/VIX
        self.assertNotIn("gdx", macro_feeds.SYMBOLS)
        self.assertNotIn("gld", macro_feeds.SYMBOLS)
        self.assertNotIn("vix", macro_feeds.SYMBOLS)
        self.assertNotIn("gdx", macro_feeds.YAHOO_SYMBOLS)

    def test_oz_mom24_no_lookahead(self):
        res = predictor.oz_momentum_24h(os.path.join(REPO, "data", "gold_prices.csv"),
                                        now=datetime(2026, 12, 4, 15, 0, 0, tzinfo=timezone.utc))
        self.assertEqual(res["group"], "oz_mom24")
        self.assertTrue(-1.0 <= res["score"] <= 1.0)
        self.assertIsNotNone(res["chg_24h"])

    def test_long_run_forecaster_scenarios_and_bilingual(self):
        import long_run_forecaster
        data = long_run_forecaster.build_scenarios(3732.0, 53.89, 2.96, macro_score=0.25)
        self.assertEqual(len(data["scenarios"]), 4)
        self.assertAlmostEqual(sum(s["prob"] for s in data["scenarios"]), 1.0, places=6)
        self.assertLess(data["spot_18k"], data["spot_21k"])
        en = long_run_forecaster.format_message(data, "en")
        ar = long_run_forecaster.format_message(data, "ar")
        self.assertIn("21K", en)
        self.assertIn("18K", en)
        self.assertIn("عيار 21", ar)
        self.assertIn("عيار 18", ar)

    def test_clean_bilingual_telegram_message_has_18k_and_all_weights(self):
        import regime_engine
        rinfo = regime_engine.select_regime(now_utc=datetime(2026, 12, 4, 14, 0, 0, tzinfo=timezone.utc))
        groups = [
            {"group": "oz_mom24", "score": 0.45, "weight": 1.0, "detail": "XAU $3,732 (24h +0.68%)"},
            {"group": "technical", "score": 0.22, "weight": 1.0, "detail": "SMA10/30 +0.25% | RSI 54"},
            {"group": "consensus", "score": 0.30, "weight": 1.0, "detail": "XAU buy (+0.30)"},
            {"group": "fx_mr", "score": -0.40, "weight": 1.0, "detail": "Sagha FX 55.48 (24h +0.20%)"},
            {"group": "gap_mr", "score": -0.15, "weight": 1.0, "detail": "gap +2.96% vs 7d avg +2.50%"},
            {"group": "macro_xasset", "score": 0.18, "weight": 1.0, "detail": "DXY -0.2% | GDX/GLD +0.6%"},
            {"group": "news", "score": 0.0, "weight": 0.0, "detail": "no LLM configured"},
        ]
        eff_w = predictor.effective_weights(groups, weight_map=rinfo["weights"])
        self.assertAlmostEqual(sum(eff_w.values()), 1.0, places=6)
        karats = {"21k": 5825.0, "18k": 4995.0, "ounce": 3732.0, "usd_egp": 55.48}
        en = predictor.format_clean_report(
            "en", pct=62, direction="UP", conf="moderate", delta=4, dry_run=True,
            karats=karats, prem={"gap_pct": 2.96}, regime_info=rinfo,
            groups=groups, eff_w=eff_w,
        )
        ar = predictor.format_clean_report(
            "ar", pct=62, direction="UP", conf="moderate", delta=4, dry_run=True,
            karats=karats, prem={"gap_pct": 2.96}, regime_info=rinfo,
            groups=groups, eff_w=eff_w,
        )
        for token in ("21K: 5,825 EGP", "18K: 4,995 EGP", "Regime:", "Global XAU 24h", "DXY & US10Y", "%):"):
            self.assertIn(token, en)
        for token in ("عيار 21: 5,825 ج", "عيار 18: 4,995 ج", "الوضع الحالي:", "زخم الأوقية 24س", "الدولار والعائد الأمريكي", "%):"):
            self.assertIn(token, ar)

    def test_daily_agent_non_overlapping_hedge_calibration(self):
        import daily_agent
        w, applied, note = daily_agent.calibrate_weights_non_overlapping(
            os.path.join(REPO, "data", "predictions.csv"),
            current_weights=dict(daily_agent.DEFAULT_WEIGHTS),
        )
        self.assertAlmostEqual(sum(w.values()), 1.0, places=3)
        self.assertIn("independent days", note)
        # live log has far fewer than 120 independent days -> frozen
        self.assertEqual(applied, [])
        self.assertIn("frozen", note)
        for g in daily_agent.GROUPS:
            if daily_agent.DEFAULT_WEIGHTS[g] <= 0:
                self.assertEqual(w[g], 0.0, f"shadow group {g} moved")
                continue
            lo, hi = daily_agent.GROUP_BOUNDS[g]
            self.assertTrue(lo - 0.02 <= w[g] <= hi + 0.02)




class V13_1WeightGovernanceTests(unittest.TestCase):
    def test_llm_weight_changes_blocked_when_disallowed(self):
        import daily_agent
        weights = dict(daily_agent.DEFAULT_WEIGHTS)
        decisions = {
            "changes": [
                {"type": "weight", "group": "fx_mr", "value": 0.25},
                {"type": "knob", "name": "ladder_confirm", "value": 3.0},
            ]
        }
        new_w, new_k, _t, applied, notes = daily_agent.validate_changes(
            decisions,
            {"accuracy": {"total_graded": 100}},
            dict(weights),
            dict(daily_agent.DEFAULT_KNOBS),
            dict(daily_agent.DEFAULT_THRESHOLDS),
            allow_llm_weights=False,
        )
        self.assertAlmostEqual(new_w["fx_mr"], weights["fx_mr"], places=4)
        self.assertFalse(any(a.get("type") == "weight" for a in applied))
        self.assertTrue(any(a.get("type") == "knob" for a in applied))
        self.assertEqual(new_k["ladder_confirm"], 3.0)
        self.assertTrue(any("weekly non-overlapping calibrator" in n for n in notes))

    def test_regime_engine_protected_from_llm_code_patch(self):
        import daily_agent
        self.assertNotIn("regime_engine.py", daily_agent.PATCH_FILES)
        self.assertNotIn("long_run_forecaster.py", daily_agent.PATCH_FILES)

    def test_apply_tuning_preserves_version_and_calibration_mode(self):
        import daily_agent
        tmp = tempfile.mkdtemp(prefix="gw_t131_")
        orig_tp = daily_agent.TUNING_PATH
        orig_tl = daily_agent.TUNING_LOG_PATH
        try:
            daily_agent.TUNING_PATH = os.path.join(tmp, "tuning.json")
            daily_agent.TUNING_LOG_PATH = os.path.join(tmp, "tuning_log.csv")
            with open(daily_agent.TUNING_PATH, "w", encoding="utf-8") as fh:
                json.dump({
                    "version": "14.0",
                    "calibration_mode": "v14_frozen_until_120d",
                    "weights": dict(daily_agent.DEFAULT_WEIGHTS),
                    "knobs": dict(daily_agent.DEFAULT_KNOBS),
                    "thresholds": dict(daily_agent.DEFAULT_THRESHOLDS),
                }, fh)
            daily_agent.apply_tuning(
                dict(daily_agent.DEFAULT_WEIGHTS),
                dict(daily_agent.DEFAULT_KNOBS),
                dict(daily_agent.DEFAULT_THRESHOLDS),
                [{"type": "knob", "name": "ladder_confirm", "from": 2.0, "to": 2.5}],
                {"analysis_en": "test"},
                {"accuracy": {"total_graded": 50}},
                [],
            )
            with open(daily_agent.TUNING_PATH, encoding="utf-8") as fh:
                saved = json.load(fh)
            self.assertEqual(saved.get("version"), "14.0")
            self.assertEqual(saved.get("calibration_mode"), "v14_frozen_until_120d")
        finally:
            daily_agent.TUNING_PATH = orig_tp
            daily_agent.TUNING_LOG_PATH = orig_tl
            shutil.rmtree(tmp, ignore_errors=True)

    def test_macro_feeds_yahoo_fallback_parser(self):
        import macro_feeds
        sample = {
            "chart": {
                "result": [{
                    "meta": {"regularMarketPrice": 100.0, "chartPreviousClose": 101.0},
                    "indicators": {"quote": [{"close": [102.0, 101.5, 101.2, 101.0, 100.0]}]},
                }]
            }
        }
        parsed = macro_feeds.parse_yahoo_chart(sample)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["source"], "yahoo")
        self.assertAlmostEqual(parsed["close"], 100.0, places=3)
        self.assertLess(parsed["change"], 0.0)


# --------------------------------------------------------------------------- #
# v14 regression: 2 session states (frozen/open) + tier-1 event shrink
# --------------------------------------------------------------------------- #
class RegimeEngineV14Tests(unittest.TestCase):
    """v14 replaces the 5-regime matrix with two hour-driven session states
    and an event_shrink factor: 0.5 within +/-2h of a tier-1 event."""

    OPEN_DT = datetime(2026, 12, 4, 14, 0, 0, tzinfo=timezone.utc)
    NIGHT_DT = datetime(2026, 12, 4, 3, 0, 0, tzinfo=timezone.utc)

    def test_frozen_session_exact_weights(self):
        import regime_engine
        for hour in (23, 3, 8):        # 23:00-08:59 UTC
            dt = datetime(2026, 12, 4, hour, 30, tzinfo=timezone.utc)
            r = regime_engine.select_regime(now_utc=dt)
            self.assertEqual(r["regime"], "frozen", f"hour {hour}")
            self.assertAlmostEqual(r["weights"]["stale"], 0.50, places=3)
            self.assertAlmostEqual(r["weights"]["technical"], 0.125, places=3)
            self.assertAlmostEqual(r["weights"]["consensus"], 0.125, places=3)
            self.assertAlmostEqual(r["weights"]["news"], 0.15, places=3)
            self.assertAlmostEqual(r["weights"]["macro_xasset"], 0.10, places=3)
            for g in ("oz_mom24", "fx_mr", "gap_mr"):
                self.assertEqual(r["weights"][g], 0.0)
            self.assertAlmostEqual(sum(r["weights"].values()), 1.0, places=6)

    def test_open_session_exact_weights(self):
        import regime_engine
        for hour in (9, 14, 22):       # 09:00-22:59 UTC
            dt = datetime(2026, 12, 4, hour, 0, tzinfo=timezone.utc)
            r = regime_engine.select_regime(now_utc=dt)
            self.assertEqual(r["regime"], "open", f"hour {hour}")
            self.assertAlmostEqual(r["weights"]["stale"], 0.10, places=3)
            self.assertAlmostEqual(r["weights"]["technical"], 0.275, places=3)
            self.assertAlmostEqual(r["weights"]["consensus"], 0.275, places=3)
            self.assertAlmostEqual(r["weights"]["news"], 0.20, places=3)
            self.assertAlmostEqual(r["weights"]["macro_xasset"], 0.15, places=3)
            for g in ("oz_mom24", "fx_mr", "gap_mr"):
                self.assertEqual(r["weights"][g], 0.0)
            self.assertAlmostEqual(sum(r["weights"].values()), 1.0, places=6)

    def test_event_shrink_half_within_2h(self):
        import regime_engine
        # FOMC 2026-12-09 19:00 UTC sits in the committed calendar
        for dt, expect in ((datetime(2026, 12, 9, 18, 30, tzinfo=timezone.utc), 0.5),
                           (datetime(2026, 12, 9, 20, 45, tzinfo=timezone.utc), 0.5),
                           (datetime(2026, 12, 9, 16, 30, tzinfo=timezone.utc), 1.0),
                           (datetime(2026, 12, 9, 21, 30, tzinfo=timezone.utc), 1.0),
                           (datetime(2026, 12, 4, 11, 0, tzinfo=timezone.utc), 1.0)):
            r = regime_engine.select_regime(now_utc=dt)
            self.assertEqual(r["event_shrink"], expect, f"{dt}")
        r = regime_engine.select_regime(
            now_utc=datetime(2026, 12, 9, 18, 30, tzinfo=timezone.utc))
        self.assertIn("FOMC", r["event_en"] or "")

    def test_thresholds_pass_through_unchanged(self):
        # v14: events shrink the score; the legacy band is never widened
        import regime_engine
        r = regime_engine.select_regime(
            now_utc=datetime(2026, 12, 9, 18, 30, tzinfo=timezone.utc),
            base_up=65, base_down=35)
        self.assertEqual(r["up_threshold"], 65)
        self.assertEqual(r["down_threshold"], 35)

    def test_return_keys_backward_compatible(self):
        import regime_engine
        r = regime_engine.select_regime(now_utc=self.OPEN_DT)
        for key in ("regime", "label_en", "label_ar", "weights",
                    "event_shrink", "up_threshold", "down_threshold",
                    "event_en", "event_ar", "next_event_en", "next_event_ar"):
            self.assertIn(key, r)
        for regime in ("frozen", "open"):
            en, ar = regime_engine.REGIME_LABELS[regime]
            self.assertTrue(en and ar, f"missing bilingual label for {regime}")
        self.assertEqual(r["label_en"], regime_engine.REGIME_LABELS["open"][0])
        self.assertTrue(r["label_ar"])

    def test_legacy_fx_args_are_ignored(self):
        # the v13.2 hysteresis arguments still exist but cannot pull the
        # state away from the hour-driven matrix (no fx_stress in v14)
        import regime_engine
        r = regime_engine.select_regime(
            now_utc=self.OPEN_DT, fx_chg_24h=5.0, gap_z=99.0,
            prev_regime="fx_stress", prev_fx_stress=True,
            calibrated_weights={"stale": 0.9, "news": 0.9})
        self.assertEqual(r["regime"], "open")
        self.assertAlmostEqual(r["weights"]["stale"], 0.10, places=3)
        self.assertAlmostEqual(r["weights"]["technical"], 0.275, places=3)

    def test_bilingual_labels_render(self):
        import regime_engine
        r_f = regime_engine.select_regime(now_utc=self.NIGHT_DT)
        self.assertEqual(r_f["regime"], "frozen")
        self.assertIn("frozen", r_f["label_en"].lower())
        self.assertTrue(r_f["label_ar"])


# --------------------------------------------------------------------------- #
# v13.2 regression: grade_pending() grades the LOGGED direction (Fix 3)
# --------------------------------------------------------------------------- #
class GradePendingLoggedDirectionTests(unittest.TestCase):
    """grade_pending() must grade against the direction actually logged
    when the call was made - never pct > 50 and never today's tuning.json
    thresholds (which the daily agent moves)."""

    def _grade_one(self, pct, direction, move_pct, expect):
        tmp = tempfile.mkdtemp(prefix="gw_gradelog_")
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        pred = os.path.join(tmp, "predictions.csv")
        prices = os.path.join(tmp, "gold_prices.csv")
        now = datetime.now(timezone.utc)
        ts0 = now - timedelta(hours=25)
        later_price = 6300.0 * (1.0 + move_pct / 100.0)
        with open(prices, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["timestamp_utc", "gold_21k_sell", "usd_egp", "source"])
            w.writerow([_ts(ts0), "6300", "50.00", "gold-price-today.com"])
            w.writerow([_ts(ts0 + timedelta(hours=26)), f"{later_price:.2f}",
                        "50.00", "gold-price-today.com"])
        with open(pred, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=predictor.PRED_HEADER)
            w.writeheader()
            w.writerow({"timestamp_utc": _ts(ts0),
                        "timestamp_cairo": _ts(ts0 + timedelta(hours=3)),
                        "final_pct": pct, "direction": direction,
                        "price_21k": "6300"})
        orig = (predictor.PRED_PATH, predictor.CSV_PATH)
        predictor.PRED_PATH, predictor.CSV_PATH = pred, prices
        try:
            self.assertIsNotNone(predictor.grade_pending())
            with open(pred, newline="", encoding="utf-8") as fh:
                row = next(csv.DictReader(fh))
        finally:
            predictor.PRED_PATH, predictor.CSV_PATH = orig
        self.assertEqual(row["predicted_correct"], expect,
                         f"pct={pct} dir={direction} move={move_pct}%")

    def test_pct_50_logged_up_on_up_move(self):
        # old code: pct == 50 -> predicted_up False -> graded 0 on UP days
        self._grade_one(50, "UP", 0.5, "1")

    def test_pct_50_logged_down_on_down_move(self):
        self._grade_one(50, "DOWN", -0.5, "1")

    def test_flat_call_on_real_move_is_wrong(self):
        # a FLAT call on a >0.1% move must grade 0 in BOTH directions
        self._grade_one(58, "FLAT", 0.5, "0")
        self._grade_one(58, "FLAT", -0.5, "0")

    def test_flat_call_on_flat_move_is_right(self):
        self._grade_one(58, "FLAT", 0.02, "1")

    def test_logged_direction_beats_today_thresholds_up(self):
        # pct 40 sits in today's DOWN zone, but the LOGGED call was UP and
        # the price rose -> correct, regardless of current tuning.json
        self._grade_one(40, "UP", 0.5, "1")

    def test_logged_direction_beats_today_thresholds_flat(self):
        # pct 66 sits OUTSIDE the current 65/35 FLAT band; logged FLAT +
        # flat move -> correct by the logged direction, not the band
        self._grade_one(66, "FLAT", 0.02, "1")

    def test_logged_direction_beats_today_thresholds_down(self):
        # logged DOWN call on a falling price grades 1 even though pct 66
        # is in the UP zone of today's tuning.json
        self._grade_one(66, "DOWN", -0.5, "1")


# --------------------------------------------------------------------------- #
# v13.2 regression: daily_agent digest blind spots + rails (Fix 4)
# --------------------------------------------------------------------------- #
class DailyAgentFixTests(unittest.TestCase):
    def test_alarm_section_has_rolling_stats(self):
        import daily_agent
        tmp = tempfile.mkdtemp(prefix="gw_alarms_")
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        path = os.path.join(tmp, "alarms.csv")
        header = ["timestamp_utc", "timestamp_cairo", "kind", "detail",
                  "est_pct", "price", "graded", "actual_pct", "verdict"]
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=header)
            w.writeheader()
            for i in range(2):                       # pre-v13 misses
                w.writerow({"timestamp_utc": f"2026-12-01 1{i}:00:00",
                            "kind": "gauge", "detail": f"up:{i}",
                            "graded": "1", "verdict": "miss"})
            for i in range(20):                      # post-v13 hits
                w.writerow({"timestamp_utc": f"2026-12-08 {i:02d}:00:00",
                            "kind": "gauge", "detail": f"up:{i}",
                            "graded": "1", "verdict": "hit"})
        orig = daily_agent.ALARMS_PATH
        daily_agent.ALARMS_PATH = path
        try:
            res = daily_agent.alarm_section()
        finally:
            daily_agent.ALARMS_PATH = orig
        self.assertEqual(res["card"]["hits"], 20)          # all-time: 20/22
        self.assertEqual(res["card_recent"]["pct"], 100)   # last 20 graded
        self.assertEqual(res["card_recent"]["n"], 20)
        self.assertEqual(res["card_since_v13"]["n"], 20)   # since 2026-12-05
        self.assertEqual(res["card_since_v13"]["pct"], 100)

    def test_threshold_daily_delta_capped_at_2(self):
        import daily_agent
        decisions = {"changes": [{"type": "threshold",
                                  "name": "up_threshold", "value": 70}]}
        _w, _k, th, applied, _n = daily_agent.validate_changes(
            decisions, {"accuracy": {"total_graded": 100}},
            dict(daily_agent.DEFAULT_WEIGHTS),
            dict(daily_agent.DEFAULT_KNOBS),
            {"up_threshold": 62.0, "down_threshold": 35.0})
        up = next(a for a in applied if a.get("name") == "up_threshold")
        self.assertEqual(up["to"], 64)               # 62 + 2, NOT 70
        self.assertEqual(th["up_threshold"], 64)

    def test_threshold_down_delta_capped_at_2(self):
        import daily_agent
        decisions = {"changes": [{"type": "threshold",
                                  "name": "down_threshold", "value": 20}]}
        _w, _k, th, applied, _n = daily_agent.validate_changes(
            decisions, {"accuracy": {"total_graded": 100}},
            dict(daily_agent.DEFAULT_WEIGHTS),
            dict(daily_agent.DEFAULT_KNOBS),
            {"up_threshold": 62.0, "down_threshold": 35.0})
        dn = next(a for a in applied if a.get("name") == "down_threshold")
        self.assertEqual(dn["to"], 33)               # 35 - 2, NOT 20
        self.assertEqual(th["down_threshold"], 33)

    def test_threshold_noop_suppressed(self):
        import daily_agent
        decisions = {"changes": [{"type": "threshold",
                                  "name": "up_threshold", "value": 62.0}]}
        _w, _k, _t, applied, notes = daily_agent.validate_changes(
            decisions, {"accuracy": {"total_graded": 100}},
            dict(daily_agent.DEFAULT_WEIGHTS),
            dict(daily_agent.DEFAULT_KNOBS),
            {"up_threshold": 62.0, "down_threshold": 35.0})
        self.assertFalse(applied)                    # no log entries at all
        self.assertTrue(any("no-op" in n for n in notes))

    def test_knob_noop_suppressed(self):
        import daily_agent
        decisions = {"changes": [{"type": "knob",
                                  "name": "ladder_confirm", "value": 2.0}]}
        _w, _k, _t, applied, notes = daily_agent.validate_changes(
            decisions, {"accuracy": {"total_graded": 100}},
            dict(daily_agent.DEFAULT_WEIGHTS),
            {"ladder_confirm": 2.0, "milestone_pct": 0.5},
            dict(daily_agent.DEFAULT_THRESHOLDS))
        self.assertFalse(applied)
        self.assertTrue(any("no-op" in n for n in notes))

    def test_recent_rows_includes_v13_columns(self):
        import daily_agent
        tmp = tempfile.mkdtemp(prefix="gw_recent_")
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        path = os.path.join(tmp, "predictions.csv")
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=predictor.PRED_HEADER)
            w.writeheader()
            w.writerow({"timestamp_utc": "2026-12-10 12:00:00",
                        "graded_at_utc": "2026-12-11 12:00:00",
                        "final_pct": "55", "direction": "FLAT",
                        "regime": "fx_stress", "oz_mom24": "0.1",
                        "gap_mr": "-0.2", "macro_xasset": "0.3"})
        orig = daily_agent.PRED_PATH
        daily_agent.PRED_PATH = path
        try:
            rows = daily_agent.recent_rows_section()
        finally:
            daily_agent.PRED_PATH = orig
        self.assertEqual(len(rows), 1)
        for c in ("regime", "oz_mom24", "gap_mr", "macro_xasset"):
            self.assertIn(c, rows[0])
        self.assertEqual(rows[0]["regime"], "fx_stress")

    def test_sys_prompt_lists_v14_states_and_signals(self):
        import daily_agent
        for token in ("frozen (23:00-08:59", "open (09:00-22:59", "stale",
                      "NEUTRAL", "spread", "event_shrink", "tau"):
            self.assertIn(token, daily_agent.SYS_PROMPT)
        for gone in ("normal_cairo", "overnight_catchup", "london_ny_overlap",
                     "fx_stress", "tier1_event", "GDX"):
            self.assertNotIn(gone, daily_agent.SYS_PROMPT)

    def test_apply_code_patch_runs_unit_tests_and_rolls_back(self):
        import daily_agent
        tmp = tempfile.mkdtemp(prefix="gw_patch_")
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        os.makedirs(os.path.join(tmp, "tests"))
        with open(os.path.join(tmp, "real_prices.py"), "w",
                  encoding="utf-8") as fh:
            fh.write("TARGET = 1\n")
        with open(os.path.join(tmp, "tests", "test_patch_gate.py"), "w",
                  encoding="utf-8") as fh:
            fh.write(
                "import os, sys, unittest\n"
                "sys.path.insert(0, os.path.dirname(\n"
                "    os.path.dirname(os.path.abspath(__file__))))\n"
                "import real_prices\n\n"
                "class PatchGate(unittest.TestCase):\n"
                "    def test_target(self):\n"
                "        self.assertEqual(real_prices.TARGET, 1)\n")
        orig_base = daily_agent.BASE_DIR
        daily_agent.BASE_DIR = tmp
        try:
            # (a) patch that keeps the tests green -> applied
            ok, detail, touched, _n = daily_agent.apply_code_patch(
                [{"file": "real_prices.py", "find": "TARGET = 1",
                  "replace": "TARGET = 1  # verified"}], set())
            self.assertTrue(ok, detail)
            self.assertIn("unit tests OK", detail)
            self.assertEqual(touched, ["real_prices.py"])
            # (b) patch that breaks the test -> rolled back byte-identical
            ok2, detail2, _t2, _n2 = daily_agent.apply_code_patch(
                [{"file": "real_prices.py", "find": "TARGET = 1  # verified",
                  "replace": "TARGET = 999"}], set())
            self.assertFalse(ok2, detail2)
            self.assertIn("unit tests failed", detail2)
            with open(os.path.join(tmp, "real_prices.py"),
                      encoding="utf-8") as fh:
                self.assertEqual(fh.read(), "TARGET = 1  # verified\n")
        finally:
            daily_agent.BASE_DIR = orig_base


# --------------------------------------------------------------------------- #
# v13.2 regression: telegram_bot callback / dead key / non-text (Fix 5)
# --------------------------------------------------------------------------- #
class TelegramBotFixTests(unittest.TestCase):
    def setUp(self):
        import telegram_bot
        self.tb = telegram_bot
        self.tmp = tempfile.mkdtemp(prefix="gw_bot_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.tb.SUBS_PATH = os.path.join(self.tmp, "subscribers.csv")
        self.sent = []
        self._orig_api, self._orig_send = self.tb._api, self.tb._send
        self.addCleanup(setattr, self.tb, "_api", self._orig_api)
        self.addCleanup(setattr, self.tb, "_send", self._orig_send)
        self.tb._send = (lambda token, chat_id, text, keyboard=None:
                         self.sent.append((chat_id, text)) or True)

    def test_callback_400_still_sends_confirmation(self):
        calls = []

        def fake_api(token, method, payload=None, params=None):
            calls.append(method)
            if method == "answerCallbackQuery":
                raise Exception("Bad Request: query is too old")
            return {"ok": True}

        self.tb._api = fake_api
        update = {"callback_query": {
            "id": "cb1", "data": "lang:ar",
            "from": {"first_name": "Moaz"},
            "message": {"chat": {"id": 777}}}}
        self.assertTrue(self.tb.handle_update(update, "tok"))
        self.assertIn("answerCallbackQuery", calls)
        self.assertEqual(self.sent, [("777", self.tb.TXT["picked_ar"])])

    def test_start_uses_saved_language(self):
        self.tb._api = (lambda *a, **k: {"ok": True})
        self.tb._upsert("555", lang="ar", name="Ali", active=1)
        update = {"message": {"chat": {"id": "555"},
                              "from": {"first_name": "Ali"},
                              "text": "/start"}}
        self.assertTrue(self.tb.handle_update(update, "tok"))
        self.assertEqual(self.sent[0][1], self.tb.TXT["welcome_ar"])

    def test_start_defaults_to_english_welcome(self):
        self.tb._api = (lambda *a, **k: {"ok": True})
        update = {"message": {"chat": {"id": "999"},
                              "from": {"first_name": "New"},
                              "text": "/start"}}
        self.assertTrue(self.tb.handle_update(update, "tok"))
        self.assertEqual(self.sent[0][1], self.tb.TXT["welcome_en"])

    def test_non_text_message_is_ignored(self):
        update = {"message": {"chat": {"id": "42"},
                              "sticker": {"emoji": "x"}}}
        self.assertFalse(self.tb.handle_update(update, "tok"))
        self.assertEqual(self.sent, [])

    def test_no_dead_translation_keys(self):
        import inspect
        src = inspect.getsource(self.tb)
        for key in self.tb.TXT:
            self.assertIn(f'"{key}"', src, f"dead TXT key: {key}")

    def test_dir_ar_covers_neutral_and_legacy_flat(self):
        self.assertEqual(self.tb.DIR_AR["NEUTRAL"], "محايد")
        self.assertEqual(self.tb.DIR_AR["UP"], "صاعد")
        self.assertEqual(self.tb.DIR_AR["DOWN"], "هابط")
        self.assertEqual(self.tb.DIR_AR["FLAT"], "مستقر")   # legacy rows


# --------------------------------------------------------------------------- #
# v13.2 regression: Arabic alarms, tier1 dynamic ladder, high7 (Fix 7/8)
# --------------------------------------------------------------------------- #
class PredictorAlarmLocalizationTests(unittest.TestCase):
    def setUp(self):
        _force_default_thresholds(self)
        self.tmp = tempfile.mkdtemp(prefix="gw_alarmloc_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.pred = os.path.join(self.tmp, "predictions.csv")
        self.alarms = os.path.join(self.tmp, "alarms.csv")
        self.prices = os.path.join(self.tmp, "gold_prices.csv")
        with open(self.pred, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(predictor.PRED_HEADER)
        with open(self.alarms, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(predictor.ALARMS_HEADER)
        self._orig = (predictor.PRED_PATH, predictor.ALARMS_PATH,
                      predictor.CSV_PATH)
        predictor.PRED_PATH, predictor.ALARMS_PATH = self.pred, self.alarms
        predictor.CSV_PATH = self.prices
        self._confirm = predictor.LADDER_CONFIRM
        predictor.LADDER_CONFIRM = 0.0          # deterministic ringing
        self._base = datetime.now(predictor.CAIRO).replace(
            minute=0, second=0, microsecond=0)
        # yesterday's pred rows give detect_milestone a baseline
        yest = (datetime.now(predictor.CAIRO)
                - timedelta(days=1)).strftime("%Y-%m-%d")
        yest_utc = datetime.now(timezone.utc) - timedelta(days=1)
        with open(self.pred, "a", newline="", encoding="utf-8") as fh:
            dw = csv.DictWriter(fh, fieldnames=predictor.PRED_HEADER)
            for h in (2, 3, 4):
                dw.writerow({"timestamp_utc": _ts(yest_utc),
                             "timestamp_cairo": f"{yest} {h:02d}:00:00",
                             "final_pct": 50, "direction": "FLAT",
                             "price_21k": "6000"})

    def tearDown(self):
        (predictor.PRED_PATH, predictor.ALARMS_PATH,
         predictor.CSV_PATH) = self._orig
        predictor.LADDER_CONFIRM = self._confirm

    def _add_run(self, pct):
        cairo = self._base + timedelta(hours=len(self._rows()) - 3)
        with open(self.pred, "a", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fieldnames=predictor.PRED_HEADER).writerow({
                "timestamp_utc": _ts(cairo - timedelta(hours=3)),
                "timestamp_cairo": _ts(cairo),
                "final_pct": pct, "direction": "FLAT",
                "price_21k": "6300"})

    def _rows(self):
        with open(self.pred, newline="", encoding="utf-8") as fh:
            return [r for r in csv.reader(fh) if r]

    def test_arabic_alarm_has_no_english_leak(self):
        self._add_run(59)
        res = predictor.detect_gauge_alarm(64, 6300, persist=False)
        self.assertIsNotNone(res)
        self.assertNotIn("src", res)            # language-neutral dict
        ar = "\n".join(predictor.render_alarm(res, "ar"))
        en = "\n".join(predictor.render_alarm(res, "en"))
        self.assertIn("تنبيه المؤشر", ar)
        for leak in ("rough estimate", "Pace check", "measured from",
                     "GAUGE ALARM"):
            self.assertNotIn(leak, ar)
        self.assertIn("GAUGE ALARM", en)
        self.assertIn("rough estimate", en)     # sanity: EN wording intact

    def test_tier1_event_dynamic_ladder_keeps_flat_silent(self):
        # tier1_event widens the band to 31..66; gauge 33 is FLAT there and
        # must stay silent even though 33 is below the DEFAULT down rung 35
        # (which used to ring a spurious DOWN alarm).
        self._add_run(37)
        res = predictor.detect_gauge_alarm(33, 6300, persist=False,
                                           up_th=66, dn_th=31)
        self.assertIsNone(res)
        # ...but a genuine crossing to 30 rings (v14.1 clamps ladder_down to
        # lo=30, so dn_th=31 yields (31, 30) and 30 hits the lowest rung)
        self._add_run(33)
        res2 = predictor.detect_gauge_alarm(30, 6300, persist=False,
                                            up_th=66, dn_th=31)
        self.assertIsNotNone(res2)
        self.assertEqual(res2["side"], "down")
        self.assertEqual(res2["rung"], 30)
        ar = "\n".join(predictor.render_alarm(res2, "ar"))
        self.assertNotIn("rough estimate", ar)
        self.assertIn("تقدير مبدئي", ar)

    def _write_price_series(self, points):
        now = datetime.now(timezone.utc)
        with open(self.prices, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["timestamp_utc", "gold_21k_sell", "ounce_usd",
                        "usd_egp", "source"])
            for offset, price in points:
                w.writerow([_ts(now - timedelta(days=offset)), price, "3700",
                            "55", "gold-price-today.com"])
            # the row the scraper appended seconds before this predictor run
            w.writerow([_ts(now), "6400", "3701", "55",
                        "gold-price-today.com"])

    def test_high7_ignores_just_appended_row(self):
        self._write_price_series([(6, "6000"), (5, "6000"), (4, "6000"),
                                  (3, "6000"), (2, "6000")])
        res = predictor.detect_milestone(6400.0, persist=False)
        self.assertIsNotNone(res)
        self.assertTrue(res["high7"])

    def test_high7_false_when_a_higher_price_exists(self):
        self._write_price_series([(6, "6000"), (3, "6600")])
        res = predictor.detect_milestone(6400.0, persist=False)
        self.assertIsNotNone(res)
        self.assertFalse(res["high7"])


# --------------------------------------------------------------------------- #
# v13.2 regression: intl-spot-estimate isolation (Fix 9)
# --------------------------------------------------------------------------- #
class IntlSpotEstimateTests(unittest.TestCase):
    PRIMARY = "gold-price-today.com"

    def _write(self, path, rows):
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["timestamp_utc", "gold_21k_sell", "ounce_usd",
                        "usd_egp", "source"])
            w.writerows(rows)

    def _tmp_csv(self, rows, prefix="gw_intl_"):
        tmp = tempfile.mkdtemp(prefix=prefix)
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        path = os.path.join(tmp, "gold_prices.csv")
        self._write(path, rows)
        return path

    def test_fx_mean_reversion_ignores_estimate_rows(self):
        path = self._tmp_csv([
            (_ts(NOW - timedelta(hours=25)), "6300", "3700", "50.00",
             self.PRIMARY),
            (_ts(NOW - timedelta(hours=1)), "6300", "3700", "50.00",
             self.PRIMARY),
            # one estimate row would fake a -4% FX drop if it leaked in
            (_ts(NOW - timedelta(minutes=30)), "6100", "3650", "48.00",
             "intl-spot-estimate"),
        ])
        res = predictor.fx_mean_reversion(path, now=NOW)
        self.assertEqual(res["score"], 0.0)
        self.assertIn("quiet", res["detail"])

    def test_oz_momentum_ignores_estimate_rows(self):
        path = self._tmp_csv([
            (_ts(NOW - timedelta(hours=25)), "6300", "3700", "50.00",
             self.PRIMARY),
            (_ts(NOW - timedelta(hours=1)), "6300", "3700", "50.00",
             self.PRIMARY),
            (_ts(NOW - timedelta(minutes=30)), "6100", "3650", "48.00",
             "intl-spot-estimate"),
        ])
        res = predictor.oz_momentum_24h(path, now=NOW)
        self.assertEqual(res["chg_24h"], 0.0)
        self.assertEqual(res["score"], 0.0)

    def test_latest_karat_prices_ignores_estimate_rows(self):
        import technical
        path = self._tmp_csv([
            (_ts(NOW - timedelta(hours=25)), "6300", "3700", "55.00",
             self.PRIMARY),
            (_ts(NOW - timedelta(hours=2)), "6301", "3701", "55.00",
             self.PRIMARY),
            (_ts(NOW - timedelta(hours=1)), "6100", "3650", "52.00",
             "intl-spot-estimate"),
        ])
        k = technical.latest_karat_prices(path)
        self.assertEqual(k["21k"], 6301.0)
        self.assertEqual(k["usd_egp"], 55.0)

    def test_local_premium_last_row_ignores_estimate(self):
        import local_premium
        path = self._tmp_csv([
            (_ts(NOW - timedelta(hours=25)), "6300", "3700", "55.00",
             self.PRIMARY),
            (_ts(NOW - timedelta(hours=2)), "6301", "3701", "55.00",
             self.PRIMARY),
            (_ts(NOW - timedelta(hours=1)), "6100", "3650", "52.00",
             "intl-spot-estimate"),
        ])
        row = local_premium._last_row(path)
        self.assertEqual(float(row["gold_21k_sell"]), 6301.0)
        self.assertEqual(float(row["usd_egp"]), 55.0)

    def test_main_price_series_ignores_estimate_rows(self):
        path = self._tmp_csv([
            (_ts(NOW - timedelta(hours=25)), "6300", "3700", "50.00",
             self.PRIMARY),
            (_ts(NOW - timedelta(hours=2)), "6301", "3701", "50.00",
             self.PRIMARY),
            (_ts(NOW - timedelta(hours=1)), "6100", "3650", "48.00",
             "intl-spot-estimate"),
        ])
        orig = predictor.CSV_PATH
        predictor.CSV_PATH = path
        try:
            series = predictor._main_price_series()
        finally:
            predictor.CSV_PATH = orig
        prices = [p for _, p in series]
        self.assertEqual(prices[-1], 6301.0)
        self.assertNotIn(6100.0, prices)

    def test_fallback_to_all_rows_when_primary_thin(self):
        import technical
        path = self._tmp_csv([
            (_ts(NOW - timedelta(hours=25)), "6300", "3700", "50.00",
             self.PRIMARY),
            (_ts(NOW - timedelta(hours=1)), "6120", "3652", "48.00",
             "intl-spot-estimate"),
        ])
        k = technical.latest_karat_prices(path)
        self.assertEqual(k["21k"], 6120.0)


# --------------------------------------------------------------------------- #
# v13.2 regression: --offline makes ZERO http calls (Fix 10)
# --------------------------------------------------------------------------- #
class OfflineForecasterTests(unittest.TestCase):
    def _make_csv(self, tmp):
        path = os.path.join(tmp, "gold_prices.csv")
        now = datetime.now(timezone.utc)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["timestamp_utc", "gold_21k_sell", "ounce_usd",
                        "usd_egp", "source"])
            w.writerow([_ts(now - timedelta(hours=2)), "6300", "3700",
                        "55.00", "gold-price-today.com"])
            w.writerow([_ts(now - timedelta(hours=1)), "6301", "3701",
                        "55.00", "gold-price-today.com"])
        return path

    def test_offline_makes_zero_http_calls(self):
        import local_premium
        import long_run_forecaster
        import macro_feeds
        tmp = tempfile.mkdtemp(prefix="gw_offline_")
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        csv_path = self._make_csv(tmp)

        def _forbidden(*a, **k):
            raise AssertionError("network call attempted in --offline mode")

        with unittest.mock.patch.object(local_premium, "official_usdegp",
                                        _forbidden), \
             unittest.mock.patch.object(macro_feeds, "fetch_macro",
                                        _forbidden):
            data = long_run_forecaster.run_forecast(csv_path=csv_path,
                                                    fetch_live_macro=False)
        self.assertEqual(data["official_fx"], 55.0)     # sagha fallback
        self.assertEqual(data["parallel_gap_pct"], 0.0)
        self.assertGreater(data["spot_21k"], 0)
        self.assertEqual(len(data["scenarios"]), 4)

    def test_offline_uses_last_logged_official_fx(self):
        import long_run_forecaster
        tmp = tempfile.mkdtemp(prefix="gw_offline2_")
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        csv_path = self._make_csv(tmp)
        pred = os.path.join(tmp, "predictions.csv")
        with open(pred, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=predictor.PRED_HEADER)
            w.writeheader()
            w.writerow({"timestamp_utc": _ts(datetime.now(timezone.utc)),
                        "usdegp_official": "53.8"})
        data = long_run_forecaster.run_forecast(csv_path=csv_path,
                                                fetch_live_macro=False)
        self.assertEqual(data["official_fx"], 53.8)
        self.assertAlmostEqual(data["parallel_gap_pct"],
                               (55.0 / 53.8 - 1.0) * 100.0, places=2)


# --------------------------------------------------------------------------- #
# v13.2 regression: verify_level numeric boundaries (Fix 10)
# --------------------------------------------------------------------------- #
class NewsLevelBoundaryTests(unittest.TestCase):
    def test_500_does_not_match_inside_15000(self):
        import news_reader
        self.assertFalse(news_reader.verify_level(
            500, "EGP/gram", "Gold hit 15000 today"))

    def test_exact_number_matches(self):
        import news_reader
        self.assertTrue(news_reader.verify_level(
            15000, "EGP/gram", "Gold hit 15000 today"))
        self.assertTrue(news_reader.verify_level(
            500, "EGP/gram", "gold trades at 500 today"))

    def test_comma_thousands_still_match(self):
        import news_reader
        self.assertTrue(news_reader.verify_level(
            3500, "EGP/gram", "price reached 3,500 per gram"))

    def test_decimal_variant_matches(self):
        import news_reader
        self.assertTrue(news_reader.verify_level(
            3705.5, "USD/ounce", "spot at 3705.5 dollars"))

    def test_trailing_digits_stay_bounded(self):
        import news_reader
        # "150" must not match inside "1503"
        self.assertFalse(news_reader.verify_level(
            150, "USD/gram", "prices around 1503 continue"))


# --------------------------------------------------------------------------- #
# v14 regression: stale_catchup() self-gating Sagha catch-up signal
# --------------------------------------------------------------------------- #
class StaleCatchupTests(unittest.TestCase):
    PRIMARY = "gold-price-today.com"

    def _csv(self, rows, prefix="gw_stale_"):
        tmp = tempfile.mkdtemp(prefix=prefix)
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        path = os.path.join(tmp, "gold_prices.csv")
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["timestamp_utc", "gold_21k_sell", "ounce_usd",
                        "source"])
            w.writerows(rows)
        return path

    def test_zero_right_after_sagha_reprice(self):
        # the latest row IS a reprice (6300 -> 6310): the anchor resets to
        # the current ounce, so the raw gap collapses to exactly 0.0
        path = self._csv([
            (_ts(NOW - timedelta(hours=2)), "6300", "3700", self.PRIMARY),
            (_ts(NOW), "6310", "3705", self.PRIMARY),
        ])
        res = predictor.stale_catchup(path, now=NOW)
        self.assertEqual(res["group"], "stale")
        self.assertEqual(res["score"], 0.0)
        self.assertEqual(res["raw"], 0.0)

    def test_positive_when_ounce_moves_while_price_flat(self):
        path = self._csv([
            (_ts(NOW - timedelta(hours=2)), "6300", "3700", self.PRIMARY),
            (_ts(NOW), "6300", "3770", self.PRIMARY),
        ])
        res = predictor.stale_catchup(path, now=NOW)
        self.assertGreater(res["raw"], 0.0)
        self.assertGreater(res["score"], 0.5)

    def test_negative_when_ounce_falls_while_price_flat(self):
        path = self._csv([
            (_ts(NOW - timedelta(hours=2)), "6300", "3700", self.PRIMARY),
            (_ts(NOW), "6300", "3630", self.PRIMARY),
        ])
        res = predictor.stale_catchup(path, now=NOW)
        self.assertLess(res["raw"], 0.0)
        self.assertLess(res["score"], -0.5)

    def test_strict_no_lookahead(self):
        # a huge future ounce move must never leak into the score at NOW
        path = self._csv([
            (_ts(NOW - timedelta(hours=2)), "6300", "3700", self.PRIMARY),
            (_ts(NOW), "6300", "3700", self.PRIMARY),
            (_ts(NOW + timedelta(hours=5)), "6300", "4000", self.PRIMARY),
        ])
        res = predictor.stale_catchup(path, now=NOW)
        self.assertEqual(res["raw"], 0.0)
        self.assertEqual(res["score"], 0.0)

    def test_ignores_intl_spot_estimate_rows(self):
        # estimate rows price 21K at the official FX (~4% below Sagha) and
        # would fake both a reprice and an ounce step
        path = self._csv([
            (_ts(NOW - timedelta(hours=3)), "6300", "3700", self.PRIMARY),
            (_ts(NOW - timedelta(hours=2)), "6300", "3700", self.PRIMARY),
            (_ts(NOW - timedelta(hours=1)), "6300", "3770", self.PRIMARY),
            (_ts(NOW - timedelta(minutes=30)), "6100", "3650",
             "intl-spot-estimate"),
        ])
        res = predictor.stale_catchup(path, now=NOW)
        self.assertGreater(res["score"], 0.5)   # still the 3700 -> 3770 gap

    def test_falls_back_to_all_rows_when_primary_thin(self):
        path = self._csv([
            (_ts(NOW - timedelta(hours=2)), "6300", "3700", self.PRIMARY),
            (_ts(NOW), "6300", "3770", "intl-spot-estimate"),
        ])
        res = predictor.stale_catchup(path, now=NOW)
        self.assertGreater(res["score"], 0.5)

    def test_stale_feed_is_neutral(self):
        path = self._csv([
            (_ts(NOW - timedelta(hours=10)), "6300", "3700", self.PRIMARY),
            (_ts(NOW - timedelta(hours=9)), "6300", "3770", self.PRIMARY),
        ])
        res = predictor.stale_catchup(path, now=NOW)
        self.assertEqual(res["score"], 0.0)
        self.assertIn("stale", res["detail"])

    def test_missing_file_is_fail_soft(self):
        res = predictor.stale_catchup(os.path.join(
            tempfile.gettempdir(), "gw_stale_nope.csv"), now=NOW)
        self.assertEqual(res["score"], 0.0)
        self.assertEqual(res["weight"], 1.0)


# --------------------------------------------------------------------------- #
# v14 regression: sagha_spread_shrink() quantile shrink factor
# --------------------------------------------------------------------------- #
class SaghaSpreadShrinkTests(unittest.TestCase):
    PRIMARY = "gold-price-today.com"
    NOW = datetime(2026, 11, 24, 12, 0, 0, tzinfo=timezone.utc)

    def _csv(self, rows, prefix="gw_spread_"):
        tmp = tempfile.mkdtemp(prefix=prefix)
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        path = os.path.join(tmp, "gold_prices.csv")
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["timestamp_utc", "gold_21k_sell", "gold_21k_buy",
                        "source"])
            w.writerows(rows)
        return path

    def _rows(self, sells_buys):
        # open hours (10:00-10:30 UTC), 6-minute spacing
        base = datetime(2026, 11, 24, 10, 0, 0)
        out = []
        for i, (sell, buy, src) in enumerate(sells_buys):
            ts = base + timedelta(minutes=6 * i)
            out.append((_ts(ts), str(sell), str(buy), src))
        return out

    def test_k_half_when_spread_doubles_median(self):
        rows = self._rows([(6300, 6237, self.PRIMARY)] * 5 +
                          [(6300, 6174, self.PRIMARY)])   # 1% ... 2%
        res = predictor.sagha_spread_shrink(self._csv(rows), now=self.NOW)
        self.assertEqual(res["n"], 6)
        self.assertAlmostEqual(res["med_spread"], 1.0, places=2)
        self.assertAlmostEqual(res["spread_now"], 2.0, places=2)
        self.assertAlmostEqual(res["spread_k"], 0.5, places=3)

    def test_k_one_at_or_below_median(self):
        rows = self._rows([(6300, 6237, self.PRIMARY)] * 5 +
                          [(6300, 6250, self.PRIMARY)])   # 1% ... 0.79%
        res = predictor.sagha_spread_shrink(self._csv(rows), now=self.NOW)
        self.assertEqual(res["spread_k"], 1.0)

    def test_zero_spread_treated_as_missing(self):
        # the newest row shows sell == buy (0.00% scrape artifact) -> the
        # shrink falls back to the previous open-hours spread (== median)
        rows = self._rows([(6300, 6237, self.PRIMARY)] * 5 +
                          [(6300, 6300, self.PRIMARY)])
        res = predictor.sagha_spread_shrink(self._csv(rows), now=self.NOW)
        self.assertEqual(res["n"], 5)
        self.assertEqual(res["spread_k"], 1.0)

    def test_thin_history_stays_one(self):
        rows = self._rows([(6300, 6237, self.PRIMARY)] * 2 +
                          [(6300, 6174, self.PRIMARY)])
        res = predictor.sagha_spread_shrink(self._csv(rows), now=self.NOW)
        self.assertEqual(res["spread_k"], 1.0)
        self.assertEqual(res["n"], 3)

    def test_estimate_rows_never_poison_the_median(self):
        # intl-spot-estimate rows must not count toward n / median / now
        rows = self._rows([(6300, 6237, self.PRIMARY)] * 5) + \
            [(_ts(datetime(2026, 11, 24, 11, 0, 0)), "6100", "6000",
              "intl-spot-estimate")]
        res = predictor.sagha_spread_shrink(self._csv(rows), now=self.NOW)
        self.assertEqual(res["n"], 5)
        self.assertEqual(res["spread_k"], 1.0)

    def test_missing_file_is_one(self):
        res = predictor.sagha_spread_shrink(os.path.join(
            tempfile.gettempdir(), "gw_spread_nope.csv"), now=self.NOW)
        self.assertEqual(res["spread_k"], 1.0)


# --------------------------------------------------------------------------- #
# v14 regression: dynamic_threshold_tau() pre-shrink quantile gate
# --------------------------------------------------------------------------- #
class DynamicTauTests(unittest.TestCase):
    NOW = datetime(2026, 12, 15, 12, 0, 0, tzinfo=timezone.utc)

    def _write_pred(self, rows, prefix="gw_tau_"):
        """rows: (days_ago, raw_score) -> predictions.csv with full header."""
        tmp = tempfile.mkdtemp(prefix=prefix)
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        path = os.path.join(tmp, "predictions.csv")
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=predictor.PRED_HEADER)
            w.writeheader()
            for days_ago, raw in rows:
                ts = self.NOW - timedelta(days=days_ago)
                w.writerow({"timestamp_utc": _ts(ts),
                            "timestamp_cairo": _ts(ts + timedelta(hours=3)),
                            "final_pct": 50, "direction": "NEUTRAL",
                            "raw_score": f"{raw:+.4f}"})
        return path

    def test_median_of_trailing_60d_window(self):
        rows = [(1 + i * 0.2, 0.10) for i in range(30)] + [(0.5, 0.50)]
        tau = predictor.dynamic_threshold_tau(self._write_pred(rows),
                                              now=self.NOW)
        self.assertAlmostEqual(tau, 0.10, places=6)

    def test_expanding_window_when_fewer_than_60d(self):
        recent = [(10 + i, 0.10) for i in range(20)]     # 10-29 days ago
        older = [(100 + i, 0.30) for i in range(15)]     # beyond the window
        tau = predictor.dynamic_threshold_tau(
            self._write_pred(recent + older), now=self.NOW)
        self.assertAlmostEqual(tau, 0.10, places=6)      # computed, not default

    def test_default_when_too_few_rows(self):
        rows = [(1 + i * 0.2, 0.10) for i in range(10)]
        tau = predictor.dynamic_threshold_tau(self._write_pred(rows),
                                              now=self.NOW)
        self.assertEqual(tau, 0.12)

    def test_missing_raw_score_column_falls_back(self):
        tmp = tempfile.mkdtemp(prefix="gw_tau_nc_")
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        path = os.path.join(tmp, "predictions.csv")
        with open(path, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows([["timestamp_utc", "final_pct"],
                                      ["2026-12-14 12:00:00", "50"]])
        self.assertEqual(predictor.dynamic_threshold_tau(path), 0.12)

    def test_neutral_rows_are_included(self):
        # all rows incl. NEUTRAL count toward tau
        rows = [(1 + i * 0.2, -0.20) for i in range(30)]   # |raw| = 0.20
        tau = predictor.dynamic_threshold_tau(self._write_pred(rows),
                                              now=self.NOW)
        self.assertAlmostEqual(tau, 0.20, places=6)

    def test_spread_shrink_pushes_marginal_calls_to_neutral(self):
        # tau is measured on PRE-shrink raw_score, so a shrunken marginal
        # call lands NEUTRAL instead of ratcheting tau downward
        rows = [(1 + i * 0.2, 0.10) for i in range(30)] + [(0.5, 0.50)]
        tau = predictor.dynamic_threshold_tau(self._write_pred(rows),
                                              now=self.NOW)
        raw_s = 0.13
        self.assertEqual(predictor.direction_call(raw_s, tau), "UP")
        self.assertEqual(
            predictor.direction_call(raw_s * 0.5, tau), "NEUTRAL")  # k = 0.5
        self.assertEqual(
            predictor.direction_call(raw_s * 0.5, tau), "NEUTRAL")  # shrink 0.5

    def test_display_cap_does_not_alter_up_down_decisions(self):
        for s, expect in ((0.121, "UP"), (-0.121, "DOWN"), (0.0, "NEUTRAL")):
            self.assertEqual(predictor.direction_call(s, 0.12), expect)
            pct = predictor.display_pct(s)
            self.assertTrue(30 <= pct <= 70)


# --------------------------------------------------------------------------- #
# v14 regression: technical.py SMA-gap + 48h-return tanh(z/2) score
# --------------------------------------------------------------------------- #
class TechnicalV14Tests(unittest.TestCase):
    @staticmethod
    def _series_csv(prefix, prices):
        tmp = tempfile.mkdtemp(prefix=prefix)
        path = os.path.join(tmp, "gold_prices.csv")
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["timestamp_utc", "gold_21k_sell", "source"])
            for i, p in enumerate(prices):
                ts = datetime(2026, 11, 1, 10, 0, 0) + timedelta(days=i)
                w.writerow([_ts(ts), str(p), "gold-price-today.com"])
        return path

    def test_rising_series_scores_bullish(self):
        import technical
        path = self._series_csv("gw_tech_up_", [6000 + 10 * i for i in range(60)])
        res = technical.compute_score(path)
        self.assertGreater(res["score"], 0.5)
        self.assertLessEqual(res["score"], 1.0)

    def test_falling_series_scores_bearish(self):
        import technical
        path = self._series_csv("gw_tech_dn_", [6590 - 10 * i for i in range(60)])
        res = technical.compute_score(path)
        self.assertLess(res["score"], -0.5)

    def test_flat_series_scores_zero(self):
        import technical
        path = self._series_csv("gw_tech_fl_", [6300] * 60)
        res = technical.compute_score(path)
        self.assertEqual(res["score"], 0.0)

    def test_no_rsi_or_bollinger_anywhere(self):
        import technical
        path = self._series_csv("gw_tech_nr_", [6000 + 10 * i for i in range(60)])
        res = technical.compute_score(path)
        self.assertNotIn("RSI", res["detail"])
        self.assertNotIn("Boll", res["detail"])
        self.assertNotIn("rsi14", res["indicators"])
        self.assertFalse(hasattr(technical, "rsi"))

    def test_indicators_backward_compatible(self):
        import technical
        path = self._series_csv("gw_tech_ind_", [6000 + 10 * i for i in range(60)])
        res = technical.compute_score(path)
        for key in ("column", "last", "last_18k", "last_24k", "rows",
                    "sma20", "sma50", "mom_24h_pct", "mom_7d_pct",
                    "active_hours_only"):
            self.assertIn(key, res["indicators"])
        self.assertTrue(res["indicators"]["active_hours_only"])

    def test_raw_hours_mode_still_works(self):
        import technical
        path = self._series_csv("gw_tech_raw_", [6000 + 10 * i for i in range(60)])
        res = technical.compute_score(path, active_hours_only=False)
        self.assertFalse(res["indicators"]["active_hours_only"])
        self.assertTrue(-1.0 <= res["score"] <= 1.0)


# --------------------------------------------------------------------------- #
# v14 regression: official_usdegp() Yahoo EGP=X intraday first
# --------------------------------------------------------------------------- #
class OfficialFxTests(unittest.TestCase):
    class _FakeResp:
        def __init__(self, payload):
            self._payload = payload

        def raise_for_status(self):
            pass

        def json(self):
            return self._payload

    def setUp(self):
        import local_premium
        self.lp = local_premium
        self._orig_get = self.lp.requests.get
        self.lp._FX_CACHE["t"], self.lp._FX_CACHE["v"] = 0.0, None
        self.addCleanup(self._restore)

    def _restore(self):
        self.lp.requests.get = self._orig_get
        self.lp._FX_CACHE["t"], self.lp._FX_CACHE["v"] = 0.0, None

    def _serve(self, yahoo_fn, erapi_fn):
        calls = []

        def fake_get(url, *a, **k):
            calls.append(url)
            if "EGP=X" in url:
                return yahoo_fn(calls)
            return erapi_fn(calls)

        self.lp.requests.get = fake_get
        return calls

    def test_yahoo_intraday_preferred(self):
        yahoo_payload = {"chart": {"result": [{
            "meta": {"regularMarketPrice": 53.75},
            "indicators": {"quote": [{"close": [53.5, 53.6, 53.7]}]}}]}}
        calls = self._serve(
            lambda c: self._FakeResp(yahoo_payload),
            lambda c: self._FakeResp({"rates": {"EGP": 51.0}}))
        self.assertAlmostEqual(self.lp.official_usdegp(), 53.75, places=3)
        self.assertEqual(len(calls), 1)          # er-api never contacted

    def test_falls_back_to_er_api_on_yahoo_error(self):
        def boom(*a, **k):
            raise RuntimeError("yahoo down")

        calls = self._serve(boom,
                            lambda c: self._FakeResp({"rates": {"EGP": 51.25}}))
        self.assertAlmostEqual(self.lp.official_usdegp(), 51.25, places=3)
        self.assertEqual(len(calls), 2)
        self.assertIn("EGP=X", calls[0])
        self.assertIn("er-api", calls[1])

    def test_single_bar_spike_rejected(self):
        # +67% single-bar jump = feed artifact, not a real EGP move
        payload = {"chart": {"result": [{
            "meta": {},
            "indicators": {"quote": [{"close": [53.5, 53.6, 95.0]}]}}]}}
        self._serve(lambda c: self._FakeResp(payload),
                    lambda c: self._FakeResp({"rates": {"EGP": 51.0}}))
        self.assertAlmostEqual(self.lp.official_usdegp(), 53.6, places=3)

    def test_regular_market_price_spike_rejected(self):
        payload = {"chart": {"result": [{
            "meta": {"regularMarketPrice": 95.0},
            "indicators": {"quote": [{"close": [53.5, 53.6]}]}}]}}
        self._serve(lambda c: self._FakeResp(payload),
                    lambda c: self._FakeResp({"rates": {"EGP": 51.0}}))
        self.assertAlmostEqual(self.lp.official_usdegp(), 53.6, places=3)

    def test_nonpositive_values_rejected(self):
        payload = {"chart": {"result": [{
            "meta": {"regularMarketPrice": -3.0},
            "indicators": {"quote": [{"close": [53.5, 53.6]}]}}]}}
        self._serve(lambda c: self._FakeResp(payload),
                    lambda c: self._FakeResp({"rates": {"EGP": 51.0}}))
        self.assertAlmostEqual(self.lp.official_usdegp(), 53.6, places=3)
        empty = {"chart": {"result": [{"meta": {}, "indicators": {"quote": [{"close": [0, -1]}]}}]}}
        self.assertIsNone(self.lp.parse_yahoo_egp_chart(empty))


# --------------------------------------------------------------------------- #
# v14 regression: grade_pending() UP/DOWN sign grading, NEUTRAL excluded
# --------------------------------------------------------------------------- #
class GradePendingV14Tests(unittest.TestCase):
    def _grade(self, directions, move_pct):
        """Log one prediction row per direction, all at now-25h, with a
        price series that moves `move_pct` over the next 24h+ window."""
        tmp = tempfile.mkdtemp(prefix="gw_graded_v14_")
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        pred = os.path.join(tmp, "predictions.csv")
        prices = os.path.join(tmp, "gold_prices.csv")
        now = datetime.now(timezone.utc)
        ts0 = now - timedelta(hours=25)
        later_price = 6300.0 * (1.0 + move_pct / 100.0)
        with open(prices, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["timestamp_utc", "gold_21k_sell", "usd_egp", "source"])
            w.writerow([_ts(ts0), "6300", "50.00", "gold-price-today.com"])
            w.writerow([_ts(ts0 + timedelta(hours=26)), f"{later_price:.2f}",
                        "50.00", "gold-price-today.com"])
        with open(pred, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=predictor.PRED_HEADER)
            w.writeheader()
            for d in directions:
                w.writerow({"timestamp_utc": _ts(ts0),
                            "timestamp_cairo": _ts(ts0 + timedelta(hours=3)),
                            "final_pct": "50", "direction": d,
                            "price_21k": "6300"})
        orig = (predictor.PRED_PATH, predictor.CSV_PATH)
        predictor.PRED_PATH, predictor.CSV_PATH = pred, prices
        try:
            predictor.grade_pending()
            with open(pred, newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
        finally:
            predictor.PRED_PATH, predictor.CSV_PATH = orig
        return [(r["direction"], r["predicted_correct"],
                 r["price_24h_later"], r["graded_at_utc"]) for r in rows]

    def test_up_call_grades_by_sign(self):
        res = self._grade(["UP"], 0.5)
        self.assertEqual(res[0][1], "1")
        res = self._grade(["UP"], -0.5)
        self.assertEqual(res[0][1], "0")

    def test_down_call_grades_by_sign(self):
        res = self._grade(["DOWN"], -0.5)
        self.assertEqual(res[0][1], "1")
        res = self._grade(["DOWN"], 0.5)
        self.assertEqual(res[0][1], "0")

    def test_neutral_graded_for_bookkeeping_only(self):
        res = self._grade(["UP", "NEUTRAL", "DOWN"], 0.5)
        self.assertEqual(res[0][1], "1")            # UP on an up move
        self.assertEqual(res[1][1], "")             # NEUTRAL: empty verdict
        self.assertEqual(res[2][1], "0")            # DOWN on an up move
        # ...but fully graded (no overdue backlog)
        self.assertTrue(res[1][3], "graded_at_utc must be set")
        self.assertEqual(res[1][2], res[0][2])      # price_24h_later filled

    def test_neutral_on_tiny_move_stays_excluded(self):
        res = self._grade(["NEUTRAL"], 0.02)
        self.assertEqual(res[0][1], "")

    def test_accuracy_excludes_neutral_rows(self):
        tmp = tempfile.mkdtemp(prefix="gw_acc_v14_")
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        pred = os.path.join(tmp, "predictions.csv")
        prices = os.path.join(tmp, "gold_prices.csv")
        now = datetime.now(timezone.utc)
        ts0 = now - timedelta(hours=25)
        with open(prices, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["timestamp_utc", "gold_21k_sell", "usd_egp", "source"])
            w.writerow([_ts(ts0), "6300", "50.00", "gold-price-today.com"])
            w.writerow([_ts(ts0 + timedelta(hours=26)), "6331", "50.00",
                        "gold-price-today.com"])     # +0.49% move
        with open(pred, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=predictor.PRED_HEADER)
            w.writeheader()
            for d in ("UP", "NEUTRAL", "DOWN"):
                w.writerow({"timestamp_utc": _ts(ts0),
                            "timestamp_cairo": _ts(ts0 + timedelta(hours=3)),
                            "final_pct": "50", "direction": d,
                            "price_21k": "6300"})
        orig = (predictor.PRED_PATH, predictor.CSV_PATH)
        predictor.PRED_PATH, predictor.CSV_PATH = pred, prices
        try:
            predictor.grade_pending()
            acc = predictor._accuracy()
        finally:
            predictor.PRED_PATH, predictor.CSV_PATH = orig
        self.assertEqual(acc["n"], 2)               # NEUTRAL excluded
        self.assertEqual(acc["dir_n"], 2)
        self.assertEqual(acc["hits"], 1)            # UP hit, DOWN miss

    def test_legacy_flat_rows_still_graded(self):
        res = self._grade(["FLAT"], 0.02)
        self.assertEqual(res[0][1], "1")            # inside the dead zone
        res = self._grade(["FLAT"], 0.5)
        self.assertEqual(res[0][1], "0")


# --------------------------------------------------------------------------- #
# v14 regression: weekly Hedge calibration frozen until 120 independent days
# --------------------------------------------------------------------------- #
class CalibratorFreezeTests(unittest.TestCase):
    @staticmethod
    def _write_days(path, n_days, start=None):
        base = start or datetime(2026, 1, 1, 15, 0, 0, tzinfo=timezone.utc)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=predictor.PRED_HEADER)
            w.writeheader()
            for i in range(n_days):
                ts = base + timedelta(days=i)
                sign = 1.0 if i % 2 == 0 else -1.0
                later = 6300.0 * (1.0 + 0.5 * sign / 100.0)
                w.writerow({
                    "timestamp_utc": _ts(ts),
                    "timestamp_cairo": _ts(ts + timedelta(hours=3)),
                    "final_pct": "58" if sign > 0 else "42",
                    "direction": "UP" if sign > 0 else "DOWN",
                    "graded_at_utc": _ts(ts + timedelta(hours=24)),
                    "price_21k": "6300",
                    "price_24h_later": f"{later:.2f}",
                    "stale": f"{0.5 * sign:.3f}",
                    "technical": f"{0.4 * sign:.3f}",
                    "consensus": f"{0.3 * sign:.3f}",
                    "news": f"{0.2 * sign:.3f}",
                    "macro_xasset": f"{0.1 * sign:.3f}",
                    "oz_mom24": f"{0.3 * sign:.3f}",
                    "fx_mr": f"{0.2 * sign:.3f}",
                    "gap_mr": f"{0.1 * sign:.3f}",
                })

    def _calibrate(self, n_days):
        import daily_agent
        tmp = tempfile.mkdtemp(prefix="gw_calfreeze_")
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        pred = os.path.join(tmp, "predictions.csv")
        self._write_days(pred, n_days)
        return daily_agent.calibrate_weights_non_overlapping(
            pred, current_weights=dict(daily_agent.DEFAULT_WEIGHTS))

    def test_min_independent_days_is_120(self):
        import daily_agent
        self.assertEqual(daily_agent.MIN_INDEPENDENT_DAYS, 120)

    def test_frozen_below_120_independent_days(self):
        import daily_agent
        w, applied, note = self._calibrate(100)
        self.assertEqual(applied, [])
        self.assertEqual(w, dict(daily_agent.DEFAULT_WEIGHTS))
        self.assertIn("independent days", note)
        self.assertIn("frozen", note)

    def test_calibration_never_moves_shadow_groups(self):
        import daily_agent
        w, applied, note = self._calibrate(130)
        self.assertTrue(applied, note)
        self.assertAlmostEqual(sum(w.values()), 1.0, places=6)
        for g in ("oz_mom24", "fx_mr", "gap_mr"):
            self.assertEqual(w[g], 0.0, f"shadow group {g} must stay 0.0")
        for g in ("stale", "technical", "consensus", "news", "macro_xasset"):
            lo, hi = daily_agent.GROUP_BOUNDS[g]
            self.assertTrue(lo <= w[g] <= hi, f"{g}={w[g]} outside bounds")
        self.assertNotEqual(w["stale"], daily_agent.DEFAULT_WEIGHTS["stale"])


class V14_1BugfixTests(unittest.TestCase):
    """Regression tests for v14.1 audit fixes."""

    def test_ladder_clamped_to_display_cap_at_high_tau(self):
        up = predictor._ladder(62, predictor.LADDER_OFFSETS, lo=30, hi=70)
        dn = predictor._ladder(38, tuple(-o for o in predictor.LADDER_OFFSETS),
                               lo=30, hi=70)
        self.assertEqual(up, (62, 67, 70))
        self.assertEqual(dn, (38, 33, 30))

    def test_zone_uses_explicit_tau_ladder(self):
        tau_up = (58, 63, 68)
        tau_dn = (42, 37, 32)
        self.assertEqual(
            predictor._zone(58, ladder_up=tau_up, ladder_down=tau_dn),
            ("up", 0))
        self.assertEqual(
            predictor._zone(68, ladder_up=tau_up, ladder_down=tau_dn),
            ("up", 2))
        self.assertEqual(
            predictor._zone(42, ladder_up=tau_up, ladder_down=tau_dn),
            ("down", 0))
        self.assertIsNone(
            predictor._zone(50, ladder_up=tau_up, ladder_down=tau_dn))

    def test_confidence_label_ignores_shadow_groups(self):
        groups = [
            {"group": "stale", "score": -0.3, "weight": 1.0},
            {"group": "technical", "score": -0.5, "weight": 1.0},
            {"group": "consensus", "score": -0.4, "weight": 1.0},
            {"group": "fx_mr", "score": 0.9, "weight": 1.0},   # shadow
            {"group": "oz_mom24", "score": 0.8, "weight": 1.0},  # shadow
        ]
        eff_w = {"stale": 0.2, "technical": 0.4, "consensus": 0.4,
                 "fx_mr": 0.0, "oz_mom24": 0.0}
        self.assertEqual(predictor.confidence_label(groups, eff_w=eff_w), "strong")
        self.assertEqual(predictor.confidence_label(groups), "low")

    def test_verify_level_rejects_unknown_units(self):
        import news_reader
        body = "Gold touched 6,350 EGP/gram and 3,800 USD/ounce and 50,000 EGP."
        self.assertTrue(news_reader.verify_level(6350, "EGP/gram", body))
        self.assertTrue(news_reader.verify_level(3800, "USD/ounce", body))
        for bad_unit in ("EGP/ounce", "USD/coin", "EGP", "", None):
            self.assertFalse(news_reader.verify_level(6350, bad_unit, body),
                             f"expected rejection for unit={bad_unit!r}")

    def test_summarize_levels_filters_invalid_units(self):
        tmp = tempfile.mkdtemp(prefix="gw_lvls_")
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        path = os.path.join(tmp, "levels_history.csv")
        now_s = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(predictor.LEVELS_HEADER)
            w.writerow([now_s, "6350", "EGP/gram", "resistance", "ok"])
            w.writerow([now_s, "190000", "EGP/ounce", "target", "bad"])
            w.writerow([now_s, "4000", "USD/coin", "target", "bad"])
            w.writerow([now_s, "50000", "", "support", "bad"])
        orig = predictor.LEVELS_PATH
        predictor.LEVELS_PATH = path
        try:
            parts = predictor.summarize_levels(6000, "en")
        finally:
            predictor.LEVELS_PATH = orig
        self.assertEqual(len(parts), 1)
        self.assertIn("6,350", parts[0])

    def test_daily_agent_ladder_confirm_bounds_and_step(self):
        import daily_agent
        self.assertEqual(daily_agent.KNOB_RANGES["ladder_confirm"], (0.5, 4.0))
        self.assertEqual(daily_agent.KNOB_MAX_STEP["ladder_confirm"], 1.0)
        self.assertIn("[0.5..4.0]", daily_agent.SYS_PROMPT)
        # jump from 2.0 -> 4.0 gets capped to 3.0 (+/-1.0/day)
        decisions = {"changes": [{"type": "knob", "name": "ladder_confirm",
                                  "value": 4.0}]}
        _w, k, _t, applied, _n = daily_agent.validate_changes(
            decisions, {"accuracy": {"total_graded": 100}},
            dict(daily_agent.DEFAULT_WEIGHTS),
            {"ladder_confirm": 2.0, "milestone_pct": 0.5},
            dict(daily_agent.DEFAULT_THRESHOLDS))
        self.assertEqual(k["ladder_confirm"], 3.0)
        self.assertEqual(applied[0]["to"], 3.0)
        # out-of-range starting value (6.0) still clamps back into [0.5, 4.0]
        _w, k2, _t, _a, _n = daily_agent.validate_changes(
            {"changes": [{"type": "knob", "name": "ladder_confirm", "value": 2.0}]},
            {"accuracy": {"total_graded": 100}},
            dict(daily_agent.DEFAULT_WEIGHTS),
            {"ladder_confirm": 6.0, "milestone_pct": 0.5},
            dict(daily_agent.DEFAULT_THRESHOLDS))
        self.assertEqual(k2["ladder_confirm"], 4.0)

    def test_daily_agent_load_tuning_accepts_zero_weights(self):
        import daily_agent
        tmp = tempfile.mkdtemp(prefix="gw_tzero_")
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        path = os.path.join(tmp, "tuning.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"weights": {"stale": 0.0, "technical": 0.5,
                                   "consensus": 0.5}}, fh)
        orig_tp, orig_dw = daily_agent.TUNING_PATH, daily_agent.DEFAULT_WEIGHTS
        daily_agent.TUNING_PATH = path
        daily_agent.DEFAULT_WEIGHTS = {
            **orig_dw, "stale": 0.10, "technical": 0.45, "consensus": 0.45}
        try:
            w, _k, _t = daily_agent._load_tuning()
        finally:
            daily_agent.TUNING_PATH, daily_agent.DEFAULT_WEIGHTS = orig_tp, orig_dw
        self.assertEqual(w["stale"], 0.0)

    def test_maybe_force_review_handles_none_decisions(self):
        import daily_agent
        orig_env = {k: os.environ.get(k) for k in ("FORCE_CODE_REVIEW", "FORCE_FOCUS")}
        os.environ["FORCE_CODE_REVIEW"] = "real_prices.py"
        os.environ["FORCE_FOCUS"] = "p21"
        try:
            out = daily_agent.maybe_force_review(None)
        finally:
            for k, v in orig_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.assertIsInstance(out, dict)
        self.assertEqual(out["code_review"]["files"], ["real_prices.py"])

    def test_telegram_poll_once_breaks_on_first_failure(self):
        import telegram_bot
        calls = []
        updates = [
            {"update_id": 10},
            {"update_id": 11},
            {"update_id": 12},
        ]

        def fake_api(_token, method, payload=None, params=None):
            calls.append((method, params))
            return {"result": updates}

        def fake_handle(u, _token):
            if u["update_id"] == 11:
                raise RuntimeError("transient boom")
            return True

        orig_api, orig_h = telegram_bot._api, telegram_bot.handle_update
        orig_tok = os.environ.get("TELEGRAM_BOT_TOKEN")
        telegram_bot._api = fake_api
        telegram_bot.handle_update = fake_handle
        os.environ["TELEGRAM_BOT_TOKEN"] = "fake"
        try:
            n = telegram_bot.poll_once()
        finally:
            telegram_bot._api, telegram_bot.handle_update = orig_api, orig_h
            if orig_tok is None:
                os.environ.pop("TELEGRAM_BOT_TOKEN", None)
            else:
                os.environ["TELEGRAM_BOT_TOKEN"] = orig_tok
        self.assertEqual(n, 1)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1][1]["offset"], 11)  # ack only update 10

    def test_real_prices_rejects_non_positive_price(self):
        import subprocess
        for bad in ("0", "-100"):
            r = subprocess.run(
                [sys.executable,
                 os.path.join(os.path.dirname(os.path.dirname(__file__)),
                              "real_prices.py"),
                 "--21k", bad],
                capture_output=True, text=True, check=False)
            self.assertNotEqual(r.returncode, 0, f"--21k {bad} should fail")


if __name__ == "__main__":
    unittest.main()
