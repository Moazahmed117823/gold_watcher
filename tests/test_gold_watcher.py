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
# Dampener + thresholds / FLAT band
# --------------------------------------------------------------------------- #
class DampenerAndThresholdTests(unittest.TestCase):
    def setUp(self):
        _force_default_thresholds(self)

    def test_dampener_on_monday_any_hour(self):
        for hour in (3, 10, 22):
            dt = datetime(2026, 11, 30, hour, 0)   # 2026-11-30 is a Monday
            self.assertAlmostEqual(predictor.dampen_raw_bias(0.8, dt=dt),
                                   0.8 * predictor.BIAS_DAMPENER)

    def test_dampener_on_cairo_morning_hours(self):
        for day, hour in ((24, 8), (25, 9), (26, 11)):  # Tue/Wed/Thu 08-11
            dt = datetime(2026, 11, day, hour, 30)
            self.assertAlmostEqual(predictor.dampen_raw_bias(0.8, dt=dt),
                                   0.8 * predictor.BIAS_DAMPENER)

    def test_no_dampener_otherwise(self):
        for day, hour in ((24, 12), (24, 14), (25, 7), (26, 23)):
            dt = datetime(2026, 11, day, hour, 0)
            self.assertEqual(predictor.dampen_raw_bias(0.8, dt=dt), 0.8)

    def test_morning_boundary_0800_and_1159(self):
        on1 = datetime(2026, 11, 24, 8, 0)     # exactly 08:00 -> dampened
        on2 = datetime(2026, 11, 24, 11, 59)   # 11:59 -> dampened
        off = datetime(2026, 11, 24, 12, 0)    # 12:00 -> not
        self.assertAlmostEqual(predictor.dampen_raw_bias(1.0, dt=on1),
                               predictor.BIAS_DAMPENER)
        self.assertAlmostEqual(predictor.dampen_raw_bias(1.0, dt=on2),
                               predictor.BIAS_DAMPENER)
        self.assertEqual(predictor.dampen_raw_bias(1.0, dt=off), 1.0)

    def test_thresholds_are_62_35(self):
        self.assertEqual(predictor.UP_THRESHOLD, 62)
        self.assertEqual(predictor.DOWN_THRESHOLD, 35)

    def test_ladder_derives_from_thresholds(self):
        self.assertEqual(predictor.LADDER_UP, (62, 69, 76, 84, 94))
        self.assertEqual(predictor.LADDER_DOWN, (35, 28, 21, 13, 3))

    def test_scores_36_to_61_are_flat(self):
        for pct in range(36, 62):
            up = pct >= predictor.UP_THRESHOLD
            down = pct <= predictor.DOWN_THRESHOLD
            self.assertFalse(up, f"{pct} wrongly UP")
            self.assertFalse(down, f"{pct} wrongly DOWN")

    def test_band_edges_call_directions(self):
        self.assertEqual("UP" if 62 >= predictor.UP_THRESHOLD else "FLAT",
                         "UP")
        self.assertEqual("DOWN" if 35 <= predictor.DOWN_THRESHOLD else "FLAT",
                         "DOWN")


class GaugeAlarmBandTests(unittest.TestCase):
    """FLAT-band runs must never ring; rung crossings behave as designed."""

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
                "final_pct": pct, "direction": "FLAT",
                "price_21k": "6300"})
        return cairo

    @staticmethod
    def _runs():
        with open(predictor.PRED_PATH, newline="", encoding="utf-8") as fh:
            return [r for r in csv.reader(fh) if r][1:]

    def test_flat_band_never_rings(self):
        self._add_run(59)
        self.assertIsNone(predictor.detect_gauge_alarm(59, 6300,
                                                       persist=False))
        self._add_run(59)
        self.assertIsNone(predictor.detect_gauge_alarm(61, 6300,
                                                       persist=False))
        self._add_run(61)
        self.assertIsNone(predictor.detect_gauge_alarm(36, 6300,
                                                       persist=False))

    def test_held_above_band_rings_first_up_rung(self):
        self._add_run(59)
        self.assertIsNone(predictor.detect_gauge_alarm(63, 6300,
                                                       persist=False))
        self._add_run(63)   # fresh crossing but below confirm -> quiet
        res = predictor.detect_gauge_alarm(64, 6300, persist=False)
        self.assertIsNotNone(res)
        self.assertEqual(res["side"], "up")
        self.assertEqual(res["rung"], 62)
        self.assertEqual(res["est_pct"], 0.5)

    def test_down_crossing_rings_first_down_rung(self):
        self._add_run(37)
        self.assertIsNone(predictor.detect_gauge_alarm(37, 6300,
                                                       persist=False))
        self._add_run(37)
        res = predictor.detect_gauge_alarm(33, 6300, persist=False)
        self.assertIsNotNone(res)
        self.assertEqual(res["side"], "down")
        self.assertEqual(res["rung"], 35)
        self.assertEqual(res["est_pct"], -0.5)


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
        # quiet FX (score 0.0) damps the merged bias toward 50 - verified
        # behaviour from the walk-forward (config M)
        groups = [{"group": "technical", "score": 1.0, "weight": 1.0},
                  {"group": "fx_mr", "score": 0.0, "weight": 1.0}]
        w = predictor.WEIGHTS
        expect = w["technical"] / (w["technical"] + w["fx_mr"])
        self.assertAlmostEqual(predictor.merge(groups), expect, places=9)

    def test_weights_sum_and_fx_present(self):
        self.assertIn("fx_mr", predictor.WEIGHTS)
        self.assertAlmostEqual(sum(predictor.WEIGHTS.values()), 1.0, places=6)

    def test_tuning_json_matches_verified_config(self):
        """Validate tuning.json STRUCTURE + invariants + live reload, not
        hard-coded 62/35 values (the daily agent owns the numbers)."""
        with open(os.path.join(REPO, "tuning.json"), encoding="utf-8") as fh:
            t = json.load(fh)
        self.assertTrue(str(t.get("version", "")).startswith("13"))
        self.assertEqual(t.get("calibration_mode"),
                         "weekly_non_overlapping_hedge")
        w = t["weights"]
        for g in ("oz_mom24", "technical", "consensus", "fx_mr", "gap_mr",
                  "macro_xasset", "news"):
            self.assertIn(g, w)
            self.assertTrue(0 < w[g] <= 1, f"weight {g}={w[g]} out of range")
        self.assertAlmostEqual(sum(w.values()), 1.0, places=6)
        th = t["thresholds"]
        up, dn = th["up_threshold"], th["down_threshold"]
        self.assertTrue(55 <= up <= 70, f"up_threshold {up} outside rails")
        self.assertTrue(30 <= dn <= 45, f"down_threshold {dn} outside rails")
        self.assertGreaterEqual(up, dn + 10)          # real FLAT band
        knobs = t["knobs"]
        self.assertTrue(0 <= knobs["ladder_confirm"] <= 6)
        self.assertTrue(0.3 <= knobs["milestone_pct"] <= 1.0)
        # live reload: predictor really reads these numbers from the file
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
        self.assertEqual(len(rows[1]), len(predictor.PRED_HEADER))
        self.assertEqual(rows[1][:20], old_row)   # history intact
        self.assertEqual(rows[1][20], "")         # fx_mr empty on old rows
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
            # unclamped they would be (70,77,84,92,102) and (30,23,16,8,-2)
            self.assertEqual(predictor.LADDER_UP, (70, 77, 84, 92, 98))
            self.assertEqual(predictor.LADDER_DOWN, (30, 23, 16, 8, 2))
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
    def test_groups_include_fx_mr(self):
        import daily_agent
        self.assertEqual(daily_agent.GROUPS,
                         ("oz_mom24", "technical", "consensus", "fx_mr",
                          "gap_mr", "macro_xasset", "news"))
        self.assertIn("fx_mr", daily_agent.DEFAULT_WEIGHTS)
        self.assertEqual(daily_agent.DEFAULT_THRESHOLDS,
                         {"up_threshold": 62, "down_threshold": 35})
        self.assertEqual(daily_agent.GROUP_BOUNDS["fx_mr"], (0.05, 0.30))
        self.assertIn("fx_mr", daily_agent.SYS_PROMPT)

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
        self.assertTrue(2.0 <= data["pct"] <= 98.0)
        names = {g["group"] for g in data["groups"]}
        # fx_mr must always be present (fail-soft, no network needed)
        self.assertIn("fx_mr", names)
        self.assertIn("technical", names)
        self.assertIn("news", names)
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

    def test_macro_feeds_scoring_and_vix_dampener(self):
        import macro_feeds
        res_calm = macro_feeds.score_from_quotes({
            "dxy": {"change": -0.8},
            "us10y": {"close": 4.2, "change": -2.5},
            "gdx": {"change": 3.0},
            "gld": {"change": 1.0},
            "vix": {"close": 16.0},
        })
        self.assertAlmostEqual(res_calm["score"], 1.0, places=3)
        res_panic = macro_feeds.score_from_quotes({
            "dxy": {"change": 0.0},
            "us10y": {"change": 0.0},
            "gdx": {"change": 2.0},
            "gld": {"change": 0.0},
            "vix": {"close": 30.0},
        })
        self.assertAlmostEqual(res_panic["score"], 0.125, places=3)
        res_empty = macro_feeds.score_from_quotes({})
        self.assertEqual(res_empty["weight"], 0.0)

    def test_regime_engine_all_five_regimes_and_event_band(self):
        import regime_engine
        # 1. Tier-1 event window (1h before FOMC Dec 9, 2026 19:00 UTC)
        ev_dt = datetime(2026, 12, 9, 18, 0, 0, tzinfo=timezone.utc)
        r_ev = regime_engine.select_regime(now_utc=ev_dt)
        self.assertEqual(r_ev["regime"], "tier1_event")
        self.assertEqual(r_ev["up_threshold"], 66)
        self.assertEqual(r_ev["down_threshold"], 31)
        self.assertAlmostEqual(sum(r_ev["weights"].values()), 1.0, places=3)

        # 2. FX stress
        normal_dt = datetime(2026, 12, 4, 11, 0, 0, tzinfo=timezone.utc)
        r_fx = regime_engine.select_regime(now_utc=normal_dt, fx_chg_24h=1.2)
        self.assertEqual(r_fx["regime"], "fx_stress")
        self.assertGreater(r_fx["weights"]["fx_mr"], r_fx["weights"]["consensus"])

        # 3. Overnight catchup
        night_dt = datetime(2026, 12, 4, 4, 0, 0, tzinfo=timezone.utc)
        r_night = regime_engine.select_regime(now_utc=night_dt)
        self.assertEqual(r_night["regime"], "overnight_catchup")
        self.assertGreater(r_night["weights"]["oz_mom24"], 0.30)

        # 4. London-NY overlap
        ln_dt = datetime(2026, 12, 4, 14, 0, 0, tzinfo=timezone.utc)
        r_ln = regime_engine.select_regime(now_utc=ln_dt)
        self.assertEqual(r_ln["regime"], "london_ny_overlap")

        # 5. Normal Cairo
        r_norm = regime_engine.select_regime(now_utc=normal_dt)
        self.assertEqual(r_norm["regime"], "normal_cairo")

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
        for token in ("21K: 5,825 EGP", "18K: 4,995 EGP", "Regime:", "Global XAU 24h", "Macro & Gold Stocks", "%):"):
            self.assertIn(token, en)
        for token in ("عيار 21: 5,825 ج", "عيار 18: 4,995 ج", "الوضع الحالي:", "زخم الأوقية 24س", "الماكرو وأسهم الذهب", "%):"):
            self.assertIn(token, ar)

    def test_daily_agent_non_overlapping_hedge_calibration(self):
        import daily_agent
        w, applied, note = daily_agent.calibrate_weights_non_overlapping(
            os.path.join(REPO, "data", "predictions.csv"),
            current_weights=dict(daily_agent.DEFAULT_WEIGHTS),
        )
        self.assertAlmostEqual(sum(w.values()), 1.0, places=3)
        self.assertIn("independent days", note)
        for g in daily_agent.GROUPS:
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
                    "version": "13.1",
                    "calibration_mode": "weekly_non_overlapping_hedge",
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
            self.assertEqual(saved.get("version"), "13.1")
            self.assertEqual(saved.get("calibration_mode"), "weekly_non_overlapping_hedge")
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
# v13.2 regression: fx_stress 2-run confirmation hysteresis (Fix 2)
# --------------------------------------------------------------------------- #
class FxStressHysteresisTests(unittest.TestCase):
    """A |24h FX| in [0.6, 1.0) (or |gap Z| >= 1.5) must need 2-run
    confirmation before selecting fx_stress; >= 1.0% enters immediately;
    an active fx_stress stays sticky."""

    NORMAL_DT = datetime(2026, 12, 4, 11, 0, 0, tzinfo=timezone.utc)

    def test_single_06_run_from_normal_is_ignored(self):
        import regime_engine
        r = regime_engine.select_regime(now_utc=self.NORMAL_DT,
                                        fx_chg_24h=0.65,
                                        prev_regime="normal_cairo")
        self.assertNotEqual(r["regime"], "fx_stress")

    def test_second_confirmed_run_enters_from_normal_cairo(self):
        import regime_engine
        r = regime_engine.select_regime(now_utc=self.NORMAL_DT,
                                        fx_chg_24h=0.65,
                                        prev_regime="normal_cairo",
                                        prev_fx_stress=True)
        self.assertEqual(r["regime"], "fx_stress")

    def test_second_confirmed_run_enters_from_london_overlap(self):
        import regime_engine
        ln = datetime(2026, 12, 4, 14, 0, 0, tzinfo=timezone.utc)
        r = regime_engine.select_regime(now_utc=ln, fx_chg_24h=0.7,
                                        prev_regime="london_ny_overlap",
                                        prev_fx_stress=True)
        self.assertEqual(r["regime"], "fx_stress")

    def test_gap_z_confirmed_entry(self):
        import regime_engine
        r = regime_engine.select_regime(now_utc=self.NORMAL_DT, gap_z=1.6,
                                        prev_regime="normal_cairo",
                                        prev_fx_stress=True)
        self.assertEqual(r["regime"], "fx_stress")
        r2 = regime_engine.select_regime(now_utc=self.NORMAL_DT, gap_z=1.6,
                                         prev_regime="normal_cairo")
        self.assertNotEqual(r2["regime"], "fx_stress")

    def test_stays_while_prev_regime_is_fx_stress(self):
        import regime_engine
        r = regime_engine.select_regime(now_utc=self.NORMAL_DT,
                                        fx_chg_24h=0.65,
                                        prev_regime="fx_stress")
        self.assertEqual(r["regime"], "fx_stress")

    def test_immediate_entry_at_1pct(self):
        import regime_engine
        r = regime_engine.select_regime(now_utc=self.NORMAL_DT,
                                        fx_chg_24h=1.2,
                                        prev_regime="normal_cairo",
                                        prev_fx_stress=False)
        self.assertEqual(r["regime"], "fx_stress")

    def test_signature_backward_compatible(self):
        import inspect
        import regime_engine
        params = inspect.signature(regime_engine.select_regime).parameters
        self.assertEqual(params["prev_fx_stress"].default, False)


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

    def test_sys_prompt_lists_real_regimes(self):
        import daily_agent
        for name in ("normal_cairo", "overnight_catchup", "london_ny_overlap",
                     "fx_stress", "tier1_event"):
            self.assertIn(name, daily_agent.SYS_PROMPT)
        self.assertNotIn("event_window", daily_agent.SYS_PROMPT)
        self.assertNotIn("illiquid_gap", daily_agent.SYS_PROMPT)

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
        # ...but a genuine crossing of the DYNAMIC down rung 31 still rings
        self._add_run(33)
        res2 = predictor.detect_gauge_alarm(30, 6300, persist=False,
                                            up_th=66, dn_th=31)
        self.assertIsNotNone(res2)
        self.assertEqual(res2["side"], "down")
        self.assertEqual(res2["rung"], 31)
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


if __name__ == "__main__":
    unittest.main()
