"""TR-RELIABILITY-CV-1: windowed profit-factor SNR (monthly and quarterly)."""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path

import pytest

from research.trade_profile import (
    _MIN_PF_STDEV,
    _MIN_SNR_WINDOWS,
    compute_windowed_pf_snr,
    compute_windowed_pf_snr_both,
    compute_windowed_pf_snr_from_backtest_json,
    load_trades_from_backtest_json,
    windowed_profit_factors,
)
from research_loop import (
    _composite_score,
    format_paper_ranking_lines,
    rank_paper_backtest_jsons,
    rank_paper_results,
)


def _sell(year: int, month: int, pnl: float, day: int = 15) -> dict:
    return {
        "symbol": "AAA",
        "action": "sell",
        "quantity": 1,
        "price": 10.0,
        "timestamp": datetime(year, month, day).isoformat(),
        "pnl": pnl,
        "reason": "t",
    }


def _months_with_pf(n: int, pf_fn, start: tuple[int, int] = (2020, 1)) -> list[dict]:
    """n calendar months, each with one win and one loss so PF is finite."""
    year, month = start
    trades: list[dict] = []
    for i in range(n):
        pf = float(pf_fn(i))
        # win=pf, loss=1 → PF = pf / 1
        trades.append(_sell(year, month, pf))
        trades.append(_sell(year, month, -1.0, day=16))
        month += 1
        if month > 12:
            month = 1
            year += 1
    return trades


class TestSkipGate:
    def test_empty_trades_skip_no_bonus(self):
        both = compute_windowed_pf_snr_both([])
        for grain in ("monthly", "quarterly"):
            row = both[grain]
            assert row["skipped"] is True
            assert row["snr"] is None
            assert row["snr"] != 1.0
            assert row["skip_reason"] == "no_trades"

    def test_one_or_two_bins_skip(self):
        one = _months_with_pf(1, lambda _i: 2.0)
        two = _months_with_pf(2, lambda _i: 2.0 + _i)
        for trades in (one, two):
            row = compute_windowed_pf_snr(trades, "month")
            assert row["skipped"] is True
            assert row["snr"] is None
            assert row["skip_reason"] == "too_few_windows"
            assert row["n_windows"] < _MIN_SNR_WINDOWS

    def test_nine_windows_still_skip(self):
        trades = _months_with_pf(9, lambda i: 1.5 + 0.1 * i)
        row = compute_windowed_pf_snr(trades, "month")
        assert row["skipped"] is True
        assert row["skip_reason"] == "too_few_windows"
        assert row["n_windows"] == 9

    def test_ten_windows_computes_finite_snr(self):
        trades = _months_with_pf(10, lambda i: 1.5 + 0.2 * i)
        row = compute_windowed_pf_snr(trades, "month")
        assert row["skipped"] is False
        assert row["skip_reason"] is None
        assert row["n_windows"] == 10
        assert row["snr"] is not None
        assert math.isfinite(row["snr"])
        assert row["stdev_pf"] >= _MIN_PF_STDEV
        assert row["snr"] == pytest.approx(row["mean_pf"] / row["stdev_pf"])


class TestNearZeroStdev:
    def test_identical_window_pf_skips_not_explodes(self):
        trades = _months_with_pf(12, lambda _i: 2.0)
        row = compute_windowed_pf_snr(trades, "month")
        assert row["skipped"] is True
        assert row["snr"] is None
        assert row["skip_reason"] == "near_zero_stdev"
        # Raw ratio would be inf / huge; we must not return that.
        assert row["snr"] != float("inf")

    def test_tiny_stdev_below_floor_skips(self):
        # PFs differ by 1e-12: stdev far below _MIN_PF_STDEV.
        trades = _months_with_pf(10, lambda i: 2.0 + i * 1e-12)
        row = compute_windowed_pf_snr(trades, "month")
        assert row["skipped"] is True
        assert row["snr"] is None
        assert row["skip_reason"] == "near_zero_stdev"


class TestMonthlyVsQuarterly:
    def test_twelve_months_quarterly_skips_monthly_reports(self):
        """12 monthly bins meet the gate; 4 quarters do not."""
        trades = _months_with_pf(12, lambda i: 1.2 + 0.15 * i)
        both = compute_windowed_pf_snr_both(trades)
        assert both["monthly"]["skipped"] is False
        assert both["monthly"]["n_windows"] == 12
        assert both["monthly"]["snr"] is not None
        assert both["quarterly"]["skipped"] is True
        assert both["quarterly"]["skip_reason"] == "too_few_windows"
        assert both["quarterly"]["n_windows"] == 4
        assert both["quarterly"]["snr"] is None

    def test_three_years_reports_both_grains(self):
        trades = _months_with_pf(36, lambda i: 1.1 + 0.05 * (i % 7))
        both = compute_windowed_pf_snr_both(trades)
        assert both["monthly"]["skipped"] is False
        assert both["monthly"]["n_windows"] == 36
        assert both["quarterly"]["skipped"] is False
        assert both["quarterly"]["n_windows"] == 12
        assert both["monthly"]["snr"] != both["quarterly"]["snr"]

    def test_empty_calendar_months_omitted_not_zero_filled(self):
        # Jan and Mar only: February is empty and must not count as PF=0.
        trades = [
            _sell(2020, 1, 2.0),
            _sell(2020, 1, -1.0, day=16),
            _sell(2020, 3, 4.0),
            _sell(2020, 3, -1.0, day=16),
        ]
        pfs = windowed_profit_factors(trades, "month")
        assert len(pfs) == 2
        assert 0.0 not in pfs
        row = compute_windowed_pf_snr(trades, "month")
        assert row["n_windows"] == 2
        assert row["skip_reason"] == "too_few_windows"


class TestInfAndEmptyWindows:
    def test_all_win_window_omitted_from_sample(self):
        # 10 mixed months plus one all-win month. Inf PF must not enter the mean.
        trades = _months_with_pf(10, lambda i: 1.4 + 0.1 * i)
        trades.append(_sell(2021, 1, 50.0))  # no loss in that month
        pfs = windowed_profit_factors(trades, "month")
        assert len(pfs) == 10
        assert all(math.isfinite(x) for x in pfs)

    def test_buys_only_is_no_finite_pf(self):
        trades = [
            {
                "symbol": "AAA",
                "action": "buy",
                "quantity": 1,
                "price": 10.0,
                "timestamp": datetime(2020, i, 1).isoformat(),
                "pnl": 0.0,
                "reason": "in",
            }
            for i in range(1, 13)
        ]
        row = compute_windowed_pf_snr(trades, "month")
        assert row["skipped"] is True
        assert row["skip_reason"] == "no_finite_window_pf"
        assert row["snr"] is None


class TestBacktestJsonPlumbing:
    def test_full_json_trades_drive_snr(self, tmp_path: Path):
        trades = _months_with_pf(12, lambda i: 1.3 + 0.2 * i)
        path = tmp_path / "backtest_keep.json"
        path.write_text(
            json.dumps(
                {
                    "run_id": "keep_1",
                    "status": "keep",
                    "composite_score": 4.0,
                    "trades": trades,
                }
            )
        )
        loaded = load_trades_from_backtest_json(path)
        assert len(loaded) == len(trades)
        both = compute_windowed_pf_snr_from_backtest_json(path)
        assert both["monthly"]["skipped"] is False
        assert both["path"] == str(path)

    def test_compact_index_without_trades_skips(self, tmp_path: Path):
        path = tmp_path / "index_row.json"
        path.write_text(
            json.dumps(
                {
                    "run_id": "compact",
                    "composite_score": 9.0,
                    "profit_factor": 2.5,
                    "trades_per_year": 400.0,
                }
            )
        )
        both = compute_windowed_pf_snr_from_backtest_json(path)
        assert both["monthly"]["snr"] is None
        assert both["monthly"]["skip_reason"] == "no_trades"
        assert both["quarterly"]["skip_reason"] == "no_trades"

    def test_unreadable_path_skips_logged(self, tmp_path: Path):
        missing = tmp_path / "nope.json"
        both = compute_windowed_pf_snr_from_backtest_json(missing)
        assert both["monthly"]["snr"] is None
        assert both["monthly"]["skipped"] is True


class TestPaperRanking:
    def test_sorts_by_composite_does_not_multiply_snr(self):
        low = {
            "run_id": "low",
            "status": "keep",
            "composite_score": 1.0,
            "trades": _months_with_pf(12, lambda i: 1.1 + 0.3 * i),
        }
        high = {
            "run_id": "high",
            "status": "keep",
            "composite_score": 5.0,
            "trades": _months_with_pf(12, lambda _i: 1.2 + 0.01),  # near-flat, may skip
        }
        ranked = rank_paper_results([low, high])
        assert [r["run_id"] for r in ranked] == ["high", "low"]
        assert ranked[0]["composite_score"] == 5.0
        assert ranked[1]["composite_score"] == 1.0
        # Live composite formula still ignores SNR.
        assert _composite_score(1.0, 0.0, 2.0) == pytest.approx(2.0)
        assert "snr" not in _composite_score.__code__.co_varnames

    def test_crash_rows_excluded_and_skip_printed(self):
        rows = [
            {"run_id": "ok", "status": "keep", "composite_score": 2.0, "trades": []},
            {
                "run_id": "boom",
                "status": "crash",
                "composite_score": 99.0,
                "trades": [],
            },
        ]
        ranked = rank_paper_results(rows)
        assert [r["run_id"] for r in ranked] == ["ok"]
        assert ranked[0]["pf_snr_monthly"] is None
        lines = format_paper_ranking_lines(ranked)
        assert any("SKIP(" in line for line in lines)
        assert all("99.0" not in line for line in lines)

    def test_rank_from_full_json_not_index(self, tmp_path: Path):
        trades = _months_with_pf(12, lambda i: 1.5 + 0.1 * i)
        keep = tmp_path / "backtest_a.json"
        keep.write_text(
            json.dumps(
                {
                    "run_id": "a",
                    "status": "keep",
                    "composite_score": 3.0,
                    "trades": trades,
                }
            )
        )
        ranked = rank_paper_backtest_jsons([keep])
        assert len(ranked) == 1
        assert ranked[0]["run_id"] == "a"
        assert ranked[0]["composite_score"] == 3.0
        assert ranked[0]["pf_snr_monthly"] is not None

    def test_rejected_trade_rate_over_sigma_not_used(self):
        trades = _months_with_pf(12, lambda i: 1.4 + 0.2 * i)
        row = compute_windowed_pf_snr(trades, "month")
        # Explicitly rejected formula would mix trade count with pnl sigma.
        pnls = [t["pnl"] for t in trades]
        mean_pnl = sum(pnls) / len(pnls)
        var = sum((p - mean_pnl) ** 2 for p in pnls) / (len(pnls) - 1)
        sigma = var ** 0.5
        rejected = (len(trades) / 1.0) / sigma
        assert row["snr"] != pytest.approx(rejected)
        assert row["snr"] == pytest.approx(row["mean_pf"] / row["stdev_pf"])
