"""T-TRADER-FULL-UNIVERSE-1: universe modes, backfill script, enable-script coverage gate.

No network: yfinance is faked, and the shell scripts run against temp dirs with
WALDOTRADER_SKIP_SYSTEMCTL=1, never against the live ~/.config.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pandas as pd
import pytest

import prepare
from scripts import backfill_5y

REPO = Path(__file__).resolve().parent.parent
SCRIPTS = REPO / "scripts"
CSV = "Date,Close\n2026-01-02,10.0\n2026-01-05,11.0\n"


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


@pytest.fixture
def universe(tmp_path, monkeypatch):
    """Fixture screener files + data dir; A,B,C,D members, E blackrock-only."""
    wd = tmp_path / "waldotrader_data"
    data = tmp_path / "data"
    data.mkdir()
    _write_json(wd / "index_members_cache.json",
                [{"symbol": s, "sector": "X"} for s in "ABCD"])
    _write_json(wd / "blackrock_sector_cache.json", {"D": {}, "E": {}})
    _write_json(wd / "stable_candidates_full.json", {"stocks": [{"symbol": "A"}, {"symbol": "B"}]})
    _write_json(wd / "trend_candidates_full.json", {"candidates": [{"symbol": "C"}, {"symbol": "B"}]})
    _write_json(wd / "stable_candidates.json", {"stocks": [{"symbol": "A"}]})
    _write_json(wd / "trend_candidates.json", {"candidates": [{"symbol": "C"}]})
    for s in "ABE":  # C and D have no cache
        (data / f"{s}_5y.csv").write_text(CSV)
    (data / "D_5y.csv").write_text("Date,Close\n")  # header only: not usable
    monkeypatch.setattr(prepare, "_SCREENED_DATA_DIR", wd)
    monkeypatch.setattr(prepare, "DATA_CACHE_DIR", data)
    monkeypatch.setattr(prepare, "_last_universe_line", None)
    monkeypatch.delenv(prepare.UNIVERSE_ENV, raising=False)
    return tmp_path


def test_default_is_capped_and_reads_live_files(universe):
    growth, stable = prepare.load_screened_tickers()
    assert growth == ["C"] and stable == ["A"]


def test_capped_explicit_same_as_default(universe, monkeypatch):
    monkeypatch.setenv(prepare.UNIVERSE_ENV, "capped")
    assert prepare.load_screened_tickers() == (["C"], ["A"])


def test_full_returns_cached_subset_of_every_scored_symbol(universe, monkeypatch):
    monkeypatch.setenv(prepare.UNIVERSE_ENV, "full")
    growth, stable = prepare.load_screened_tickers()
    assert sorted(set(growth) | set(stable)) == ["A", "B", "E"]  # C no file, D header-only


def test_screened_reads_full_candidate_archives(universe, monkeypatch):
    monkeypatch.setenv(prepare.UNIVERSE_ENV, "screened")
    growth, stable = prepare.load_screened_tickers()
    assert growth == ["B"] and stable == ["A", "B"]  # C uncached, dropped


def test_unknown_mode_fails_loudly(universe, monkeypatch):
    monkeypatch.setenv(prepare.UNIVERSE_ENV, "everything")
    with pytest.raises(ValueError, match="everything"):
        prepare.load_screened_tickers()


def test_uncached_symbols_skipped_with_counts_line(universe, monkeypatch, capsys):
    monkeypatch.setenv(prepare.UNIVERSE_ENV, "full")
    prepare.load_screened_tickers()
    out = capsys.readouterr().out
    assert "UNIVERSE mode=full universe=5 cached=3 skipped_no_5y_cache=2" in out
    prepare.load_screened_tickers()  # same counts: not repeated
    assert "UNIVERSE mode" not in capsys.readouterr().out


def test_uncapped_modes_never_touch_network(universe, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network used")
    monkeypatch.setattr(prepare.yf, "download", boom)
    for mode in ("full", "screened"):
        monkeypatch.setenv(prepare.UNIVERSE_ENV, mode)
        prepare.load_screened_tickers()


def test_research_loop_uses_cache_only_in_full_mode(universe, monkeypatch):
    import research_loop
    calls = []
    monkeypatch.setattr(research_loop, "download_data",
                        lambda tickers, **kw: calls.append(kw) or {})
    monkeypatch.setenv(prepare.UNIVERSE_ENV, "full")
    loop = research_loop.ResearchLoop.__new__(research_loop.ResearchLoop)
    loop.market_data = {}
    loop._load_market_data()
    assert calls == [{"cache_only": True}]


# ---------------------------------------------------------------- backfill

class FakeDownloader:
    """Mimics download_data's signature and records calls; writes the cache like it does."""

    def __init__(self, cache_dir: Path, empty: set[str] = frozenset()):
        self.cache_dir, self.empty, self.calls = cache_dir, set(empty), []

    def __call__(self, tickers, period="5y", **kw):
        self.calls.append(list(tickers))
        out = {}
        for t in tickers:
            if t in self.empty:
                continue
            (self.cache_dir / f"{t}_{period}.csv").write_text(CSV)
            out[t] = pd.DataFrame({"Close": [1.0]})
        return out


def test_backfill_fetches_only_missing_and_is_resumable(tmp_path):
    (tmp_path / "A_5y.csv").write_text(CSV)
    fake = FakeDownloader(tmp_path)
    s1 = backfill_5y.run_backfill(["A", "B", "C"], cache_dir=tmp_path, downloader=fake,
                                  pause=0, sleep=lambda _: None)
    assert fake.calls == [["B"], ["C"]]
    assert s1["cached_after"] == 3 and s1["coverage"] == 1.0
    fake.calls.clear()
    backfill_5y.run_backfill(["A", "B", "C"], cache_dir=tmp_path, downloader=fake,
                             pause=0, sleep=lambda _: None)
    assert fake.calls == []


def test_backfill_limit_and_failures_reported(tmp_path):
    fake = FakeDownloader(tmp_path, empty={"B"})
    s = backfill_5y.run_backfill(["A", "B", "C"], cache_dir=tmp_path, downloader=fake,
                                 pause=0, limit=2, sleep=lambda _: None)
    assert fake.calls == [["A"], ["B"]]
    assert s["failed"] == ["B"] and s["fetched"] == 1


def test_backfill_pauses_between_symbols(tmp_path):
    sleeps = []
    backfill_5y.run_backfill(["A", "B", "C"], cache_dir=tmp_path,
                             downloader=FakeDownloader(tmp_path), pause=2.5, sleep=sleeps.append)
    assert sleeps == [2.5, 2.5]


def test_backfill_dry_run_makes_no_call_and_writes_nothing(tmp_path):
    def boom(*a, **k):
        raise AssertionError("downloader called in dry run")
    s = backfill_5y.run_backfill(["A", "B"], cache_dir=tmp_path, downloader=boom, dry_run=True)
    assert s["planned"] == 2 and s["fetched"] == 0
    assert list(tmp_path.iterdir()) == []


def test_empty_yahoo_response_never_overwrites_nonempty_cache(tmp_path, monkeypatch):
    """Real prepare.download_data policy (keep_stale) through the backfill --refresh path."""
    monkeypatch.setattr(prepare, "DATA_CACHE_DIR", tmp_path)
    monkeypatch.setattr(prepare, "_FETCH_LOG_PATH", tmp_path / "fetch.jsonl")
    monkeypatch.setattr(prepare, "DATA_MAX_AGE_HOURS", 0)  # force the cache to count as stale
    monkeypatch.setattr(prepare.time, "sleep", lambda _: None)
    monkeypatch.setattr(prepare.yf, "download", lambda *a, **k: pd.DataFrame())
    cache = tmp_path / "A_5y.csv"
    cache.write_text(CSV)
    backfill_5y.run_backfill(["A"], cache_dir=tmp_path, refresh=True, pause=0,
                             sleep=lambda _: None)
    assert cache.read_text() == CSV


# ------------------------------------------------------------ enable/disable

def _run(script: str, tmp_path: Path, *args: str, repo: Path | None = None):
    env = {
        **os.environ,
        "WALDOTRADER_UNIT_DIR": str(tmp_path / "units"),
        "WALDOTRADER_REPO_DIR": str(repo or tmp_path),
        "WALDOTRADER_SKIP_SYSTEMCTL": "1",
        "HOME": str(tmp_path / "home"),
    }
    return subprocess.run(["bash", str(SCRIPTS / script), *args], env=env,
                          capture_output=True, text=True, timeout=60)


DROPIN = "units/waldotrader-research.service.d/fulluniverse.conf"


def test_enable_refuses_below_min_coverage_and_writes_nothing(universe):
    r = _run("enable_full_universe.sh", universe)  # 3 of 5 cached = 0.6 < 0.9
    assert r.returncode == 1 and "REFUSING" in r.stderr
    assert not (universe / DROPIN).exists()


def test_enable_installs_dropin_when_covered_and_is_idempotent(universe):
    r = _run("enable_full_universe.sh", universe, "--min-coverage", "0.5")
    assert r.returncode == 0, r.stderr
    body = (universe / DROPIN).read_text()
    assert "WALDO_TRADER_UNIVERSE=full" in body and "MemoryMax=8G" in body and "MemoryHigh=7G" in body
    assert _run("enable_full_universe.sh", universe, "--min-coverage", "0.5").returncode == 0
    assert (universe / DROPIN).read_text() == body


def test_disable_removes_dropin_and_is_idempotent(universe):
    _run("enable_full_universe.sh", universe, "--min-coverage", "0.5")
    assert (universe / DROPIN).exists()
    assert _run("disable_full_universe.sh", universe).returncode == 0
    assert not (universe / DROPIN).exists()
    assert _run("disable_full_universe.sh", universe).returncode == 0


def test_dropin_source_has_required_settings():
    body = (SCRIPTS / "waldotrader-research-fulluniverse.conf").read_text()
    for line in ("Environment=WALDO_TRADER_UNIVERSE=full", "MemoryHigh=7G", "MemoryMax=8G"):
        assert line in body
