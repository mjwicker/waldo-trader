"""T-TRADER-RUNS-24-1: one 24-run schedule per strategy, validity-keyed champion bar.

Covers:
  * the sweep is seeded from the strategy's own intra champion (1 preserve + 8
    explore + 15 exploit), with exploit actually exploiting (the single-seed
    diversity guard does not downgrade it to explore);
  * validity key match: the stored score is the bar and the preserve slot is
    skipped (8 + 15);
  * validity key mismatch (scorer version, strategy code, universe, or a legacy
    unstamped file): the champion runs first as the preserve, its fresh score
    becomes the bar (the stale stored score is NOT used), and the file is
    re-stamped with the new key;
  * --reseed (run(reseed=True)) keeps the old per-seed schedule reachable.

The backtest engine is replaced by a deterministic function, so these tests
exercise the schedule and bar logic, not the engine.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

import research_loop
from research_loop import ResearchLoop

pytestmark = pytest.mark.full_schedule

CHAMP_PARAMS = {"fast_ma": 20, "slow_ma": 60, "momentum_period": 20, "min_momentum": 1.1}
UNIVERSE = (["SPY", "QQQ"], [])


def _bt_factory(preserve_sharpe: float, other_sharpe: float):
    """Fake engine: the unchanged champion params score preserve_sharpe, anything else other_sharpe."""

    def _fake(variant_config, market_data, run_id, walk_forward=False):
        payload = variant_config.get("meta_config") or variant_config.get("changes", {})
        is_preserve = payload == CHAMP_PARAMS or payload == _META_BASE
        return {
            "run_id": run_id,
            "strategy": variant_config.get("strategy", "unknown"),
            "params_hash": research_loop._hash_params(payload),
            "timestamp": "2026-10-16T00:00:00",
            "capital": 100000,
            "final_value": 101000,
            "total_return": 0.01,
            "sharpe": preserve_sharpe if is_preserve else other_sharpe,
            "max_drawdown": 5.0,
            "profit_factor": 1.5,
            "win_rate": 0.5,
            "num_trades": 30,
            "trades": [],
            "equity_curve": [100000.0],
            "equity_timestamps": [],
            "variant_config": variant_config,
            "status": "completed",
        }

    return _fake


_META_BASE: dict = {}


def _market_data():
    dates = pd.date_range("2024-01-01", periods=30, freq="D")
    prices = [100.0 + i * 0.3 for i in range(30)]
    df = pd.DataFrame(
        {"Open": prices, "High": prices, "Low": prices, "Close": prices,
         "Volume": [1_000_000] * 30, "Adj Close": prices},
        index=dates,
    )
    return {"SPY": df, "QQQ": df.copy()}


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv(research_loop.BT_WORKERS_ENV, "1")
    monkeypatch.setattr(research_loop, "load_screened_tickers", lambda: (list(UNIVERSE[0]), []))
    monkeypatch.setattr(ResearchLoop, "_log_to_wiki", lambda self, summary: None)
    monkeypatch.setattr(research_loop, "emit_event", lambda *a, **k: _EVENTS.append((a, k)))
    _EVENTS.clear()


_EVENTS: list = []


def _make_loop(tmp_path: Path, strategy="momentum") -> ResearchLoop:
    loop = ResearchLoop(strategy_name=strategy, runs=1, output_dir=tmp_path / "results")
    loop.session_id = "20261016"
    loop.market_data = _market_data()
    loop.trade_count_threshold = 10_000
    return loop


def _write_champion(loop: ResearchLoop, family="momentum", score=100.0, key="current", **extra) -> Path:
    data = {
        "strategy": family,
        "params": dict(CHAMP_PARAMS),
        "composite_score": score,
        "sharpe": 1.0,
        "run_id": "old_run",
        "champion_generation": 1 if family != "meta" else 2,
        "champion_serial": 3,
        "champion_id": ("Momentum.1.3" if family == "momentum" else "Meta.2.3"),
    }
    if key == "current":
        data["validity_key"] = loop._validity_key(family)
    elif key is not None:
        data["validity_key"] = key
    data.update(extra)
    path = loop._intra_champion_file(family)
    path.write_text(json.dumps(data))
    return path


def _record_modes(monkeypatch) -> list[tuple[str, str]]:
    modes: list[tuple[str, str]] = []
    orig = ResearchLoop._mutate_variant

    def wrapper(self, variant, iteration, variant_idx, champion_params, mode):
        modes.append((variant.get("name", ""), mode))
        return orig(self, variant, iteration, variant_idx, champion_params, mode)

    monkeypatch.setattr(ResearchLoop, "_mutate_variant", wrapper)
    return modes


def _max_score(summary) -> float:
    return max(r["composite_score"] for r in summary["all_results"] if r["status"] != "crash")


# ---------------------------------------------------------------------------
# key match: the stored score is the bar
# ---------------------------------------------------------------------------


def test_key_match_uses_stored_score_as_bar_and_skips_preserve(tmp_path, monkeypatch):
    monkeypatch.setattr(research_loop, "_run_real_backtest", _bt_factory(1.0, 2.0))
    loop = _make_loop(tmp_path)
    path = _write_champion(loop, score=100.0)  # far above anything the fake engine can score
    before = path.read_bytes()
    modes = _record_modes(monkeypatch)

    summary = loop.run()

    # 8 explore + 15 exploit, seeded only from the champion, preserve skipped.
    assert summary["preserve_first"] is False
    assert summary["total_runs"] == ResearchLoop._EXPLORE_RUNS + ResearchLoop._EXPLOIT_RUNS == 23
    assert {name for name, _ in modes} == {"momentum_champion"}
    assert [m for _, m in modes].count("preserve") == 0
    # Exploit stays exploit: the single-seed diversity guard must not downgrade it.
    assert [m for _, m in modes].count("explore") == 8
    assert [m for _, m in modes].count("exploit") == 15
    # No candidate beats the stored 100.0, so the file is untouched.
    assert _max_score(summary) < 100.0
    assert path.read_bytes() == before


def test_key_match_low_stored_score_is_beaten_and_new_champion_is_stamped(tmp_path, monkeypatch):
    monkeypatch.setattr(research_loop, "_run_real_backtest", _bt_factory(1.0, 2.0))
    loop = _make_loop(tmp_path)
    path = _write_champion(loop, score=0.0001)

    summary = loop.run()

    saved = json.loads(path.read_text())
    assert saved["composite_score"] == pytest.approx(_max_score(summary))
    assert saved["composite_score"] > 0.0001
    assert saved["params"] != CHAMP_PARAMS  # a mutated candidate won
    assert saved["champion_serial"] == 4  # evolved knobs: serial advances
    assert saved["validity_key"] == loop._validity_key("momentum")


# ---------------------------------------------------------------------------
# key mismatch: preserve re-scores, fresh score is the bar, key re-stamped
# ---------------------------------------------------------------------------


def test_key_mismatch_forces_preserve_rescore_and_restamps_key(tmp_path, monkeypatch):
    # Candidates all score below the champion itself, so only the re-stamp happens.
    monkeypatch.setattr(research_loop, "_run_real_backtest", _bt_factory(2.0, 0.5))
    loop = _make_loop(tmp_path)
    stale_key = dict(loop._validity_key("momentum"), scoring_version=0)
    path = _write_champion(loop, score=100.0, key=stale_key)
    modes = _record_modes(monkeypatch)

    summary = loop.run()

    assert summary["preserve_first"] is True
    assert summary["total_runs"] == 24
    assert [m for _, m in modes].count("preserve") == 1
    saved = json.loads(path.read_text())
    # The stale 100.0 never stood as the bar: the file now holds the fresh preserve score.
    preserve = next(r for r in summary["all_results"]
                    if r["variant_config"]["changes"] == CHAMP_PARAMS)
    assert saved["composite_score"] == pytest.approx(preserve["composite_score"])
    assert saved["composite_score"] < 100.0
    assert saved["validity_key"] == loop._validity_key("momentum")
    assert saved["params"] == CHAMP_PARAMS
    # A re-score is not an evolved-knobs promotion: identity is kept.
    assert saved["champion_serial"] == 3
    assert saved["champion_id"] == "Momentum.1.3"
    # The outgoing 100.0 file is archived, and the rescore is announced.
    archived = list((loop.output_dir / "champion_archive").glob("*.json"))
    assert archived and json.loads(archived[0].read_text())["composite_score"] == 100.0
    assert any(a and a[0] == "INTRA_CHAMPION_RESCORED" for a, _ in _EVENTS)


def test_key_mismatch_candidate_beating_fresh_preserve_is_promoted(tmp_path, monkeypatch):
    monkeypatch.setattr(research_loop, "_run_real_backtest", _bt_factory(1.0, 2.0))
    loop = _make_loop(tmp_path)
    stale_key = dict(loop._validity_key("momentum"), universe="not-the-current-universe")
    path = _write_champion(loop, score=100.0, key=stale_key)

    summary = loop.run()

    saved = json.loads(path.read_text())
    assert saved["composite_score"] == pytest.approx(_max_score(summary))
    assert saved["params"] != CHAMP_PARAMS
    assert saved["validity_key"] == loop._validity_key("momentum")
    assert saved["champion_serial"] == 4


def test_failed_preserve_leaves_champion_unpromoted(tmp_path, monkeypatch):
    monkeypatch.setattr(research_loop, "_run_real_backtest", _bt_factory(1.0, 2.0))
    real = research_loop.run_backtest_with_timeout

    def timing_out_preserve(variant_config, market_data, run_id, timeout=0):
        if variant_config.get("changes") == CHAMP_PARAMS:
            return {
                "run_id": run_id, "strategy": "momentum", "params_hash": "x",
                "timestamp": "2026-10-16T00:00:00", "status": "timeout", "error": "timed out",
            }, False
        return real(variant_config, market_data, run_id, timeout=timeout)

    monkeypatch.setattr(research_loop, "run_backtest_with_timeout", timing_out_preserve)
    loop = _make_loop(tmp_path)
    path = _write_champion(loop, score=100.0, key=None)  # legacy: unstamped
    before = path.read_bytes()

    summary = loop.run()

    assert summary["crash_count"] >= 1
    assert path.read_bytes() == before  # no bar, no promotion, no re-stamp


# ---------------------------------------------------------------------------
# what counts as a key difference
# ---------------------------------------------------------------------------


def test_every_key_component_and_legacy_files_force_a_preserve(tmp_path, monkeypatch):
    loop = _make_loop(tmp_path)
    _write_champion(loop, score=1.7)
    key_now = loop._validity_key("momentum")
    assert loop._resolve_champion_bar("momentum", key_now) == (1.7, False)

    # scorer version changed
    with monkeypatch.context() as m:
        m.setattr(research_loop, "SCORING_VERSION", research_loop.SCORING_VERSION + 1)
        assert loop._resolve_champion_bar("momentum", loop._validity_key("momentum")) == (None, True)

    # strategy code changed
    with monkeypatch.context() as m:
        m.setattr(ResearchLoop, "_strategy_code_hash", staticmethod(lambda family: "other"))
        assert loop._resolve_champion_bar("momentum", loop._validity_key("momentum")) == (None, True)

    # known universe changed (a symbol added)
    with monkeypatch.context() as m:
        m.setattr(research_loop, "load_screened_tickers", lambda: (["SPY", "QQQ", "IWM"], []))
        assert loop._resolve_champion_bar("momentum", loop._validity_key("momentum")) == (None, True)

    # legacy champion with no validity key at all
    _write_champion(loop, score=1.7, key=None)
    assert loop._resolve_champion_bar("momentum", loop._validity_key("momentum")) == (None, True)


def test_universe_fingerprint_follows_symbol_list_not_data_window(tmp_path, monkeypatch):
    loop = _make_loop(tmp_path)
    base = loop._universe_fingerprint()
    # A longer downloaded window (more rows) must not invalidate a score.
    longer = _market_data()
    longer["SPY"] = pd.concat([longer["SPY"], longer["SPY"].shift(30)])
    loop.market_data = longer
    assert loop._universe_fingerprint() == base
    # Order of the screened list is irrelevant; membership is not.
    monkeypatch.setattr(research_loop, "load_screened_tickers", lambda: (["QQQ", "SPY"], []))
    assert loop._universe_fingerprint() == base
    monkeypatch.setattr(research_loop, "load_screened_tickers", lambda: (["QQQ", "SPY", "IWM"], []))
    assert loop._universe_fingerprint() != base


# ---------------------------------------------------------------------------
# --reseed keeps the old per-seed schedule reachable
# ---------------------------------------------------------------------------


def test_reseed_runs_old_per_seed_schedule_over_seed_files(tmp_path, monkeypatch):
    monkeypatch.setattr(research_loop, "_run_real_backtest", _bt_factory(1.0, 2.0))
    variants_dir = tmp_path / "variants"
    variants_dir.mkdir()
    for n in ("a", "b"):
        (variants_dir / f"momentum_seed_{n}.json").write_text(json.dumps({
            "name": f"seed_{n}", "strategy": "momentum", "changes": dict(CHAMP_PARAMS, fast_ma=10 + len(n)),
        }))
    monkeypatch.setattr(research_loop, "VARIANTS_DIR", variants_dir)
    loop = _make_loop(tmp_path)
    _write_champion(loop, score=100.0)  # a champion exists but reseed must ignore it as the seed
    modes = _record_modes(monkeypatch)

    summary = loop.run(reseed=True)

    assert summary["reseed"] is True
    assert summary["variants_tested"] == 2
    assert summary["total_runs"] == 16  # 1 preserve + 5 explore + 10 exploit per seed
    assert {name for name, _ in modes} == {"seed_a", "seed_b"}


def test_cli_exposes_reseed_flag():
    import subprocess
    import sys

    out = subprocess.run(
        [sys.executable, "research_loop.py", "--help"],
        capture_output=True, text=True, cwd=Path(research_loop.__file__).parent, timeout=120,
    )
    assert out.returncode == 0
    assert "--reseed" in out.stdout


# ---------------------------------------------------------------------------
# meta shares the same rule
# ---------------------------------------------------------------------------


def test_meta_key_mismatch_runs_preserve_first_and_restamps(tmp_path, monkeypatch):
    from strategies.meta_config import default_meta_config, normalize_meta_config

    global _META_BASE
    _META_BASE = normalize_meta_config(default_meta_config())
    monkeypatch.setattr(research_loop, "_run_real_backtest", _bt_factory(2.0, 0.5))
    loop = _make_loop(tmp_path)
    stale = dict(loop._validity_key("meta"), code_hash="stale")
    path = _write_champion(loop, family="meta", score=100.0, key=stale, meta_config=_META_BASE, params={})

    summary = loop.run_meta()

    assert summary["preserve_first"] is True
    assert summary["total_runs"] == 24
    saved = json.loads(path.read_text())
    assert saved["composite_score"] < 100.0
    assert saved["validity_key"] == loop._validity_key("meta")
    assert saved["champion_serial"] == 3 and saved["champion_id"] == "Meta.2.3"


def test_meta_key_match_skips_preserve(tmp_path, monkeypatch):
    from strategies.meta_config import default_meta_config, normalize_meta_config

    global _META_BASE
    _META_BASE = normalize_meta_config(default_meta_config())
    monkeypatch.setattr(research_loop, "_run_real_backtest", _bt_factory(2.0, 0.5))
    loop = _make_loop(tmp_path)
    path = _write_champion(loop, family="meta", score=100.0, meta_config=_META_BASE, params={})
    before = path.read_bytes()

    summary = loop.run_meta()

    assert summary["preserve_first"] is False
    assert summary["total_runs"] == 23
    assert path.read_bytes() == before
