"""Guard: the test suite must not write to live logs or waldotrader_data/.

Background (T-TRADER-TEST-EVENT-LEAK-1): module-scoped fixtures that run
scheduled_research.main() / ResearchLoop for real execute before the
function-scoped autouse redirects in conftest.py, so they appended fake
PROMOTE_OK / JOB_START events to logs/events.jsonl and activity.md.
screener/trend_finder also bound their archive paths at import time, so
the *_full / *_capped candidate files were overwritten with fixtures.

Design (bounded, no nested full-suite run): the end-to-end test re-runs only
the known leaking modules in a child pytest and compares sha256 of the live
files before and after. The other tests assert the redirection and the
archive-path resolution directly.
"""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

import logging_utils
import screener
import trend_finder

_REPO = Path(__file__).resolve().parent.parent
_RECURSION_GUARD = "WALDOTRADER_NO_LIVE_WRITES_CHILD"
_LEAKY_MODULES = [
    "tests/test_scheduled_research_phase5_retired.py",
    "tests/test_research_loop_per_candidate.py",
]


def _live_files() -> list[Path]:
    files = [_REPO / "logs" / "events.jsonl", _REPO / "logs" / "activity.md"]
    files += sorted((_REPO / "waldotrader_data").glob("*.json"))
    return files


def _digest_all() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for p in _live_files():
        out[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
    return out


def test_logging_paths_redirected_for_whole_session() -> None:
    assert logging_utils.EVENTS_PATH != _REPO / "logs" / "events.jsonl"
    assert logging_utils.ACTIVITY_LOG_PATH != _REPO / "logs" / "activity.md"
    assert not str(logging_utils.EVENTS_PATH).startswith(str(_REPO))


def test_screener_archives_honor_data_dir_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "redir"
    monkeypatch.setenv("WALDOTRADER_DATA_DIR", str(target))
    full = screener._archive_path(screener._CANDIDATES_FULL_OUT)
    capped = screener._archive_path(screener._CANDIDATES_CAPPED_OUT)
    assert full == target / "stable_candidates_full.json"
    assert capped == target / "stable_candidates_capped.json"
    assert target.is_dir()


def test_trend_archives_honor_data_dir_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "redir"
    monkeypatch.setenv("WALDOTRADER_DATA_DIR", str(target))
    assert trend_finder._archive_path(trend_finder._TREND_FULL_OUT) == target / "trend_candidates_full.json"
    assert trend_finder._archive_path(trend_finder._TREND_CAPPED_OUT) == target / "trend_candidates_capped.json"


def test_archive_path_defaults_to_repo_without_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WALDOTRADER_DATA_DIR", raising=False)
    assert screener._archive_path(screener._CANDIDATES_FULL_OUT) == screener._CANDIDATES_FULL_OUT
    assert trend_finder._archive_path(trend_finder._TREND_FULL_OUT) == trend_finder._TREND_FULL_OUT


@pytest.mark.skipif(os.environ.get(_RECURSION_GUARD) == "1", reason="child run; avoid recursion")
def test_leaky_modules_leave_live_files_byte_identical() -> None:
    before = _digest_all()
    env = {**os.environ, _RECURSION_GUARD: "1"}
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--tb=short", "-p", "no:cacheprovider", *_LEAKY_MODULES],
        cwd=_REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stdout[-1500:] + proc.stderr[-500:]
    after = _digest_all()
    changed = [k for k in before if before[k] != after[k]]
    assert not changed, f"live files modified by test run: {changed}"
