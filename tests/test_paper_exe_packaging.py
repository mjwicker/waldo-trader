"""Cheap packaging guards for the paper-only Windows exe (TR-SHIP-EXE-1).

Does not run PyInstaller. Checks that the public entry cannot import
live-order paths and that the required disclaimer ships in the build
sources (entry, spec, workflow, README).
"""

from __future__ import annotations

import ast
from pathlib import Path

from paper_app import DISCLAIMER, PAPER_BANNER, main

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / "paper_app.py"
SPEC = ROOT / "waldotrader_paper.spec"
WORKFLOW = ROOT / ".github" / "workflows" / "windows-paper-exe.yml"
README = ROOT / "README.md"

LIVE_MODULES = (
    "live_executor",
    "alpaca_client",
    "manual_trade",
    "trading.live_record",
    "portfolio.weekly_rotation",
    "broker_mcp",
    "fetch_live_equity",
)

# Phrases required by TR-SHIP-EXE-1 / TR-LIVE-DESIGN-1.
DISCLAIMER_NEEDLES = (
    "can help and can lose money",
    "guarantees results",
    "you are responsible",
)


def _imported_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name)
                names.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
            names.add(node.module.split(".", 1)[0])
    return names


def test_entry_does_not_import_live_order_paths():
    imported = _imported_names(ENTRY)
    for forbidden in LIVE_MODULES:
        assert forbidden not in imported, f"paper_app imports {forbidden}"
        head = forbidden.split(".", 1)[0]
        assert head not in imported, f"paper_app imports package {head}"
    text = ENTRY.read_text(encoding="utf-8")
    assert "submit_order" not in text
    for forbidden in LIVE_MODULES:
        # Mentions in the "must never import" docstring are the guard, not a load.
        assert f"import {forbidden}" not in text
        assert f"from {forbidden}" not in text


def test_entry_is_stdlib_only():
    imported = _imported_names(ENTRY)
    allowed = {"argparse", "sys", "typing", "annotations", "__future__"}
    third_party = imported - allowed
    assert third_party == set(), f"unexpected imports: {sorted(third_party)}"


def test_disclaimer_text_in_entry_and_readme():
    for path in (ENTRY, README):
        text = path.read_text(encoding="utf-8").lower().replace("*", "")
        for needle in DISCLAIMER_NEEDLES:
            assert needle in text, f"{path.name} missing {needle!r}"


def test_disclaimer_printed_and_live_flags_refused(capsys):
    assert main(["disclaimer"]) == 0
    out = capsys.readouterr().out
    assert "can help and can lose money" in out
    assert "You are responsible" in out
    assert PAPER_BANNER in out
    assert DISCLAIMER.splitlines()[0] in out

    assert main(["--live"]) == 2
    err = capsys.readouterr().err
    assert "Refused" in err
    assert "paper-only" in err
    assert "can help and can lose money" in err


def test_spec_excludes_live_modules_and_secrets():
    text = SPEC.read_text(encoding="utf-8")
    for forbidden in LIVE_MODULES:
        assert f'"{forbidden}"' in text
    assert "alpaca.json" in text
    assert "paper_app.py" in text
    assert 'name="WaldoTrader-Paper"' in text
    assert "can help and can lose money" in text.lower()
    assert "no guaranteed results" in text.lower()


def test_workflow_is_windows_paper_only():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "windows-latest" in text
    assert "waldotrader_paper.spec" in text
    assert "WaldoTrader-Paper.exe" in text
    assert "alpaca.json" in text
    assert "can help and can lose money" in text.lower()
    assert "no guaranteed results" in text.lower()
    assert "the user is responsible" in text.lower()
    assert "do not send live orders" in text.lower()
    # Must not install the full product requirements (those pull alpaca-py).
    assert "requirements.txt" not in text
    assert "alpaca-py" not in text


def test_readme_points_at_paper_exe_and_stays_paper():
    text = README.read_text(encoding="utf-8")
    assert "WaldoTrader-Paper.exe" in text
    assert "paper_app.py" in text
    assert "paper trading only" in text.lower()
    assert "never commit real api keys" in text.lower()
