"""Regression test for T-TRADER-VARIANT-GEN-KEY-1.

The Sunday research run calls CodingAgent.implement_parameters_level, which
rewrites parameter_v1_rsi_25.json. It used to write the bare ``take_profit``
fraction key (a dead key before v0.5.48), so every run dirtied the committed
file and failed test_rsi_25_variant_uses_canonical_take_profit_key. These tests
point VARIANTS_DIR at tmp_path so the real strategies/variants/ is never touched.
"""

import json
from pathlib import Path

import coding_agent

COMMITTED = Path(__file__).resolve().parent.parent / "strategies" / "variants" / "parameter_v1_rsi_25.json"


def _generate(tmp_path, monkeypatch) -> dict:
    monkeypatch.setattr(coding_agent, "VARIANTS_DIR", tmp_path)
    agent = coding_agent.CodingAgent()
    agent.implement_parameters_level("")
    return json.loads((tmp_path / "parameter_v1_rsi_25.json").read_text())


def test_generator_writes_canonical_take_profit_key(tmp_path, monkeypatch):
    generated = _generate(tmp_path, monkeypatch)
    assert "take_profit" not in generated["changes"]
    assert generated["changes"]["take_profit_percent"] == 10.0


def test_generated_rsi_25_matches_committed_file(tmp_path, monkeypatch):
    """Equality means a Sunday run leaves git clean for this file."""
    generated = _generate(tmp_path, monkeypatch)
    assert generated == json.loads(COMMITTED.read_text())
