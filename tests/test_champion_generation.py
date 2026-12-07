"""TR-CHAMP-GEN-1: generation mismatch ignores stale intra scores; promote-only pin."""

from __future__ import annotations

import json

from research_loop import ResearchLoop
from strategies.champion_generation import (
    FAMILY_GENERATION,
    archive_filename,
    assign_stamp,
    canonical_family,
    champion_id,
    code_generation,
    family_label,
    format_champion_ref,
    generations_match,
    next_serial,
    stored_generation,
)


def test_unstamped_files_are_generation_1():
    assert stored_generation({}) == 1
    assert stored_generation({"composite_score": 8.97}) == 1
    assert stored_generation({"champion_generation": 2}) == 2


def test_meta_code_is_generation_2_after_split_cash():
    assert code_generation("meta") == 2
    assert code_generation("momentum") == 1
    assert not generations_match({"composite_score": 8.97}, "meta")
    assert generations_match({"champion_generation": 2}, "meta")
    assert generations_match({}, "momentum")


def test_intra_score_ignored_on_meta_generation_mismatch(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    (results / "current_champion_meta.json").write_text(
        json.dumps(
            {
                "strategy": "meta",
                "composite_score": 8.97,
                "run_id": "old_empty_cash",
            }
        )
    )
    loop = ResearchLoop(strategy_name="momentum", output_dir=results, reset_intra=False)
    assert loop._load_intra_champion_score("meta") == 0.0


def test_intra_score_used_when_generation_matches(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    (results / "current_champion_meta.json").write_text(
        json.dumps(
            {
                "strategy": "meta",
                "composite_score": 4.25,
                "champion_generation": FAMILY_GENERATION["meta"],
            }
        )
    )
    loop = ResearchLoop(strategy_name="momentum", output_dir=results, reset_intra=False)
    assert loop._load_intra_champion_score("meta") == 4.25


def test_reset_intra_flag_zeros_even_matching_generation(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    (results / "current_champion_meta.json").write_text(
        json.dumps(
            {
                "strategy": "meta",
                "composite_score": 4.25,
                "champion_generation": FAMILY_GENERATION["meta"],
            }
        )
    )
    loop = ResearchLoop(strategy_name="momentum", output_dir=results, reset_intra=True)
    assert loop._load_intra_champion_score("meta") == 0.0


def test_promote_only_pin_restricts_election_to_pinned_family(tmp_path):
    """Updated to the election rule: a pin removes the other families from the field."""
    from research_loop import elect_live_champion

    results = tmp_path / "results"
    results.mkdir()
    (results / "current_champion.json").write_text(
        json.dumps({"strategy": "momentum", "composite_score": 200.0, "run_id": "live_mom"})
    )
    (results / "current_champion_momentum.json").write_text(
        json.dumps({"strategy": "momentum", "composite_score": 999.0, "run_id": "live_mom_better"})
    )
    outcome = elect_live_champion(results, promote_only="meta")
    assert outcome["promoted"] is False
    assert outcome["winner"] is None
    live = json.loads((results / "current_champion.json").read_text())
    assert live["composite_score"] == 200.0
    assert live["run_id"] == "live_mom"


def test_payload_stamps_champion_generation(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    loop = ResearchLoop(strategy_name="meta", output_dir=results)
    payload = loop._build_champion_payload(
        {
            "strategy": "meta",
            "sharpe": 0.5,
            "composite_score": 1.2,
            "meta_config": {"mr_min_ticket_frac": 0.05},
            "variant_config": {"changes": {}, "meta_config": {"mr_min_ticket_frac": 0.05}},
        }
    )
    assert payload["champion_generation"] == 2


def test_champion_id_is_family_formula_serial():
    assert champion_id("meta", 2, 17) == "Meta.2.17"
    assert champion_id("momentum", 1, 4) == "Momentum.1.4"
    assert champion_id("mean_reversion", 1, 2) == "MeanReversion.1.2"
    assert family_label("MeanReversion") == "MeanReversion"
    assert canonical_family("MeanReversion") == "mean_reversion"
    assert canonical_family("Momentum") == "momentum"
    x, y, cid = assign_stamp(None, "meta")
    assert (x, y, cid) == (2, 1, "Meta.2.1")
    prev = {"strategy": "meta", "champion_generation": 2, "champion_serial": 3}
    assert next_serial(prev, "meta") == 4
    old = {"strategy": "meta", "champion_generation": 1, "champion_serial": 40}
    assert next_serial(old, "meta") == 1
    assert archive_filename(old) == "Meta.1.40.json"


def test_format_champion_ref_prefers_stored_id():
    assert format_champion_ref({"champion_id": "Momentum.1.9", "strategy": "momentum"}) == "Momentum.1.9"
    assert format_champion_ref({"strategy": "mean_reversion"}) == "MeanReversion.1.0"


def test_intra_save_archives_previous_and_increments_y(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    (results / "current_champion_meta.json").write_text(
        json.dumps(
            {
                "strategy": "meta",
                "composite_score": 4.0,
                "champion_generation": 2,
                "champion_serial": 3,
                "champion_id": "Meta.2.3",
                "run_id": "old",
            }
        )
    )
    loop = ResearchLoop(strategy_name="momentum", output_dir=results)
    loop._update_intra_champion(
        {
            "strategy": "meta",
            "sharpe": 0.8,
            "composite_score": 5.0,
            "meta_config": {"mr_min_ticket_frac": 0.05},
            "variant_config": {"changes": {}},
            "run_id": "new",
        },
        strategy="meta",
    )
    archived = results / "champion_archive" / "Meta.2.3.json"
    assert archived.exists()
    live = json.loads((results / "current_champion_meta.json").read_text())
    assert live["champion_id"] == "Meta.2.4"
    assert live["champion_serial"] == 4
    assert live["champion_generation"] == 2
