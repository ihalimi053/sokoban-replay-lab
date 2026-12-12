"""Provenance, exact residual distance, group membership and unfiltered sampling."""

import hashlib
import json
import random

import pytest

from sokoban.collection import draw, group_metrics, populations, summarize
from sokoban.corpus import family_id
from sokoban.policies import ScriptedPolicy
from sokoban.rollout import RolloutConfig, rollout

BOARD = "#########\n#@    $.#\n#########"


def parent() -> dict:
    return {
        "board": BOARD,
        "board_sha256": hashlib.sha256(BOARD.encode()).hexdigest(),
        "family": family_id(BOARD),
        "split": "train",
        "solution_length": 5,
    }


def test_strict_train_descendants_exact_distance_and_provenance() -> None:
    pools = populations([parent()])
    for d in (1, 2, 3, 4):
        row = pools[str(d)][0]
        assert row["remaining_distance"] == d and len(row["prefix"]) == 5 - d
        assert row["split"] == "train" and row["family"] == parent()["family"]
        assert row["origin"] == parent()["board_sha256"] and row["board"] != BOARD
    with pytest.raises(ValueError, match="training"):
        populations([{**parent(), "split": "validation"}])


def test_duplicate_draws_are_retained_with_explicit_entry_and_board_probabilities() -> None:
    item = populations([parent()])["2"][0]
    pool = [item, dict(item)]
    rows = [draw(pool, random.Random(i), 0.25) for i in range(12)]
    assert all(r["mixture_entry_probability"] == 0.125 for r in rows)
    assert all(r["conditional_entry_probability"] == 0.5 for r in rows)
    assert all(r["board_probability_in_stratum_mixture"] == 0.25 for r in rows)
    assert {r["population_index"] for r in rows} == {0, 1}


def trajectory(actions: str) -> dict:
    return json.loads(
        rollout(BOARD, ScriptedPolicy(actions), RolloutConfig(action_budget=12)).to_json()
    )


def test_terminal_comparison_differs_from_penalty_only_and_zero_groups() -> None:
    solved = trajectory("RRRRR")
    blocked = trajectory("U" * 12)
    walking = trajectory("RL" * 6)
    mixed = group_metrics([solved, blocked], [2.0, 3.0])
    assert mixed["mixed_terminal"] and not mixed["penalty_only_variable"]
    assert group_metrics([blocked, walking], [1.0, 1.0])["penalty_only_variable"]
    zero = group_metrics([solved, solved], [1.0, 1.0])
    assert zero["zero_variance"] and not zero["mixed_terminal"]
    four = group_metrics([solved, blocked, walking, solved], [1.0] * 4)
    assert four["solves"] == 2 and four["unique_action_sequences"] == 3
    summary = summarize([{"start": {"stratum": "2"}, "metrics": mixed}])
    assert summary["useful_groups_per_minute"] == 12
    assert summary["useful_groups_per_1000_tokens"] == 1000 / (5 + 12)
    with pytest.raises(ValueError):
        group_metrics([solved], [1.0])
    with pytest.raises(ValueError, match="starting"):
        group_metrics([solved, {**blocked, "initial_board": "different"}], [1.0, 1.0])


def test_gate_handles_zero_baseline_population_cost_and_ties() -> None:
    from pathlib import Path

    from sokoban.collection import decision

    gate = json.loads(Path("configs/collection-study-v1.json").read_text())["decision_gate"]
    base = {"mixed_groups": 0, "useful_groups_per_1000_tokens": 0, "useful_groups_per_minute": 0}
    better = {"mixed_groups": 4, "useful_groups_per_1000_tokens": 4, "useful_groups_per_minute": 2}
    summary = {
        "arms": {"initial_group2": base, "initial_group4": base, "intermediate_group2": better},
        "mixed_parent_counts": {"initial_group4": 0, "intermediate_group2": 4},
        "mixed_strata": {"initial_group4": [], "intermediate_group2": ["1", "2"]},
    }
    assert decision(summary, gate)["selected"] == "intermediate_group2"
    summary["mixed_strata"]["intermediate_group2"] = ["1"]
    assert decision(summary, gate)["selected"] is None
    summary["mixed_strata"]["intermediate_group2"] = ["1", "2"]
    summary["arms"]["initial_group4"] = better
    summary["mixed_parent_counts"]["initial_group4"] = 4
    assert decision(summary, gate)["tie"] and decision(summary, gate)["selected"] is None
    row = {
        "start": {"stratum": "2"},
        "metrics": group_metrics([trajectory("RRRRR"), trajectory("U" * 12)], [2.0, 3.0]),
    }
    assert summarize([row], prep_seconds=5)["useful_groups_per_minute"] == 6
