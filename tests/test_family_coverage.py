"""Verify the matching gate distinguishes feasible designs and hard exclusions."""

import importlib
from collections import Counter

import pytest


@pytest.fixture
def matcher(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend("scripts")
    module = importlib.import_module("match_family_coverage")
    monkeypatch.setattr(module, "ROOT", tmp_path)
    return module


def fixture():
    plan = {
        "labels_per_arm": 6,
        "narrow_families": 2,
        "broad_families": 6,
        "roles": {"after_detour": 4, "before_irreversible_push": 2},
        "matching": {
            "distance_gap": 2,
            "prompt_gap": 64,
            "prompt_relative_gap": 0.25,
            "remaining_actions_gap": 4,
            "total_prompt_relative_gap": 0.05,
            "seconds": 10,
        },
    }
    rows = []
    for family in range(6):
        for action, role in [
            ("U", "after_detour"),
            ("D", "after_detour"),
            ("R", "before_irreversible_push"),
        ]:
            rows.append(
                {
                    "id": len(rows),
                    "family": str(family),
                    "distance": 5,
                    "remaining": 30,
                    "roles": [role],
                    "example": {"action": action, "prompt_length": 100},
                }
            )
    return rows, plan


def test_feasible_family_coverage_and_unique_role_assignment(matcher):
    rows, plan = fixture()
    report = matcher.match(rows, plan)
    assert report["accepted"]
    pairs = report["pairings"]
    assert len({p["narrow_id"] for p in pairs}) == 6
    assert len({p["broad_id"] for p in pairs}) == 6
    assert sorted(Counter(rows[p["narrow_id"]]["family"] for p in pairs).values()) == [3, 3]
    assert len({rows[p["broad_id"]]["family"] for p in pairs}) == 6
    assert Counter(p["role"] for p in pairs) == plan["roles"]
    assert report["length_gaps_sorted"] == [0] * 6


def test_too_few_families_stops_before_optimization(matcher):
    rows, plan = fixture()
    report = matcher.match(rows[:3], plan)
    assert not report["accepted"]
    assert report["solver_status"] == "necessary_family_count_failed"


def test_covariates_cannot_be_relaxed_to_fill_broad_arm(matcher):
    rows, plan = fixture()
    # Four families have one unique label each, but their actions differ from both
    # families capable of supplying three labels. Count alone is insufficient.
    rows = rows[:6] + [
        dict(rows[i], id=6 + k, example={"action": "L", "prompt_length": 100})
        for k, i in enumerate([6, 9, 12, 15])
    ]
    report = matcher.match(rows, plan)
    assert not report["accepted"] and report["solver_status"] == 2
