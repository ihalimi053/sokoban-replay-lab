import importlib
from types import SimpleNamespace

import pytest

from sokoban.engine import Game
from sokoban.solver import SearchResult


@pytest.fixture
def diagnosis(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    return importlib.import_module("diagnose_transfer")


BOARD = "#######\n# @$ .#\n#######"


def test_progress_detour_and_attempt_cost_boundary(diagnosis):
    for action, result in [("R", "good_move"), ("L", "distance_detour"), ("D", "blocked")]:
        observation = Game(BOARD, 5).step(action)
        assert (
            diagnosis.consequence(BOARD, observation.board, 4, observation.result, action)["kind"]
            == result
        )
    assert (
        diagnosis.consequence(BOARD, BOARD, 1, "invalid_action", "")["kind"]
        == "loss_within_action_budget"
    )
    assert diagnosis.consequence(BOARD, BOARD, 4, "invalid_action", "")["kind"] == "invalid_output"


def test_bounded_search_cut_is_unknown(diagnosis, monkeypatch):
    monkeypatch.setattr(
        diagnosis,
        "search",
        lambda board: SearchResult("search_budget_exhausted", None, 0, 1, None, "max_expansions"),
    )
    assert diagnosis.consequence(BOARD, BOARD, 39, "blocked", "D")["kind"] == "unknown"


def test_divergence_detects_raw_token_budget_change_with_same_visible_move(diagnosis):
    observation = Game(BOARD, 5).step("R")

    def trajectory(tokens):
        return SimpleNamespace(
            initial_board=BOARD,
            turns=[
                SimpleNamespace(
                    action="R",
                    generation=SimpleNamespace(text="R", completion_ids=tokens),
                    result=SimpleNamespace(observation=observation),
                )
            ],
        )

    result = diagnosis.divergence(trajectory((82, 999)), trajectory((82, 10, 999)), "A", "B")
    assert result["turn"] == 1 and result["equivalent_good_moves"]
