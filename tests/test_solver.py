import pytest

from sokoban import Game
from sokoban.solver import SearchBudget, solve, verify_solution

LEVEL = "#######\n#     #\n# @$ .#\n#     #\n#######"


def test_solver_action_optimal_replayed_solution():
    result = solve(LEVEL)
    assert result.status == "solved" and result.actions == "RR"
    assert result.pushes == 2
    assert verify_solution(LEVEL, result.actions) == 2


def test_initial_solve_and_corner_proof():
    assert solve("#####\n#@ *#\n#####", SearchBudget(0, 1, 0)).actions == ""
    result = solve("######\n#$@ .#\n#    #\n######", SearchBudget(0, 1, 0))
    assert result.status == "proven_unsolvable" and result.reason == "static_corner"


def test_full_reachable_graph_unsolvable_without_initial_corner():
    board = "#####\n# $@#\n# . #\n#####"
    assert not Game(board).observe().deadlocked
    result = solve(board)
    assert result.status == "proven_unsolvable"
    assert result.reason == "reachable_graph_exhausted"


@pytest.mark.parametrize(
    "budget,reason",
    [
        (SearchBudget(0, 100, 10), "max_expansions"),
        (SearchBudget(100, 1, 10), "max_states"),
        (SearchBudget(100, 100, 1), "max_depth"),
        (SearchBudget(100, 100, 0), "max_depth"),
    ],
)
def test_budget_is_never_unsolvable_proof(budget, reason):
    result = solve(LEVEL, budget)
    assert result.status == "search_budget_exhausted" and result.reason == reason
    assert result.actions is None
    assert result.discovered <= budget.max_states
    assert result.expanded <= budget.max_expansions


def test_final_depth_solution_and_determinism():
    budget = SearchBudget(100, 100, 2)
    assert solve(LEVEL, budget) == solve(LEVEL, budget)
    assert solve(LEVEL, budget).status == "solved"


@pytest.mark.parametrize(
    "kwargs", [{"max_states": 0}, {"max_depth": -1}, {"max_expansions": True}, {"max_depth": 1.5}]
)
def test_budget_validation(kwargs):
    with pytest.raises(ValueError):
        SearchBudget(**kwargs)


def test_solution_verification_rejects_false_solution():
    with pytest.raises(RuntimeError):
        verify_solution(LEVEL, "R")
    with pytest.raises(RuntimeError):
        verify_solution(LEVEL, "RRR")
