"""Equal shortest moves, blocked detours, and irreversible failure regression cases."""

import json

from sokoban.collection import board_hash
from sokoban.memorization import Oracle, failure_report
from sokoban.policies import ScriptedPolicy
from sokoban.rollout import RolloutConfig, rollout


def test_all_equally_good_actions_are_credited() -> None:
    board = "#######\n#@    #\n#   $.#\n#     #\n#######"
    s = Oracle().score(board)
    assert s["complete"] and set(s["good_actions"]) == {"D", "R"}


def test_recoverable_deviation_is_not_called_an_irreversible_mistake() -> None:
    board = "######\n#@ $.#\n######"
    t = rollout(board, ScriptedPolicy("URR"), RolloutConfig(action_budget=3))
    report = failure_report(json.loads(t.to_json()), Oracle(), {board_hash(board)})
    assert report["solved"]
    assert report["first_nonoptimal_move"]["turn"] == 1
    assert report["first_proven_losing_move"] is None


def test_timeout_has_exact_board_and_budget_loss() -> None:
    board = "######\n#@ $.#\n######"
    t = rollout(board, ScriptedPolicy("UU"), RolloutConfig(action_budget=2))
    report = failure_report(json.loads(t.to_json()), Oracle(), {board_hash(board)})
    assert not report["solved"]
    assert report["first_nonoptimal_move"]["board_before"] == board
    assert report["first_proven_losing_move"]["turn"] == 1
    assert report["first_proven_losing_move"]["cause"] == "insufficient_actions"
