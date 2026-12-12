from dataclasses import replace

import pytest
from test_fresh_reset import Tokenizer

from sokoban.engine import Game
from sokoban.policies import Generation
from sokoban.recovery import continuation, replay_histories, transition_kind
from sokoban.rollout import RolloutConfig, rollout
from sokoban.sft_data import TeacherPolicy
from sokoban.solver import SearchBudget, solve

BOARD = "#######\n# @$ .#\n#######"


class TextTokenizer(Tokenizer):
    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


def test_detour_witness_keeps_original_history_and_remaining_budgets():
    tokenizer = TextTokenizer()
    config = RolloutConfig(action_budget=5, output_token_budget=10)
    t = rollout(BOARD, TeacherPolicy("LLLLL", tokenizer), config)
    histories = replay_histories(t, tokenizer)

    start, after = [solve(h.board) for h in histories[:2]]
    assert len(start.actions) == 2 and len(after.actions) == 3
    assert transition_kind(start, after, "moved") == "detour"
    status, next_move = continuation(t, histories[1], after.actions, tokenizer)
    assert status == "fits" and next_move.text == "R"
    assert next_move.prompt == t.turns[1].generation.prompt
    assert "assistant:L" in next_move.prompt and "Remaining actions: 4" in next_move.prompt
    assert continuation(t, replace(histories[1], actions_left=2), after.actions, tokenizer) == (
        "action_budget",
        None,
    )
    assert continuation(t, replace(histories[1], output_used=8), after.actions, tokenizer) == (
        "token_budget_for_witness",
        None,
    )


def test_replay_rejects_saved_history_that_lost_raw_invalid_output():
    tokenizer = TextTokenizer()
    t = rollout(BOARD, TeacherPolicy("xR", tokenizer), RolloutConfig(action_budget=2))
    prior_output = replay_histories(t, tokenizer)[1].messages[2]
    assert (prior_output.role, prior_output.content) == ("assistant", "x")
    bad = replace(t.turns[0], generation=Generation("x", "", (), (ord("x"), 999)))
    with pytest.raises(ValueError, match="history disagrees"):
        replay_histories(replace(t, turns=(bad, t.turns[1])), tokenizer)


def test_irreversible_push_needs_solver_proof():
    board = "######\n#    #\n# .$@#\n#    #\n######"
    game = Game(board, 4)
    before = solve(board)
    next_state = game.step("L")
    assert next_state.solved
    assert transition_kind(before, solve(next_state.board), "pushed") == "progress"

    board = "######\n#   .#\n# $@ #\n#    #\n######"
    game = Game(board, 4)
    pushed = game.step("L")
    assert transition_kind(solve(board), solve(pushed.board), "pushed") == "irreversible_push"
    cut = solve(pushed.board, SearchBudget(max_expansions=0))
    assert transition_kind(solve(board), cut, "pushed") == "unknown"
