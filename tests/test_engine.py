import json
from itertools import product

import pytest

from sokoban import Board, Game, replay

LEVEL = "#######\n#     #\n# @$ .#\n#     #\n#######"


@pytest.mark.parametrize("board", [
    "", "###\n#@#\n###", "#####\n#@$.#\n####", "#####\n#@X.#\n#####",
    "#####\n# $.#\n#####", "######\n#@@$.#\n######", "######\n#@$$.#\n######",
    "#####\n#@$. \n#####", "#####\n#@$.#\n## ##", LEVEL + "\n\n", LEVEL + "\r\n",
])
def test_reject_malformed(board):
    with pytest.raises(ValueError):
        Board.parse(board)


def test_parse_composite_symbols_and_newline():
    board = Board.parse("#######\n#+$ * #\n#######\n")
    assert board.player == (1, 1)
    assert board.crates == {(2, 1), (4, 1)}
    assert board.goals == {(1, 1), (4, 1)}
    game = Game("#######\n#+$ * #\n#######\n")
    assert game.observe().board == "#######\n#+$ * #\n#######"


def test_walk_does_not_pull_and_reset():
    game = Game(LEVEL)
    assert game.step("L").result == "moved"
    assert game.observe().board.splitlines()[2][3] == "$"
    assert game.step("L").result == "blocked"
    assert game.reset() == Game(LEVEL).observe()
    assert json.loads(game.to_json())["actions"] == []


@pytest.mark.parametrize("action", ["U", "", "right", "r", "RR", " R", "☃"])
def test_invalid_or_blocked_attempts_consume_budget(action):
    game = Game("#####\n#@$.#\n#####", max_steps=2)
    initial = game.observe().board
    result = game.step(action)
    assert result.board == initial
    assert result.remaining == 1
    assert result.result == ("blocked" if action == "U" else "invalid_action")
    last = game.step(action)
    assert last.truncated and not last.terminated and not last.solved
    with pytest.raises(RuntimeError):
        game.step("R")
    assert game.observe().remaining == 0


def test_push_solve_on_final_attempt_and_no_repeated_solve():
    game = Game(LEVEL, 2)
    first = game.step("R")
    assert first.result == "pushed" and not first.solved
    last = game.step("R")
    assert last.board == "#######\n#     #\n#   @*#\n#     #\n#######"
    assert last.solved and last.terminated and not last.truncated
    assert last.remaining == 0
    with pytest.raises(RuntimeError):
        game.step("L")


@pytest.mark.parametrize("board", [
    "######\n#@$$.#\n# .  #\n######",
    "######\n#@$#.#\n######",
])
def test_push_blocked_by_crate_or_wall(board):
    game = Game(board)
    assert game.step("R").result == "blocked"
    assert game.observe().board == board


def test_goal_restored_when_player_and_crate_leave():
    game = Game("########\n# +*   #\n# $    #\n########")
    assert game.step("R").result == "pushed"
    assert game.observe().board.splitlines()[1] == "# .+$  #"
    game.step("U")
    game.step("L")
    assert game.observe().board.splitlines()[1] == "# +.$  #"


def test_corner_deadlock_and_goal_corner_exemption():
    game = Game("#######\n# $@ .#\n#     #\n#######")
    assert not game.observe().deadlocked
    assert game.step("L").deadlocked
    assert not game.observe().terminated
    assert not Game("#####\n#@ *#\n#####").observe().deadlocked
    assert Game("#####\n#@ *#\n#####").observe().solved


def test_initial_solved_cannot_step():
    game = Game("#####\n#@ *#\n#####")
    with pytest.raises(RuntimeError):
        game.step("R")


@pytest.mark.parametrize("budget", [0, -1, 1.5, True, "3"])
def test_reject_invalid_budget(budget):
    with pytest.raises(ValueError):
        Game(LEVEL, budget)


def test_serialization_replay_and_tamper_detection():
    game = replay(LEVEL, ["bad", "U", "D", "R", "R"])
    restored = Game.from_json(game.to_json())
    assert restored.to_json() == game.to_json()
    assert restored.observe().solved
    data = json.loads(game.to_json())
    data["history"][-1]["solved"] = False
    with pytest.raises(ValueError, match="match"):
        Game.from_json(json.dumps(data))
    game.reset()
    assert Game.from_json(game.to_json()).observe() == game.observe()


@pytest.mark.parametrize("record", ["null", "[]", "{}", "bad", '{"version": 2}'])
def test_bad_records(record):
    with pytest.raises(ValueError):
        Game.from_json(record)


def test_replay_rejects_extra_steps_and_wrong_action_type():
    with pytest.raises(RuntimeError):
        replay(LEVEL, "RRR")
    game = Game(LEVEL)
    with pytest.raises(TypeError):
        game.step(None)
    assert game.observe().remaining == 100


def test_exhaustive_short_trajectories_preserve_invariants_and_determinism():
    # All 625 four-attempt strings, including invalid actions.
    board = "########\n# .  . #\n# $$@  #\n#      #\n########"
    level = Board.parse(board)
    for actions in product("UDLR?", repeat=4):
        game = Game(board, 4)
        for action in actions:
            state = game.step(action)
            parsed = Board.parse(state.board)
            assert parsed.walls == level.walls
            assert parsed.goals == level.goals
            assert len(parsed.crates) == 2
            assert parsed.player not in parsed.crates | parsed.walls
            assert not (parsed.crates & parsed.walls)
            assert state.solved == (parsed.crates == parsed.goals)
        assert replay(board, actions, 4).to_json() == game.to_json()
        assert Game.from_json(game.to_json()).to_json() == game.to_json()


@pytest.mark.parametrize(("board", "action", "expected"), [
    ("#####\n# @ #\n# $ #\n# . #\n#####", "D", "#####\n#   #\n# @ #\n# * #\n#####"),
    ("#####\n# . #\n# $ #\n# @ #\n#####", "U", "#####\n# * #\n# @ #\n#   #\n#####"),
    ("######\n#.$@ #\n######", "L", "######\n#*@  #\n######"),
])
def test_push_directions(board, action, expected):
    game = Game(board)
    observation = game.step(action)
    assert observation.result == "pushed"
    assert observation.board == expected
    assert observation.solved


def test_sessions_are_isolated():
    first, second = Game(LEVEL), Game(LEVEL)
    first.step("R")
    assert second.observe().board == LEVEL
    first.reset()
    assert first.observe() == second.observe()


@pytest.mark.parametrize("field,value", [
    ("actions", [None]), ("actions", ["R", "R", "L"]),
    ("actions", "RR"), ("max_steps", 0), ("version", True),
    ("history", []), ("initial", 123),
])
def test_reject_corrupt_replay_fields(field, value):
    data = json.loads(replay(LEVEL, "R").to_json())
    data[field] = value
    with pytest.raises(ValueError):
        Game.from_json(json.dumps(data))


@pytest.mark.parametrize("counter", [True, 1.0])
def test_replay_counter_types_are_exact(counter):
    data = json.loads(replay(LEVEL, "R", max_steps=2).to_json())
    data["history"][0]["remaining"] = counter
    with pytest.raises(ValueError, match="match"):
        Game.from_json(json.dumps(data))


@pytest.mark.parametrize("board", [
    "######\n#$@ .#\n#    #\n######",
    "######\n#. @$#\n#    #\n######",
    "######\n#    #\n#$@ .#\n######",
    "######\n#    #\n#. @$#\n######",
])
def test_all_four_static_corner_orientations(board):
    state = Game(board).observe()
    assert state.deadlocked and not state.terminated and not state.truncated


def test_wall_edge_without_corner_is_not_reported_deadlocked():
    game = Game("#######\n# $ @.#\n#     #\n#######")
    assert not game.observe().deadlocked


@pytest.mark.parametrize("actions,budget", [("RR", 2), ("?U", 2)])
def test_reset_after_each_end_condition_clears_replay(actions, budget):
    game = replay(LEVEL, actions, budget)
    before = game.to_json()
    with pytest.raises(RuntimeError):
        game.step("R")
    assert game.to_json() == before
    game.reset()
    fresh = Game(LEVEL, budget)
    assert game.to_json() == fresh.to_json()
    assert game.step("R") == fresh.step("R")


@pytest.mark.parametrize("field,value", [
    ("solved", 0), ("terminated", 0), ("truncated", 0),
    ("deadlocked", 0), ("board", None), ("result", "solved"),
])
def test_replay_rejects_every_observation_field_tampering(field, value):
    data = json.loads(replay(LEVEL, "R").to_json())
    data["history"][0][field] = value
    with pytest.raises(ValueError, match="match"):
        Game.from_json(json.dumps(data))
