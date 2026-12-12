import pytest

from sokoban.reward import RewardAdapter, RewardConfig

LEVEL = "#######\n#     #\n# @$ .#\n#     #\n#######"


def test_solve_bonus_once_and_final_attempt_precedence():
    env = RewardAdapter(LEVEL, 2)
    assert env.step("R").reward == -0.01
    final = env.step("R")
    assert final.reward == pytest.approx(0.99)
    assert final.observation.solved and not final.observation.truncated
    with pytest.raises(RuntimeError):
        env.step("R")
    env.reset()
    assert env.step("R").solve_bonus == 0


@pytest.mark.parametrize("action", ["", "Solved!", "RR", "U", "r"])
def test_invalid_strings_and_blocked_moves_are_costly_never_solve(action):
    env = RewardAdapter("#####\n#@$.#\n#####", 1)
    result = env.step(action)
    assert result.reward == pytest.approx(-0.06)
    assert result.solve_bonus == 0
    assert result.observation.truncated and not result.observation.solved


def test_partial_goal_and_reentry_never_pay_positive_reward():
    board = "########\n#      #\n# @$.  #\n#      #\n# $ .  #\n########"
    env = RewardAdapter(board, 30)
    results = [env.step(a) for a in "RURRDLULLDR"]
    assert results[0].observation.board.count("*") == 1
    assert results[-1].observation.board.count("*") == 1
    assert not any(r.observation.solved for r in results)
    assert all(r.reward <= 0 and r.solve_bonus == 0 for r in results)


def test_deadlock_once_per_episode_even_when_initially_deadlocked():
    env = RewardAdapter("#######\n# $@ .#\n#     #\n#######", 10)
    first = env.step("L")
    assert first.reward == pytest.approx(-1.01)
    assert first.deadlock_cost == -1
    assert env.step("U").deadlock_cost == 0
    env.reset()
    assert env.step("L").deadlock_cost == -1
    initial = RewardAdapter("######\n#$@ .#\n#    #\n######", 3)
    assert initial.step("?").deadlock_cost == -1
    assert initial.step("?").deadlock_cost == 0


def test_initial_solve_does_not_mint_rewards():
    env = RewardAdapter("#####\n#@ *#\n#####", 3)
    with pytest.raises(RuntimeError):
        env.step("R")


@pytest.mark.parametrize(
    "kwargs", [{"solve": float("nan")}, {"invalid": 0.5}, {"deadlock": True}, {"version": "shaped"}]
)
def test_reward_config_validation(kwargs):
    with pytest.raises(ValueError):
        RewardConfig(**kwargs)
