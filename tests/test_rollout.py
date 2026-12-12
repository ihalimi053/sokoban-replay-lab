import json
from dataclasses import replace

import pytest

from sokoban.policies import Generation, RandomPolicy, ScriptedPolicy
from sokoban.rollout import RolloutConfig, rollout, verify_trajectory

LEVEL = "#######\n#     #\n# @$ .#\n#     #\n#######"


def test_multiturn_reward_and_token_masks_full_replay():
    result = rollout(LEVEL, ScriptedPolicy(["R", "R"]), RolloutConfig(action_budget=2))
    assert result.solved and result.terminated and not result.truncated
    assert result.stop_reason == "solved" and result.total_reward == pytest.approx(0.98)
    assert "Action result: pushed" in result.turns[1].generation.prompt
    assert result.turns[1].generation.prompt.count("Board:") == 2
    for turn in result.turns:
        g = turn.generation
        assert g.model_token_mask == (0,) * len(g.prompt_ids) + (1,) * len(g.completion_ids)
    assert verify_trajectory(result.to_json()) == result


@pytest.mark.parametrize("output", ["RR", "R,D", "R R", "Solved!", "r", "", "<R>"])
def test_strict_output_parsing_no_extraction_or_false_solve(output):
    config = RolloutConfig(action_budget=1, max_new_tokens=20)
    result = rollout(LEVEL, ScriptedPolicy([output]), config)
    assert not result.solved and result.truncated and not result.terminated
    assert result.turns[0].invalid_output and result.turns[0].action == ""
    assert result.turns[0].result.observation.board == LEVEL
    assert result.total_reward == pytest.approx(-0.06)
    assert verify_trajectory(result.to_json()) == result


def test_whitespace_only_normalization():
    result = rollout(LEVEL, ScriptedPolicy([" R\n", "R"]), RolloutConfig(action_budget=2))
    assert result.solved and not result.turns[0].invalid_output


def test_output_token_cap_no_extra_generation_and_zero_token_output_bounded_by_actions():
    config = RolloutConfig(action_budget=3, output_token_budget=1, max_new_tokens=1)
    result = rollout(LEVEL, ScriptedPolicy(["R"]), config)
    assert result.stop_reason == "output_token_budget" and len(result.turns) == 1
    assert result.output_tokens == 1 and result.truncated and not result.terminated
    assert verify_trajectory(result.to_json()) == result
    empty = rollout(LEVEL, ScriptedPolicy([""] * 3), config)
    assert len(empty.turns) == 3 and empty.stop_reason == "action_budget"


@pytest.mark.parametrize(
    "config", [RolloutConfig(max_prompt_tokens=1), RolloutConfig(total_token_budget=1)]
)
def test_prompt_and_total_token_caps_do_not_attempt_a_move(config):
    result = rollout(LEVEL, ScriptedPolicy(["R"]), config)
    assert result.stop_reason == "prompt_or_total_token_budget"
    assert not result.turns and result.total_reward == 0
    assert result.truncated and not result.terminated
    assert verify_trajectory(result.to_json()) == result


def test_random_seed_and_session_reproducibility():
    c = RolloutConfig(action_budget=5)
    a = rollout(LEVEL, RandomPolicy(7), c)
    b = rollout(LEVEL, RandomPolicy(7), c)
    assert a == b
    assert verify_trajectory(a.to_json()) == a


@pytest.mark.parametrize(
    "field,value",
    [("total_reward", 999), ("solved", True), ("stop_reason", "solved"), ("output_tokens", 99)],
)
def test_replay_rejects_summary_tampering(field, value):
    record = json.loads(
        rollout(LEVEL, ScriptedPolicy(["R"]), RolloutConfig(action_budget=1)).to_json()
    )
    record[field] = value
    with pytest.raises(ValueError, match="replay"):
        verify_trajectory(json.dumps(record))


def test_replay_rejects_per_turn_reward_and_action_tampering():
    record = json.loads(
        rollout(LEVEL, ScriptedPolicy(["R"]), RolloutConfig(action_budget=1)).to_json()
    )
    record["turns"][0]["result"]["solve_bonus"] = 1
    with pytest.raises(ValueError):
        verify_trajectory(json.dumps(record))
    record["turns"][0]["action"] = "L"
    with pytest.raises(ValueError):
        verify_trajectory(json.dumps(record))


def test_policy_cannot_silently_exceed_caps():
    class BadPolicy:
        def generate(self, messages, limits):
            return Generation("R", "", (), (1,) * 100)

    with pytest.raises(RuntimeError, match="budget"):
        rollout(LEVEL, BadPolicy())


def test_initially_solved_no_generation():
    result = rollout("#####\n#@ *#\n#####", ScriptedPolicy([]))
    assert result.solved and not result.turns and result.total_reward == 0
    assert verify_trajectory(result.to_json()) == result


def test_budget_config_validation():
    for invalid in [0, -1, True, 1.5]:
        with pytest.raises(ValueError):
            replace(RolloutConfig(), action_budget=invalid)


def test_aggregate_input_tokens_count_each_full_prompt_and_stop_before_extra_attempt():
    wide = RolloutConfig(action_budget=3)
    full = rollout(LEVEL, ScriptedPolicy(["U", "U", "U"]), wide)
    first, second = full.turns[:2]
    # Each repeated prefill counts, including the retained assistant and feedback.
    cap = len(first.generation.prompt_ids) + len(first.generation.completion_ids)
    cap += len(second.generation.prompt_ids) + len(second.generation.completion_ids)
    bounded = rollout(
        LEVEL, ScriptedPolicy(["U", "U", "U"]), replace(wide, total_token_budget=cap)
    )
    assert len(bounded.turns) <= 2
    assert bounded.prompt_tokens + bounded.output_tokens <= cap
    assert bounded.truncated and not bounded.solved
    assert bounded.stop_reason in ("total_token_budget", "prompt_or_total_token_budget")
    assert verify_trajectory(bounded.to_json()) == bounded


@pytest.mark.parametrize("field", ["board", "remaining", "result", "deadlocked", "solved"])
def test_replay_rejects_per_turn_engine_observation_tampering(field):
    record = json.loads(
        rollout(LEVEL, ScriptedPolicy(["R"]), RolloutConfig(action_budget=1)).to_json()
    )
    observation = record["turns"][0]["result"]["observation"]
    value = observation[field]
    observation[field] = not value if isinstance(value, bool) else "tampered"
    with pytest.raises(ValueError, match="replay"):
        verify_trajectory(json.dumps(record))
