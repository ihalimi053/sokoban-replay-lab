"""Paired fresh-reset supervision with unchanged production observations and targets."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from .policies import GenerationLimits, Message
from .reward import RewardAdapter, RewardConfig
from .rollout import RolloutConfig, observation_message
from .sft_data import SFTExample, TeacherPolicy, causal_parts


def reset_messages(board: str, baseline: dict[str, Any]) -> tuple[Message, ...]:
    c = RolloutConfig(**baseline["rollout"])
    env = RewardAdapter(board, c.action_budget, RewardConfig(**baseline["rewards"]))
    if env.game.observe().solved:
        raise ValueError("A solved state needs no supervised action")
    return (Message("system", baseline["system_prompt"]), observation_message(env, c, 0, 0))


def reset_example(
    original: SFTExample, board: str, tokenizer: Any, baseline: dict[str, Any]
) -> SFTExample:
    causal_parts(original)
    if original.turn <= 0:
        raise ValueError("Second pass contains intermediate states only")
    c = RolloutConfig(**baseline["rollout"])
    g = TeacherPolicy(original.action, tokenizer).generate(
        reset_messages(board, baseline),
        GenerationLimits(c.max_new_tokens, c.max_prompt_tokens, c.total_token_budget),
    )
    if g.completion_ids != original.input_ids[original.prompt_length :]:
        raise ValueError("Fresh reset changed the action/EOS labels")
    ids = g.prompt_ids + g.completion_ids
    result = replace(
        original,
        prompt=g.prompt,
        input_ids=ids,
        labels=(-100,) * len(g.prompt_ids) + g.completion_ids,
        prompt_length=len(g.prompt_ids),
    )
    causal_parts(result)
    return result


def batches(order: list[int], size: int) -> list[list[int]]:
    if size <= 0 or len(order) != len(set(order)):
        raise ValueError("Unique ordered examples and positive batch size required")
    return [order[i : i + size] for i in range(0, len(order), size)]
