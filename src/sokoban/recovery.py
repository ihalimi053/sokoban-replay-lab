"""Posthoc action-distance and budget checks for replayed model episodes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .policies import Generation, GenerationLimits, Message, TokenLimit
from .reward import RewardAdapter
from .rollout import Trajectory, observation_message
from .sft_data import TeacherPolicy
from .solver import SearchResult


@dataclass(frozen=True)
class History:
    board: str
    actions_left: int
    output_used: int
    total_used: int
    messages: tuple[Message, ...]


def replay_histories(t: Trajectory, tokenizer: Any) -> list[History]:
    """Rebuild the exact conversation, including invalid outputs and result feedback."""
    env = RewardAdapter(t.initial_board, t.config.action_budget, t.reward_config)
    prefix = [Message("system", t.system_prompt)]
    output_used = total_used = 0
    histories = []
    for turn in (*t.turns, None):
        board = env.game.observe()
        messages = (*prefix, observation_message(env, t.config, output_used, total_used))
        histories.append(History(board.board, board.remaining, output_used, total_used, messages))
        if turn is None:
            break
        generation = turn.generation
        prompt = tokenizer.apply_chat_template(
            [asdict(message) for message in messages], tokenize=False, add_generation_prompt=True
        )
        ids = tuple(tokenizer.encode(prompt, add_special_tokens=False))
        visible = generation.completion_ids
        if visible and visible[-1] == tokenizer.eos_token_id:
            visible = visible[:-1]
        text = tokenizer.decode(
            visible, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        if (prompt, ids, text) != (generation.prompt, generation.prompt_ids, generation.text):
            raise ValueError("Saved output or history disagrees with the pinned tokenizer")
        obs = env.step(turn.action).observation
        if obs != turn.result.observation:
            raise ValueError("Observation disagrees with exact history replay")
        prefix = [
            *messages,
            Message("assistant", generation.text),
            Message("user", f"Action result: {obs.result}."),
        ]
        output_used += len(generation.completion_ids)
        total_used += len(ids) + len(generation.completion_ids)
    return histories


def distance(result: SearchResult) -> int | None:
    return len(result.actions) if result.actions is not None else None


def transition_kind(before: SearchResult, after: SearchResult, result: str) -> str:
    """An irreversible push needs proof, not a corner heuristic or a timeout."""
    d0, d1 = distance(before), distance(after)
    if d0 is None:
        return "unknown" if before.status == "search_budget_exhausted" else "already_unsolvable"
    if after.status == "proven_unsolvable" and result == "pushed":
        return "irreversible_push"
    if d1 is None:
        return "unknown"
    if d1 == d0 - 1:
        return "progress"
    if result in ("pushed", "moved"):
        return "detour"
    if d1 != d0:
        raise ValueError("An unsuccessful attempt changed the board distance")
    return "invalid_output" if result == "invalid_action" else "blocked"


def continuation(
    t: Trajectory, history: History, actions: str, tokenizer: Any
) -> tuple[str, Generation | None]:
    """Test this shortest path under the original remaining action and token budgets."""
    if not actions:
        return "already_solved", None
    if len(actions) > history.actions_left:
        return "action_budget", None
    env = RewardAdapter(history.board, history.actions_left, t.reward_config)
    c = t.config
    messages = list(history.messages)
    output_used, total_used = history.output_used, history.total_used
    teacher = TeacherPolicy(actions, tokenizer)
    first = None
    for action in actions:
        try:
            generation = teacher.generate(
                messages,
                GenerationLimits(
                    min(c.max_new_tokens, c.output_token_budget - output_used),
                    c.max_prompt_tokens,
                    c.total_token_budget - total_used,
                ),
            )
        except TokenLimit:
            return "token_budget_for_witness", None
        if first is None:
            first = generation
        output_used += len(generation.completion_ids)
        total_used += len(generation.prompt_ids) + len(generation.completion_ids)
        obs = env.step(action).observation
        if obs.result not in ("moved", "pushed"):
            raise ValueError("Solver witness includes an illegal move")
        if not obs.solved:
            messages.extend(
                (
                    Message("assistant", action),
                    Message("user", f"Action result: {obs.result}."),
                    observation_message(env, c, output_used, total_used),
                )
            )
    if not env.game.observe().solved:
        raise ValueError("Witness failed to solve")
    return "fits", first
