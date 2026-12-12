"""Multi-turn episodes, strict one-action parsing, full token/reward replay verification."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from math import isfinite

from .policies import Generation, GenerationLimits, Message, Policy, ScriptedPolicy, TokenLimit
from .reward import RewardAdapter, RewardConfig, RewardStep

SYSTEM_PROMPT = (
    "Play Sokoban. Move with U (up), D (down), L (left), R (right). "
    "# is wall, space is floor, . is goal, @ is player, $ is crate, "
    "+ is player on goal, * is crate on goal. Push one crate at a time; no pulling. "
    "Put every crate on a goal. Each reply must contain exactly one uppercase U, D, L, or R. "
    "Do not explain, output a sequence, or claim success. You receive the updated board "
    "and remaining budgets after every attempt."
)


@dataclass(frozen=True)
class RolloutConfig:
    action_budget: int = 40
    output_token_budget: int = 160
    max_new_tokens: int = 4
    max_prompt_tokens: int = 4096
    total_token_budget: int = 100000

    def __post_init__(self) -> None:
        if any(type(v) is not int or v <= 0 for v in asdict(self).values()):
            raise ValueError("Rollout budgets must be positive integers")


@dataclass(frozen=True)
class Turn:
    generation: Generation
    action: str
    invalid_output: bool
    result: RewardStep


@dataclass(frozen=True)
class Trajectory:
    version: int
    initial_board: str
    config: RolloutConfig
    reward_config: RewardConfig
    system_prompt: str
    turns: tuple[Turn, ...]
    solved: bool
    terminated: bool
    truncated: bool
    stop_reason: str
    total_reward: float
    prompt_tokens: int
    output_tokens: int
    replay_json: str

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, allow_nan=False)


def observation_message(
    adapter: RewardAdapter, config: RolloutConfig, output_used: int, total_used: int
) -> Message:
    o = adapter.game.observe()
    return Message(
        "user",
        f"Board:\n{o.board}\nRemaining actions: {o.remaining}\n"
        f"Remaining output tokens: {config.output_token_budget - output_used}\n"
        f"Remaining total tokens: {config.total_token_budget - total_used}\n"
        "Reply with one U/D/L/R.",
    )


def rollout(
    board: str,
    policy: Policy,
    config: RolloutConfig | None = None,
    reward_config: RewardConfig | None = None,
    system_prompt: str = SYSTEM_PROMPT,
) -> Trajectory:
    c = config if config is not None else RolloutConfig()
    rc = reward_config if reward_config is not None else RewardConfig()
    adapter = RewardAdapter(board, c.action_budget, rc)
    messages = [Message("system", system_prompt)]
    turns: list[Turn] = []
    prompt_used, output_used = 0, 0
    stop = "solved" if adapter.game.observe().solved else "action_budget"
    while not (adapter.game.observe().terminated or adapter.game.observe().truncated):
        output_left = c.output_token_budget - output_used
        total_left = c.total_token_budget - prompt_used - output_used
        if output_left <= 0 or total_left <= 0:
            stop = "output_token_budget" if output_left <= 0 else "total_token_budget"
            break
        messages.append(observation_message(adapter, c, output_used, prompt_used + output_used))
        limits = GenerationLimits(
            min(c.max_new_tokens, output_left), c.max_prompt_tokens, total_left
        )
        try:
            generation = policy.generate(tuple(messages), limits)
        except TokenLimit:
            stop = "prompt_or_total_token_budget"
            break
        if (
            len(generation.completion_ids) > limits.new_tokens
            or len(generation.prompt_ids) > limits.prompt_tokens
            or len(generation.prompt_ids) + len(generation.completion_ids) > total_left
        ):
            raise RuntimeError("Policy violated token budget; stop the run")
        if not isfinite(generation.seconds) or generation.seconds < 0:
            raise ValueError("Invalid generation timing")
        if any(
            type(t) is not int or t < 0 for t in generation.prompt_ids + generation.completion_ids
        ):
            raise ValueError("Token IDs must be nonnegative integers")
        prompt_used += len(generation.prompt_ids)
        output_used += len(generation.completion_ids)
        text = generation.text.strip()
        invalid = text not in ("U", "D", "L", "R")
        # No extraction of moves from prose, comma-separated lists, or success claims.
        action = "" if invalid else text
        result = adapter.step(action)
        turns.append(Turn(generation, action, invalid, result))
        messages.append(Message("assistant", generation.text))
        # Result feedback is a distinct environment message (never a model target).
        messages.append(Message("user", f"Action result: {result.observation.result}."))
        if result.observation.solved:
            stop = "solved"
    final = adapter.game.observe()
    return Trajectory(
        1,
        "\n".join(adapter.game.level.rows),
        c,
        rc,
        system_prompt,
        tuple(turns),
        final.solved,
        final.terminated,
        not final.solved,
        stop,
        sum(t.result.reward for t in turns),
        prompt_used,
        output_used,
        adapter.game.to_json(),
    )


class _RecordedPolicy:
    def __init__(self, generations: list[Generation]) -> None:
        self.generations = iter(generations)

    def generate(self, messages: object, limits: GenerationLimits) -> Generation:
        try:
            return next(self.generations)
        except StopIteration as error:
            raise TokenLimit("recorded_no_generation") from error


def verify_trajectory(text: str) -> Trajectory:
    """Re-run outputs through budgets/rewards/engine; reject modified verifiable fields.

    Token IDs/prompts are provenance supplied by a trusted policy. This CPU replay
    cannot prove model inference happened or authenticate tokenizer IDs/latency.
    """
    data = json.loads(text)
    generations = [
        Generation(
            t["generation"]["text"],
            t["generation"]["prompt"],
            tuple(t["generation"]["prompt_ids"]),
            tuple(t["generation"]["completion_ids"]),
            t["generation"]["seconds"],
        )
        for t in data["turns"]
    ]
    reconstructed = rollout(
        data["initial_board"],
        _RecordedPolicy(generations),
        RolloutConfig(**data["config"]),
        RewardConfig(**data["reward_config"]),
        data["system_prompt"],
    )
    if reconstructed.to_json() != json.dumps(data, sort_keys=True, allow_nan=False):
        raise ValueError("Trajectory does not match replayed rewards/budgets/engine")
    return reconstructed


# Keep the scripted adapter import exercised as a public convenience in CPU-only contexts.
__all__ = ["RolloutConfig", "Trajectory", "rollout", "verify_trajectory", "ScriptedPolicy"]
