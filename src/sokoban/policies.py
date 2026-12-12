"""Policy boundary: observations in, unparsed model output and exact token spans out."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Message:
    role: str
    content: str


@dataclass(frozen=True)
class GenerationLimits:
    new_tokens: int
    prompt_tokens: int
    total_tokens: int


class TokenLimit(Exception):
    """No generation was executed because its input cannot fit a declared limit."""


@dataclass(frozen=True)
class Generation:
    text: str
    prompt: str
    prompt_ids: tuple[int, ...]
    completion_ids: tuple[int, ...]
    seconds: float = 0.0

    @property
    def model_token_mask(self) -> tuple[int, ...]:
        # Environment/system/user/prompt tokens never become model training targets.
        return (0,) * len(self.prompt_ids) + (1,) * len(self.completion_ids)


class Policy(Protocol):
    def generate(self, messages: Sequence[Message], limits: GenerationLimits) -> Generation: ...


def synthetic_generation(
    text: str, messages: Sequence[Message], limits: GenerationLimits
) -> Generation:
    """Test policies use Unicode codepoint tokens, not a claim of HF token equivalence."""
    prompt = "\n".join(f"{m.role}: {m.content}" for m in messages)
    prompt_ids = tuple(map(ord, prompt))
    completion_ids = tuple(map(ord, text))
    if (
        len(prompt_ids) > limits.prompt_tokens
        or len(prompt_ids) + len(completion_ids) > limits.total_tokens
    ):
        raise TokenLimit("prompt_or_total_tokens")
    if len(completion_ids) > limits.new_tokens:
        raise ValueError("Scripted output exceeds the supplied generation token cap")
    return Generation(text, prompt, prompt_ids, completion_ids)


class ScriptedPolicy:
    def __init__(self, outputs: Sequence[str]) -> None:
        self._outputs = iter(outputs)

    def generate(self, messages: Sequence[Message], limits: GenerationLimits) -> Generation:
        return synthetic_generation(next(self._outputs), messages, limits)


class RandomPolicy:
    def __init__(self, seed: int) -> None:
        self._rng = random.Random(seed)

    def generate(self, messages: Sequence[Message], limits: GenerationLimits) -> Generation:
        return synthetic_generation(self._rng.choice("UDLR"), messages, limits)
