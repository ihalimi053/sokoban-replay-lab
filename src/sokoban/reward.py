"""Versioned sparse rewards derived exclusively from reviewed engine observations."""

from dataclasses import dataclass
from math import isfinite

from .engine import Game, Observation


@dataclass(frozen=True)
class RewardConfig:
    version: str = "sparse-v1"
    solve: float = 1.0
    attempt: float = -0.01
    invalid: float = -0.05
    deadlock: float = -1.0

    def __post_init__(self) -> None:
        if self.version != "sparse-v1":
            raise ValueError("Unsupported reward version")
        values = (self.solve, self.attempt, self.invalid, self.deadlock)
        if any(type(v) not in (int, float) or not isfinite(v) for v in values):
            raise ValueError("Rewards must be finite numbers")
        if self.solve < 0 or any(v > 0 for v in values[1:]):
            raise ValueError("Solve bonus nonnegative; costs nonpositive")


@dataclass(frozen=True)
class RewardStep:
    observation: Observation
    reward: float
    solve_bonus: float
    attempt_cost: float
    invalid_cost: float
    deadlock_cost: float


class RewardAdapter:
    """Single-episode reward state; no progress shaping or repeated deadlock charge."""

    def __init__(self, board: str, max_steps: int, config: RewardConfig | None = None) -> None:
        self.game = Game(board, max_steps)
        self.config = config if config is not None else RewardConfig()
        self._deadlock_paid = False

    def reset(self) -> Observation:
        self._deadlock_paid = False
        return self.game.reset()

    def step(self, action: str) -> RewardStep:
        observation = self.game.step(action)
        c = self.config
        solve_bonus = c.solve if observation.solved else 0.0
        invalid_cost = c.invalid if observation.result in ("invalid_action", "blocked") else 0.0
        deadlock_cost = c.deadlock if observation.deadlocked and not self._deadlock_paid else 0.0
        self._deadlock_paid |= observation.deadlocked
        reward = solve_bonus + c.attempt + invalid_cost + deadlock_cost
        return RewardStep(observation, reward, solve_bonus, c.attempt, invalid_cost, deadlock_cost)
