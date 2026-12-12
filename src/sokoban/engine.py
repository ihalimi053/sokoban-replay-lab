"""Strict ASCII levels and deterministic, budgeted transitions."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass

Position = tuple[int, int]
DIRECTIONS: dict[str, Position] = {"U": (0, -1), "D": (0, 1), "L": (-1, 0), "R": (1, 0)}


def _add(a: Position, b: Position) -> Position:
    return a[0] + b[0], a[1] + b[1]


@dataclass(frozen=True)
class Board:
    """Validated starting level. Construct using parse(), not raw fields."""

    rows: tuple[str, ...]
    walls: frozenset[Position]
    goals: frozenset[Position]
    player: Position
    crates: frozenset[Position]

    @classmethod
    def parse(cls, text: str) -> Board:
        # Only remove one final line terminator; never strip meaningful spaces.
        rows = tuple(text.removesuffix("\n").split("\n"))
        if len(rows) < 3 or len(rows[0]) < 3 or any(len(r) != len(rows[0]) for r in rows):
            raise ValueError("Board must be rectangular and at least 3 by 3")
        if any(c not in "# .@$+*" for r in rows for c in r):
            raise ValueError("Unknown board symbol")
        if (any(c != "#" for c in rows[0] + rows[-1])
                or any(r[0] != "#" or r[-1] != "#" for r in rows)):
            raise ValueError("Board perimeter must consist of walls")
        walls, goals, crates, players = set(), set(), set(), []
        for y, row in enumerate(rows):
            for x, c in enumerate(row):
                p = (x, y)
                if c == "#":
                    walls.add(p)
                if c in ".+*":
                    goals.add(p)
                if c in "$*":
                    crates.add(p)
                if c in "@+":
                    players.append(p)
        if len(players) != 1:
            raise ValueError("Board must contain exactly one player")
        if not crates or len(crates) != len(goals):
            raise ValueError("Crate and goal counts must be equal and positive")
        return cls(rows, frozenset(walls), frozenset(goals), players[0], frozenset(crates))


@dataclass(frozen=True)
class Observation:
    board: str
    remaining: int
    result: str
    solved: bool
    terminated: bool
    truncated: bool
    deadlocked: bool


class Game:
    """Single fixed-level session. Deadlocks are flagged but do not end the episode.

    Invalid actions and blocked moves consume one attempt. Calls after solve or
    truncation raise without changing state. Reset has no randomness or seed.
    """

    def __init__(self, board: str, max_steps: int = 100) -> None:
        if type(max_steps) is not int or max_steps <= 0:
            raise ValueError("max_steps must be a positive integer")
        self.level = Board.parse(board)
        self.max_steps = max_steps
        self.reset()

    def reset(self) -> Observation:
        self._player = self.level.player
        self._crates = self.level.crates
        self._actions: list[str] = []
        self._history: list[Observation] = []
        return self.observe()

    def observe(self, result: str = "ready") -> Observation:
        rows = [list(row) for row in self.level.rows]
        for y, row in enumerate(rows):
            for x, _ in enumerate(row):
                p = (x, y)
                row[x] = "#" if p in self.level.walls else "." if p in self.level.goals else " "
                if p in self._crates:
                    row[x] = "*" if p in self.level.goals else "$"
                if p == self._player:
                    row[x] = "+" if p in self.level.goals else "@"
        solved = self._crates == self.level.goals
        remaining = self.max_steps - len(self._actions)
        deadlocked = any(
            p not in self.level.goals
            and any(_add(p, a) in self.level.walls and _add(p, b) in self.level.walls
                    for a, b in [((0, -1), (-1, 0)), ((0, -1), (1, 0)),
                                 ((0, 1), (-1, 0)), ((0, 1), (1, 0))])
            for p in self._crates
        )
        return Observation("\n".join("".join(r) for r in rows), remaining, result,
                           solved, solved, remaining == 0 and not solved, deadlocked)

    def step(self, action: str) -> Observation:
        current = self.observe()
        if current.terminated or current.truncated:
            raise RuntimeError("Episode finished; reset before stepping")
        if not isinstance(action, str):
            raise TypeError("action must be a string")
        result = "invalid_action"
        if action in DIRECTIONS:
            delta = DIRECTIONS[action]
            target = _add(self._player, delta)
            beyond = _add(target, delta)
            result = "blocked"
            if target not in self.level.walls:
                if target not in self._crates:
                    self._player = target
                    result = "moved"
                elif beyond not in self.level.walls and beyond not in self._crates:
                    self._crates = (self._crates - {target}) | {beyond}
                    self._player = target
                    result = "pushed"
        self._actions.append(action)
        observation = self.observe(result)
        self._history.append(observation)
        return observation

    def to_json(self) -> str:
        """Versioned replay record with every observed transition for verification."""
        return json.dumps({"version": 1, "initial": "\n".join(self.level.rows),
                           "max_steps": self.max_steps, "actions": self._actions,
                           "history": [asdict(o) for o in self._history]}, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> Game:
        """Re-execute the record and reject malformed or mismatching trajectories."""
        try:
            data = json.loads(text)
            if not isinstance(data, dict) or set(data) != {
                "version", "initial", "max_steps", "actions", "history"
            }:
                raise ValueError("Invalid replay fields")
            if type(data["version"]) is not int or data["version"] != 1:
                raise ValueError("Unsupported replay version")
            if not isinstance(data["initial"], str) or not isinstance(data["actions"], list):
                raise ValueError("Invalid replay types")
            game = cls(data["initial"], data["max_steps"])
            for action in data["actions"]:
                game.step(action)
            # JSON spelling distinguishes booleans and floats from integer counters.
            if game.to_json() != json.dumps(data, sort_keys=True):
                raise ValueError("Replay observations do not match engine")
            return game
        except (TypeError, KeyError, RuntimeError) as error:
            raise ValueError("Invalid replay") from error


def replay(board: str, actions: Iterable[str], max_steps: int = 100) -> Game:
    """Replay exactly the provided attempts; reject actions after episode end."""
    game = Game(board, max_steps)
    for action in actions:
        game.step(action)
    return game
