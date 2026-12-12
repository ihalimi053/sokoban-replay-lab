"""Bounded action-optimal BFS, using only reviewed engine transitions."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal

from .engine import Game, replay

Status = Literal["solved", "proven_unsolvable", "search_budget_exhausted"]


@dataclass(frozen=True)
class SearchBudget:
    max_expansions: int = 2000
    max_states: int = 4000
    max_depth: int = 80

    def __post_init__(self) -> None:
        for value in (self.max_expansions, self.max_states, self.max_depth):
            if type(value) is not int or value < 0:
                raise ValueError("Search limits must be nonnegative integers")
        if self.max_states < 1:
            raise ValueError("max_states must be at least one")


@dataclass(frozen=True)
class SearchResult:
    status: Status
    actions: str | None
    expanded: int
    discovered: int
    pushes: int | None
    reason: str


def verify_solution(board: str, actions: str) -> int:
    """Independently execute a solution from reset; fail closed on disagreement."""
    game = replay(board, actions, max_steps=max(1, len(actions)))
    if not game.observe().solved:
        raise RuntimeError("Solver returned a non-solving trajectory")
    # Serialize/re-execute too: all returned observations must agree.
    restored = Game.from_json(game.to_json())
    if not restored.observe().solved:
        raise RuntimeError("Solution replay mismatch")
    # A separate walk counts pushes without depending on BFS metadata.
    counter = Game(board, max_steps=max(1, len(actions)))
    return sum(counter.step(action).result == "pushed" for action in actions)


DEFAULT_BUDGET = SearchBudget()


def solve(board: str, budget: SearchBudget = DEFAULT_BUDGET) -> SearchResult:
    initial = Game(board, 1).observe()
    if initial.solved:
        return SearchResult("solved", "", 0, 1, verify_solution(board, ""), "initially_solved")
    if initial.deadlocked:
        return SearchResult("proven_unsolvable", None, 0, 1, None, "static_corner")
    # Keys include player, crates, walls and goals; no hidden policy/search state.
    parents: dict[str, tuple[str, str] | None] = {initial.board: None}
    queue = deque([(initial.board, 0)])
    expanded = 0
    depth_cut = False
    while queue:
        state, depth = queue.popleft()
        if depth >= budget.max_depth:
            depth_cut = True
            continue
        if expanded >= budget.max_expansions:
            return SearchResult(
                "search_budget_exhausted", None, expanded, len(parents), None, "max_expansions"
            )
        expanded += 1
        for action in "UDLR":
            game = Game(state, 1)
            next_state = game.step(action)
            if next_state.result == "blocked" or next_state.board in parents:
                continue
            if next_state.deadlocked:
                continue  # Sound proof only; no heuristic pruning.
            if len(parents) >= budget.max_states:
                return SearchResult(
                    "search_budget_exhausted", None, expanded, len(parents), None, "max_states"
                )
            parents[next_state.board] = (state, action)
            if next_state.solved:
                moves: list[str] = []
                cursor = next_state.board
                while (edge := parents[cursor]) is not None:
                    cursor, move = edge
                    moves.append(move)
                actions = "".join(reversed(moves))
                pushes = verify_solution(board, actions)
                return SearchResult(
                    "solved", actions, expanded, len(parents), pushes, "shortest_action_path"
                )
            queue.append((next_state.board, depth + 1))
    status: Status = "search_budget_exhausted" if depth_cut else "proven_unsolvable"
    return SearchResult(
        status,
        None,
        expanded,
        len(parents),
        None,
        "max_depth" if depth_cut else "reachable_graph_exhausted",
    )
