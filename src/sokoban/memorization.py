"""Train-only eight-level selection, exact solver scoring, and failure diagnosis."""

from __future__ import annotations

from typing import Any

from .collection import board_hash
from .engine import Game
from .solver import SearchBudget, solve


def select_eight(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if any(r["split"] != "train" for r in records):
        raise ValueError("Training parents only")
    candidates = [r for r in records if 2 <= r["solution_length"] <= 8]
    selected: list[dict[str, Any]] = []
    for direction in "UDLR":
        for target in (3, 7):
            choices = [
                r
                for r in candidates
                if r["solution"][-1] == direction
                and r["family"] not in {s["family"] for s in selected}
            ]
            if not choices:
                raise ValueError("Insufficient distinct direction/layout strata")
            selected.append(
                min(choices, key=lambda r: (abs(r["solution_length"] - target), r["board_sha256"]))
            )
    return selected


class Oracle:
    """Scoring only: unknown search outcomes are never called mistakes/unsolvable."""

    def __init__(self) -> None:
        self.cache: dict[str, dict[str, Any]] = {}

    def distance(self, board: str) -> dict[str, Any]:
        if board not in self.cache:
            r = solve(board, SearchBudget(10000, 20000, 80))
            self.cache[board] = {
                "status": r.status,
                "reason": r.reason,
                "distance": len(r.actions) if r.actions is not None else None,
            }
        return self.cache[board]

    def score(self, board: str) -> dict[str, Any]:
        initial = self.distance(board)
        children = {}
        for action in "UDLR":
            g = Game(board, 1)
            o = g.step(action)
            children[action] = {"result": o.result, **self.distance(o.board)}
        d = initial["distance"]
        complete = initial["status"] != "search_budget_exhausted" and all(
            v["status"] != "search_budget_exhausted" for v in children.values()
        )
        return {
            **initial,
            "complete": complete,
            "children": children,
            "good_actions": [
                a for a, v in children.items() if d is not None and d > 0 and v["distance"] == d - 1
            ],
        }


def failure_report(t: dict[str, Any], oracle: Oracle, demo_boards: set[str]) -> dict[str, Any]:
    board = t["initial_board"]
    first_deviation = first_losing = first_unseen = None
    for i, turn in enumerate(t["turns"]):
        scored = oracle.score(board)
        after = turn["result"]["observation"]
        next_distance = oracle.distance(after["board"])
        if not scored["complete"]:
            raise RuntimeError("Incomplete shortest-distance scoring")
        good = turn["action"] in scored["good_actions"]
        detail = {
            "turn": i + 1,
            "board_before": board,
            "board_after": after["board"],
            "action": turn["action"],
            "raw_output": turn["generation"]["text"],
            "result": after["result"],
            "good_actions": scored["good_actions"],
            "distance_before": scored["distance"],
            "distance_after": next_distance,
            "remaining_actions": after["remaining"],
            "optimal": good,
            "before_in_demonstrations": board_hash(board) in demo_boards,
            "after_in_demonstrations": board_hash(after["board"]) in demo_boards,
        }
        if not good and first_deviation is None:
            first_deviation = detail
        if board_hash(after["board"]) not in demo_boards and first_unseen is None:
            first_unseen = detail
        losing = next_distance["status"] == "proven_unsolvable" or (
            next_distance["distance"] is not None and next_distance["distance"] > after["remaining"]
        )
        if losing and first_losing is None:
            first_losing = {
                **detail,
                "cause": "proven_unsolvable"
                if next_distance["status"] == "proven_unsolvable"
                else "insufficient_actions",
            }
        board = after["board"]
    return {
        "solved": t["solved"],
        "first_nonoptimal_move": first_deviation,
        "first_proven_losing_move": first_losing,
        "first_unseen_board": first_unseen,
        "interpretation": "a deviation can be recoverable; loss needs solver/budget proof",
    }
