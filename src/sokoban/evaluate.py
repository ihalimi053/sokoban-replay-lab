"""CPU baselines at equal action horizons; search assistance is labeled explicitly."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from .corpus import LevelRecord, load, sha256
from .engine import Game
from .solver import SearchBudget, solve


def wilson(successes: int, count: int) -> tuple[float, float]:
    if count == 0:
        return 0.0, 1.0
    z = 1.959963984540054
    p = successes / count
    denominator = 1 + z * z / count
    center = (p + z * z / (2 * count)) / denominator
    radius = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denominator
    return max(0.0, center - radius), min(1.0, center + radius)


@dataclass(frozen=True)
class Episode:
    level: str
    family: str
    split: str
    bucket: str
    policy: str
    seed: int | None
    action_budget: int
    actions: str
    solved: bool
    truncated: bool
    blocked_moves: int
    attempted_moves: int
    seconds: float
    search_status: str | None
    expanded: int | None
    replay_json: str


def episode(
    record: LevelRecord, *, policy: str, seed: int, action_budget: int, search_budget: SearchBudget
) -> Episode:
    if policy not in ("random", "classical_search"):
        raise ValueError("Unknown policy")
    game = Game(record.board, action_budget)
    started = time.perf_counter()
    search_status: str | None = None
    expanded: int | None = None
    moves = ""
    if policy == "classical_search":
        result = solve(
            record.board,
            SearchBudget(
                search_budget.max_expansions,
                search_budget.max_states,
                min(action_budget, search_budget.max_depth),
            ),
        )
        search_status, expanded = result.status, result.expanded
        moves = result.actions or ""
    else:
        # Stable per-level stream; changing record order does not change episodes.
        rng = random.Random(f"{seed}:{record.board_sha256}")
        moves = "".join(rng.choice("UDLR") for _ in range(action_budget))
    actions: list[str] = []
    blocked = 0
    for action in moves:
        if game.observe().terminated or game.observe().truncated:
            break
        state = game.step(action)
        actions.append(action)
        blocked += state.result == "blocked"
    elapsed = time.perf_counter() - started
    final = game.observe()
    replay_json = game.to_json()
    verified = Game.from_json(replay_json)
    if verified.observe() != final:
        raise RuntimeError("Baseline replay mismatch")
    return Episode(
        record.board_sha256,
        record.family,
        record.split,
        record.bucket,
        policy,
        seed if policy == "random" else None,
        action_budget,
        "".join(actions),
        final.solved,
        final.truncated,
        blocked,
        len(actions),
        elapsed,
        search_status,
        expanded,
        replay_json,
    )


def summarize(episodes: list[Episode]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, int | None, str, str], list[Episode]] = defaultdict(list)
    for item in episodes:
        grouped[item.policy, item.seed, item.split, "all"].append(item)
        grouped[item.policy, item.seed, item.split, item.bucket].append(item)
    results: list[dict[str, object]] = []
    for (policy, seed, split, bucket), group in grouped.items():
        solved = sum(e.solved for e in group)
        moves = sum(e.attempted_moves for e in group)
        solved_moves = [e.attempted_moves for e in group if e.solved]
        results.append(
            {
                "policy": policy,
                "seed": seed,
                "split": split,
                "bucket": bucket,
                "solved": solved,
                "count": len(group),
                "solve_rate": solved / len(group),
                "wilson_95": wilson(solved, len(group)),
                "truncated": sum(e.truncated for e in group),
                "blocked_moves": sum(e.blocked_moves for e in group),
                "attempted_moves": moves,
                "blocked_rate": sum(e.blocked_moves for e in group) / moves if moves else 0,
                "mean_moves_when_solved": (
                    sum(solved_moves) / len(solved_moves) if solved_moves else None
                ),
                "seconds": sum(e.seconds for e in group),
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate random and search-assisted CPU baselines"
    )
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "validation", "test"], default="test")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--action-budget", type=int, default=40)
    parser.add_argument("--max-expansions", type=int, default=600)
    parser.add_argument("--max-states", type=int, default=1500)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; baseline results are never overwritten")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds) or args.action_budget <= 0:
        parser.error("Require unique seeds and positive action budget")
    records = [r for r in load(args.corpus) if r.split == args.split]
    if not records:
        parser.error("Selected split is empty")
    budget = SearchBudget(args.max_expansions, args.max_states, args.action_budget)
    episodes: list[Episode] = []
    for record in records:
        episodes.append(
            episode(
                record,
                policy="classical_search",
                seed=0,
                action_budget=args.action_budget,
                search_budget=budget,
            )
        )
        for seed in args.seeds:
            episodes.append(
                episode(
                    record,
                    policy="random",
                    seed=seed,
                    action_budget=args.action_budget,
                    search_budget=budget,
                )
            )
    args.output.mkdir(parents=True)
    text = "".join(json.dumps(asdict(e), sort_keys=True) + "\n" for e in episodes)
    (args.output / "episodes.jsonl").write_text(text)
    report = {
        "status": "PARTIAL",
        "corpus_sha256": hashlib.sha256(args.corpus.read_bytes()).hexdigest(),
        "episodes_sha256": sha256(text),
        "action_budget": args.action_budget,
        "search_budget": asdict(budget),
        "seeds": args.seeds,
        "split": args.split,
        "summary": summarize(episodes),
        "limitations": [
            "classical baseline is explicitly search-assisted",
            "no token budget applies to CPU policies; future LLM budgets must be fixed",
            "corpus selected for solvability within same search cap",
            "Wilson intervals are per seed; no pooled independence claim",
            "timings exclude replay verification; no model or training results",
        ],
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "episodes": len(episodes),
                "summary": [r for r in report["summary"] if r["bucket"] == "all"],
            }
        )
    )


if __name__ == "__main__":
    main()
