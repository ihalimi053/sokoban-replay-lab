"""Train-only start-state populations and honest unfiltered group accounting."""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from typing import Any

from .engine import Game
from .solver import SearchBudget, solve


def board_hash(board: str) -> str:
    return hashlib.sha256(board.encode()).hexdigest()


def populations(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Canonical solver prefixes create start states, never sampled action suffixes."""
    initial: list[dict[str, Any]] = []
    buckets: dict[str, list[dict[str, Any]]] = {str(d): [] for d in (1, 2, 3, 4)}
    for record in records:
        if record["split"] != "train":
            raise ValueError("Only training parents may supply descendants")
        if board_hash(record["board"]) != record["board_sha256"]:
            raise ValueError("Parent hash mismatch")
        result = solve(record["board"], SearchBudget(2000, 4000, 80))
        if result.status != "solved" or result.actions is None:
            raise ValueError("Parent not solver-verified")
        length = len(result.actions)
        if length != record["solution_length"]:
            raise ValueError("Parent shortest distance mismatch")
        base = {"origin": record["board_sha256"], "family": record["family"], "split": "train"}
        if length <= 8:
            initial.append(
                {
                    **base,
                    "board": record["board"],
                    "state_sha256": board_hash(record["board"]),
                    "prefix": "",
                    "remaining_distance": length,
                    "stratum": "initial",
                }
            )
        # Restrict descendants to the same eligible parent population, isolating starts.
        if length > 8:
            continue
        for distance in (1, 2, 3, 4):
            if length <= distance:
                continue  # Strict intermediate state, not the parent or solved state.
            prefix = result.actions[: length - distance]
            game = Game(record["board"], 80)
            for action in prefix:
                if game.step(action).result not in ("moved", "pushed"):
                    raise RuntimeError("Illegal solver prefix")
            state = game.observe()
            verified = solve(state.board, SearchBudget(2000, 4000, 80))
            if (
                state.solved
                or state.deadlocked
                or verified.status != "solved"
                or verified.actions is None
                or len(verified.actions) != distance
            ):
                raise RuntimeError("Intermediate distance verification failed")
            buckets[str(distance)].append(
                {
                    **base,
                    "board": state.board,
                    "state_sha256": board_hash(state.board),
                    "prefix": prefix,
                    "remaining_distance": distance,
                    "stratum": str(distance),
                }
            )
    if not initial or any(not pool for pool in buckets.values()):
        raise ValueError("Empty start-state population")
    return {"initial": initial, **buckets}


def draw(
    pool: list[dict[str, Any]], rng: random.Random, stratum_probability: float
) -> dict[str, Any]:
    """IID with replacement: duplicate starts/outcomes are retained, never rejection sampled."""
    if not pool or not 0 < stratum_probability <= 1:
        raise ValueError("Invalid sampling population")
    index = rng.randrange(len(pool))
    item = pool[index]
    board_count = sum(r["state_sha256"] == item["state_sha256"] for r in pool)
    return {
        **item,
        "population_index": index,
        "population_size": len(pool),
        "conditional_entry_probability": 1 / len(pool),
        "mixture_entry_probability": stratum_probability / len(pool),
        "conditional_board_probability": board_count / len(pool),
        "board_probability_in_stratum_mixture": stratum_probability * board_count / len(pool),
        "stratum_allocation_fraction": stratum_probability,
    }


def group_metrics(trajectories: list[dict[str, Any]], seconds: list[float]) -> dict[str, Any]:
    if len(trajectories) not in (2, 4) or len(seconds) != len(trajectories):
        raise ValueError("Groups require exactly two or four complete members")
    if any(t["initial_board"] != trajectories[0]["initial_board"] for t in trajectories):
        raise ValueError("Mixed starting states within group")
    rewards = [t["total_reward"] for t in trajectories]
    mean = sum(rewards) / len(rewards)
    variance = sum((r - mean) ** 2 for r in rewards) / len(rewards)
    solves = sum(t["solved"] for t in trajectories)
    mixed = 0 < solves < len(trajectories)
    signatures = [tuple(turn["action"] for turn in t["turns"]) for t in trajectories]
    endpoints = [t["turns"][-1]["result"]["observation"]["board"] for t in trajectories]
    return {
        "members": len(trajectories),
        "solves": solves,
        "mixed_terminal": mixed,
        "discordant_terminal_pairs": solves * (len(trajectories) - solves),
        "both_or_all_solved": solves == len(trajectories),
        "reward_variance": variance,
        "penalty_only_variable": variance > 1e-12 and not mixed,
        "zero_variance": variance <= 1e-12,
        "generated_tokens": sum(t["output_tokens"] for t in trajectories),
        "rollout_seconds": sum(seconds),
        "unique_action_sequences": len(set(signatures)),
        "unique_endpoints": len(set(endpoints)),
        "truncations": sum(t["truncated"] for t in trajectories),
        "invalid_outputs": sum(x["invalid_output"] for t in trajectories for x in t["turns"]),
        "reward_components": {
            key: sum(turn["result"][key] for t in trajectories for turn in t["turns"])
            for key in ("attempt_cost", "invalid_cost", "deadlock_cost", "solve_bonus")
        },
    }


def summarize(groups: list[dict[str, Any]], prep_seconds: float = 0) -> dict[str, Any]:
    if not groups:
        raise ValueError("No complete groups")
    metrics = [g["metrics"] for g in groups]
    mixed = sum(m["mixed_terminal"] for m in metrics)
    tokens = sum(m["generated_tokens"] for m in metrics)
    seconds = sum(m["rollout_seconds"] for m in metrics)
    charged = seconds + prep_seconds
    return {
        "groups": len(groups),
        "trajectories": sum(m["members"] for m in metrics),
        "solves": sum(m["solves"] for m in metrics),
        "mixed_groups": mixed,
        "penalty_only_groups": sum(m["penalty_only_variable"] for m in metrics),
        "zero_variance_groups": sum(m["zero_variance"] for m in metrics),
        "mean_reward_variance": sum(m["reward_variance"] for m in metrics) / len(metrics),
        "generated_tokens": tokens,
        "rollout_seconds": seconds,
        "preprocessing_charge_seconds": prep_seconds,
        "charged_seconds": charged,
        "useful_groups_per_minute": 60 * mixed / charged if charged else 0,
        "useful_groups_per_1000_tokens": 1000 * mixed / tokens if tokens else 0,
        "mean_unique_action_sequences": sum(m["unique_action_sequences"] for m in metrics)
        / len(metrics),
        "mean_unique_endpoints": sum(m["unique_endpoints"] for m in metrics) / len(metrics),
        "strata": dict(Counter(g["start"]["stratum"] for g in groups)),
    }


def decision(summary: dict[str, Any], gate: dict[str, Any]) -> dict[str, Any]:
    """Predeclared point-efficiency gate; no inference of robust learning benefit."""
    base = summary["arms"]["initial_group2"]
    candidates = []
    for name in ("initial_group4", "intermediate_group2"):
        arm = summary["arms"][name]
        token_rate, time_rate = (
            arm["useful_groups_per_1000_tokens"],
            arm["useful_groups_per_minute"],
        )
        conditions = {
            "mixed_groups": arm["mixed_groups"] >= gate["minimum_mixed_groups"],
            "distinct_parents": summary["mixed_parent_counts"][name]
            >= gate["minimum_unique_mixed_parents"],
            "strata": name != "intermediate_group2"
            or len(summary["mixed_strata"][name]) >= gate["minimum_intermediate_mixed_strata"],
            "tokens": token_rate > base["useful_groups_per_1000_tokens"]
            and token_rate
            >= gate["minimum_rate_ratio_tokens"] * base["useful_groups_per_1000_tokens"],
            "time": time_rate > base["useful_groups_per_minute"]
            and time_rate >= gate["minimum_rate_ratio_time"] * base["useful_groups_per_minute"],
        }
        candidates.append(
            {
                "arm": name,
                "conditions": conditions,
                "eligible": all(conditions.values()),
                "useful_groups_per_1000_tokens": token_rate,
            }
        )
    eligible = sorted(
        (c for c in candidates if c["eligible"]),
        key=lambda c: c["useful_groups_per_1000_tokens"],
        reverse=True,
    )
    tied = (
        len(eligible) > 1
        and abs(
            eligible[0]["useful_groups_per_1000_tokens"]
            - eligible[1]["useful_groups_per_1000_tokens"]
        )
        <= 1e-12
    )
    return {
        "candidates": candidates,
        "selected": eligible[0]["arm"] if eligible and not tied else None,
        "tie": tied,
        "zero_baseline_rule": "absolute minima and positive efficiency; no division by zero",
        "interpretation": "point-efficiency gate only; independent review before training",
    }
