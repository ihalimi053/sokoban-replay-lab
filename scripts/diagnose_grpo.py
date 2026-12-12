"""CPU-only train-split and saved-rollout signal audit; never reads held-out boards."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from sokoban.engine import Board
from sokoban.model_baseline import digest, source_fingerprints
from sokoban.rollout import verify_trajectory
from sokoban.sft_data import train_records
from sokoban.solver import SearchBudget, solve


def diagnose(corpus: Path, run: Path) -> dict[str, Any]:
    records = train_records(corpus)
    origins = {r["board_sha256"]: r for r in records}
    budget = SearchBudget(2000, 4000, 80)
    cache: dict[str, dict[str, Any]] = {}

    def distance(board: str) -> dict[str, Any]:
        if board not in cache:
            result = solve(board, budget)
            cache[board] = {
                "status": result.status,
                "reason": result.reason,
                "distance": len(result.actions) if result.actions is not None else None,
                "pushes": result.pushes,
            }
        return cache[board]

    initial = []
    for r in records:
        result = distance(r["board"])
        assert result["status"] == "solved" and result["distance"] == r["solution_length"]
        initial.append({"origin": r["board_sha256"], **result})
    groups = [json.loads(line) for line in (run / "groups.jsonl").read_text().splitlines()]
    episodes, group_rows = [], []
    totals: Counter[str] = Counter()
    actions: Counter[str] = Counter()
    for group in groups:
        r = origins[group["origin"]]
        assert group["split"] == "train"
        components = []
        for member, t in enumerate(group["trajectories"]):
            verify_trajectory(json.dumps(t))
            assert t["initial_board"] == r["board"]
            seen = {r["board"]}
            previous = r["board"]
            comp = dict.fromkeys(
                ("attempt_cost", "invalid_cost", "deadlock_cost", "solve_bonus"), 0.0
            )
            row: dict[str, Any] = {
                "group": group["group"],
                "member": member,
                "origin": group["origin"],
                "initial_distance": distance(previous),
                "turns": [],
            }
            lost_horizon = False
            for i, turn in enumerate(t["turns"]):
                result = turn["result"]
                obs = result["observation"]
                board = obs["board"]
                before, after = distance(previous), distance(board)
                remaining = t["config"]["action_budget"] - i - 1
                classification = obs["result"]
                totals[classification] += 1
                actions[turn["action"]] += 1
                repeated = board in seen
                totals["repeated_states"] += repeated
                totals["repeated_legal_states"] += repeated and classification in (
                    "moved",
                    "pushed",
                )
                totals["deadlocked_turns"] += obs["deadlocked"]
                d0, d1 = before["distance"], after["distance"]
                progress = d0 is not None and d1 is not None and d1 < d0
                totals["distance_reducing_" + classification] += progress
                goals0 = len(Board.parse(previous).goals & Board.parse(previous).crates)
                goals1 = len(Board.parse(board).goals & Board.parse(board).crates)
                totals["goal_occupancy_increases"] += goals1 > goals0
                totals["goal_occupancy_decreases"] += goals1 < goals0
                feasible = d1 is not None and d1 <= remaining
                if not feasible and not lost_horizon:
                    totals["episodes_losing_horizon_feasibility"] += 1
                    lost_horizon = True
                for key in comp:
                    comp[key] += result[key]
                row["turns"].append(
                    {
                        "turn": i + 1,
                        "result": classification,
                        "remaining_actions": remaining,
                        "distance": after,
                        "within_remaining_horizon": feasible,
                        "repeated": repeated,
                        "distance_progress": progress,
                    }
                )
                seen.add(board)
                previous = board
            final = t["turns"][-1]["result"]["observation"]
            assert t["solved"] == final["solved"] == t["terminated"]
            assert not (t["terminated"] and t["truncated"])
            if t["truncated"]:
                assert t["stop_reason"] == "action_budget" and final["remaining"] == 0
            assert abs(sum(comp.values()) - t["total_reward"]) < 1e-9
            row.update(
                {
                    "components": comp,
                    "reward": t["total_reward"],
                    "solved": t["solved"],
                    "truncated": t["truncated"],
                    "length": len(t["turns"]),
                    "final_distance": distance(previous),
                    "final_deadlock": final["deadlocked"],
                }
            )
            episodes.append(row)
            components.append(comp)
        delta = {k: components[0][k] - components[1][k] for k in components[0]}
        assert abs(sum(delta.values()) - (group["rewards"][0] - group["rewards"][1])) < 1e-9
        group_rows.append(
            {
                "group": group["group"],
                "initial_minimum": r["solution_length"],
                "variance": group["reward_variance"],
                "component_differences": delta,
                "terminal_reward_difference": delta["solve_bonus"] != 0,
                "penalty_only_difference": delta["solve_bonus"] == 0 and not group["skipped"],
                "skipped": group["skipped"],
            }
        )
    first_losses = Counter(
        next((t["turn"] for t in e["turns"] if not t["within_remaining_horizon"]), None)
        for e in episodes
    )
    residuals = Counter(e["final_distance"]["distance"] for e in episodes)
    component_totals = {k: sum(e["components"][k] for e in episodes) for k in components[0]}
    return {
        "status": "PARTIAL",
        "scope": "train-only CPU diagnostic, no training or test access",
        "source_sha256": source_fingerprints(),
        "corpus_sha256": digest(corpus),
        "input_groups_sha256": digest(run / "groups.jsonl"),
        "solver_budget": asdict(budget),
        "training_initial_states": initial,
        "summary": {
            "train_levels": len(records),
            "train_fraction_within_eight": sum(r["solution_length"] <= 8 for r in records)
            / len(records),
            "first_lost_horizon_turn": {str(k): v for k, v in first_losses.items()},
            "final_residual_distance": {str(k): v for k, v in residuals.items()},
            "unsolved_recoverable_with_four_optimal_extra_actions": sum(
                not e["solved"]
                and e["final_distance"]["distance"] is not None
                and 0 < e["final_distance"]["distance"] <= 4
                for e in episodes
            ),
            "final_static_corner_episodes": sum(e["final_deadlock"] for e in episodes),
            "train_within_eight": sum(r["solution_length"] <= 8 for r in records),
            "eligible_levels": sum(r["solution_length"] <= 8 for r in records),
            "sampled_groups": len(groups),
            "episodes": len(episodes),
            "sampled_initial_within_eight": sum(
                e["initial_distance"]["distance"] <= 8 for e in episodes
            ),
            "terminal_solves": sum(e["solved"] for e in episodes),
            "truncations": sum(e["truncated"] for e in episodes),
            "zero_variance_groups": sum(g["skipped"] for g in group_rows),
            "penalty_only_variable_groups": sum(g["penalty_only_difference"] for g in group_rows),
            "terminal_differentiating_groups": sum(
                g["terminal_reward_difference"] for g in group_rows
            ),
            "reward_components": component_totals,
            "turn_counts": dict(totals),
            "action_distribution": dict(actions),
            "maximum_saved_prompt_tokens": max(
                len(t["generation"]["prompt_ids"])
                for g in groups
                for ep in g["trajectories"]
                for t in ep["turns"]
            ),
            "final_state_statuses": dict(Counter(e["final_distance"]["status"] for e in episodes)),
            "minimum_length_histogram": dict(
                sorted(Counter(r["solution_length"] for r in records).items())
            ),
            "unique_states_searched": len(cache),
        },
        "groups": group_rows,
        "episodes": episodes,
        "test_access": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Never overwrite diagnostic")
    result = diagnose(Path("data/generated/cpu-v1/levels.jsonl"), Path("results/grpo-pilot-v1/run"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
