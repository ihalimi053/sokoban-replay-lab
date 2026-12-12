"""Paired collector experiment with exact charged generation, unchanged GRPO math."""

from __future__ import annotations

import argparse
import gc
import json
import random
import resource
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from .collection import draw, group_metrics, populations
from .grpo_fit import advantages
from .grpo_pilot import (
    BudgetPolicy,
    Bundle,
    cache_group,
    restore_checkpoint,
    save_checkpoint,
    update_group,
    validate_inputs,
)
from .grpo_reference import parameter_hash, token_statistics
from .model_baseline import digest, source_fingerprints
from .reward import RewardConfig
from .rollout import RolloutConfig, Trajectory, rollout, verify_trajectory
from .sft_data import train_records


def member_token_limit(remaining: int) -> int:
    if type(remaining) is not int or remaining < 1:
        raise ValueError("Positive remaining generated-token budget required")
    return min(48, remaining // 2) if remaining >= 2 else 1


def select_start(
    pool: dict[str, list[dict[str, Any]]], arm: str, seed: int, group: int
) -> dict[str, Any]:
    rng = random.Random(seed * 10000 + group)
    if arm == "initial_group2":
        return draw(pool["initial"], rng, 1.0)
    if arm == "intermediate_group2":
        return draw(pool[str(1 + group % 4)], rng, 0.25)
    raise ValueError("Unreviewed collector")


def validate_config(cfg: dict[str, Any]) -> None:
    if (
        cfg["profile"] != "collector-equal-token-v1"
        or cfg["arm"] not in ("initial_group2", "intermediate_group2")
        or cfg["seed"] not in (50501, 50502, 50503)
        or cfg["generated_token_budget"] != 512
        or cfg["max_rollouts"] != 512
        or cfg["max_groups"] != 256
        or cfg["max_updates"] != 256
        or cfg["max_seconds"] != 600
        or cfg["group_size"] != 2
        or cfg["learning_rate"] != 2e-5
        or cfg["clip_epsilon"] != 0.2
        or cfg["kl_beta"] != 0.01
        or cfg["resume_after_update"] != 2
        or cfg["rollout"]
        != {
            "action_budget": 12,
            "max_prompt_tokens": 1536,
            "max_new_tokens": 4,
            "output_token_budget": 48,
            "total_token_budget": 10000,
        }
    ):
        raise ValueError("Frozen equal-token experiment scope changed")


def validate_state(state: dict[str, Any], cfg: dict[str, Any]) -> None:
    for name, cap in [
        ("groups", 256),
        ("updates", 256),
        ("zero_variance", 256),
        ("rollouts", 512),
        ("generated_tokens", 512),
        ("tail_count", 1),
    ]:
        if type(state[name]) is not int or not 0 <= state[name] <= cap:
            raise ValueError("Invalid checkpoint budget counter")
    if (
        state["groups"] != state["updates"] + state["zero_variance"]
        or state["rollouts"] != 2 * state["groups"] + state["tail_count"]
        or state["generated_tokens"] < state["rollouts"]
        or state["generated_tokens"] > 96 * state["groups"] + state["tail_count"]
        or (state["tail_count"] == 1 and state["generated_tokens"] != 512)
        or (state["resumed"] and state["updates"] < 2)
        or state["population_sha256"] != cfg["populations_sha256"]
        or state["arm"] != cfg["arm"]
        or state["seed"] != cfg["seed"]
        or type(state["resumed"]) is not bool
    ):
        raise ValueError("Checkpoint membership/provenance counters disagree")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    deadline = started + 600
    cfg = json.loads(args.config.read_text())
    validate_config(cfg)
    validate_inputs(cfg)
    if args.output.exists() or args.checkpoint_root.exists():
        raise ValueError("Never overwrite collector training")
    if digest(Path(cfg["populations"])) != cfg["populations_sha256"]:
        raise ValueError("Reviewed start populations changed")
    accepted = Path(cfg["collection_acceptance"])
    if digest(accepted) != cfg["collection_acceptance_sha256"]:
        raise ValueError("Collection acceptance changed")
    if json.loads(accepted.read_text())["selected_collection"] != "intermediate_group2":
        raise ValueError("Collection gate does not justify this follow-up")
    pool = json.loads(Path(cfg["populations"]).read_text())
    if pool != populations(train_records(Path("data/generated/cpu-v1/levels.jsonl"))):
        raise ValueError("Start population provenance mismatch")
    baseline = json.loads(Path(cfg["baseline_config"]).read_text())
    sources = source_fingerprints()
    config_hash = digest(args.config)
    args.output.mkdir(parents=True)
    args.checkpoint_root.mkdir(parents=True)
    state = {
        "groups": 0,
        "updates": 0,
        "zero_variance": 0,
        "rollouts": 0,
        "generated_tokens": 0,
        "tail_count": 0,
        "resumed": False,
        "elapsed_seconds": 0.0,
        "arm": cfg["arm"],
        "seed": cfg["seed"],
        "population_sha256": cfg["populations_sha256"],
    }
    summary: dict[str, Any] = {
        "status": "WIP",
        "source_sha256": sources,
        "config_sha256": config_hash,
        "config": cfg,
        "seed": cfg["seed"],
        "arm": cfg["arm"],
        "initial_sft_sha256": cfg["initial_sft_sha256"],
        "reference_checks": [],
        "resume_checks": [],
        "last_checkpoint": None,
        "optimizer_updates": 0,
        "totals": {
            "attempts": 0,
            "solves": 0,
            "truncations": 0,
            "invalid_outputs": 0,
            "illegal_actions": 0,
            "generated_tokens": 0,
            "prompt_tokens": 0,
            "generation_seconds": 0.0,
            "logprob_forward_input_tokens": 0,
            "backward_forward_input_tokens": 0,
        },
        "validation_access": False,
        "test_access": False,
        "command": __import__("sys").argv,
    }

    def write() -> None:
        summary.update(
            {
                "state": state.copy(),
                "optimizer_updates": state["updates"],
                "generated_tokens": state["generated_tokens"],
                "run_seconds": time.perf_counter() - started,
            }
        )
        temp = args.output / "summary.pending.json"
        temp.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        temp.replace(args.output / "summary.json")

    def checkpoint(bundle: Bundle, label: str) -> Path:
        state["elapsed_seconds"] = time.perf_counter() - started
        validate_state(state, cfg)
        path: Path = Path(args.checkpoint_root) / label
        meta = save_checkpoint(bundle, path, state.copy(), config_hash, sources)
        summary.update(last_checkpoint=str(path), checkpoint_adapter_sha256=meta["adapter_sha256"])
        write()
        return path

    write()
    try:
        # Common fixed anchor across collectors; provenance metadata never enters generation.
        bundle = Bundle(cfg, baseline, pool["initial"][0])
        torch = bundle.torch
        summary["reference_initial"] = bundle.reference.identity()
        summary["sampling"] = bundle.policy.decode_config.to_dict()
        checkpoint(bundle, "group-000-update-000")
        with (
            (args.output / "groups.jsonl").open("x") as groups,
            (args.output / "rollouts.jsonl").open("x") as raw,
            (args.output / "sample-stats.jsonl").open("x") as samples,
            (args.output / "loss-terms.jsonl").open("x") as losses,
        ):
            while state["generated_tokens"] < 512:
                if time.perf_counter() >= deadline:
                    raise TimeoutError("wall_budget")
                if sources != source_fingerprints() or digest(args.config) != config_hash:
                    raise RuntimeError("Source/config drift")
                validate_inputs(cfg)
                if digest(Path(cfg["populations"])) != cfg["populations_sha256"]:
                    raise RuntimeError("Population drift")
                remaining = 512 - state["generated_tokens"]
                tail = remaining == 1
                count = 1 if tail else 2
                if state["rollouts"] + count > 512 or state["groups"] >= 256:
                    raise RuntimeError("Attempt cap prevents equal budget; no extension")
                cap = member_token_limit(remaining)
                rc = replace(RolloutConfig(**cfg["rollout"]), output_token_budget=cap)
                start = select_start(pool, cfg["arm"], cfg["seed"], state["groups"])
                bundle.policy.model.eval()
                group: list[Trajectory] = []
                latencies = []
                trajectory_seeds = []
                summary["pending_group"] = state["groups"] + 1
                write()
                for member in range(count):
                    trajectory_seed = cfg["seed"] * 100000 + state["rollouts"]
                    torch.manual_seed(trajectory_seed)
                    trajectory_seeds.append(trajectory_seed)
                    state["rollouts"] += 1
                    write()
                    tick = time.perf_counter()
                    t = rollout(
                        start["board"],
                        BudgetPolicy(bundle.policy, deadline),
                        rc,
                        RewardConfig(**baseline["rewards"]),
                        baseline["system_prompt"],
                    )
                    elapsed = time.perf_counter() - tick
                    verify_trajectory(t.to_json())
                    if not 1 <= t.output_tokens <= cap or t.initial_board != start["board"]:
                        raise RuntimeError("Empty/over-budget/wrong-start trajectory")
                    state["generated_tokens"] += t.output_tokens
                    if state["generated_tokens"] > 512:
                        raise RuntimeError("Generated-token cap exceeded")
                    totals = summary["totals"]
                    totals["attempts"] += len(t.turns)
                    totals["solves"] += t.solved
                    totals["truncations"] += t.truncated
                    totals["invalid_outputs"] += sum(x.invalid_output for x in t.turns)
                    totals["illegal_actions"] += sum(
                        x.result.observation.result in ("blocked", "invalid_action")
                        for x in t.turns
                    )
                    totals["generated_tokens"] += t.output_tokens
                    totals["prompt_tokens"] += t.prompt_tokens
                    totals["generation_seconds"] += sum(x.generation.seconds for x in t.turns)
                    raw.write(
                        json.dumps(
                            {
                                "group": state["groups"] + 1,
                                "member": member,
                                "role": "unpaired_budget_tail" if tail else "group_member",
                                "trajectory_seed": trajectory_seed,
                                "start": start,
                                "seconds": elapsed,
                                "trajectory": json.loads(t.to_json()),
                            },
                            sort_keys=True,
                        )
                        + "\n"
                    )
                    raw.flush()
                    group.append(t)
                    latencies.append(elapsed)
                    write()
                if tail:
                    state["tail_count"] = 1
                    for j, turn in enumerate(group[0].turns):
                        with torch.no_grad():
                            old, _ = token_statistics(bundle.policy.model, turn.generation, torch)
                            ref, _ = token_statistics(
                                bundle.reference.model, turn.generation, torch
                            )
                        samples.write(
                            json.dumps(
                                {
                                    "role": "unpaired_budget_tail",
                                    "group": state["groups"] + 1,
                                    "turn": j,
                                    "generated_ids": turn.generation.completion_ids,
                                    "old_logps": old.cpu().tolist(),
                                    "reference_logps": ref.cpu().tolist(),
                                }
                            )
                            + "\n"
                        )
                        samples.flush()
                        summary["totals"]["logprob_forward_input_tokens"] += 2 * (
                            len(turn.generation.prompt_ids)
                            + len(turn.generation.completion_ids)
                            - 1
                        )
                    summary["unpaired_tail"] = {
                        "tokens": group[0].output_tokens,
                        "solved": group[0].solved,
                        "optimized": False,
                    }
                else:
                    if len(group) != 2 or group[0].initial_board != group[1].initial_board:
                        raise RuntimeError("Group membership mismatch")
                    index = state["groups"] + 1
                    tick = time.perf_counter()
                    old, ref, stats = cache_group(bundle, group, samples, index)
                    cache_seconds = time.perf_counter() - tick
                    inputs = sum(
                        len(x.generation.prompt_ids) + len(x.generation.completion_ids) - 1
                        for t in group
                        for x in t.turns
                    )
                    summary["totals"]["logprob_forward_input_tokens"] += 2 * inputs
                    adv = advantages([t.total_reward for t in group])
                    updated = None
                    if adv is None:
                        state["zero_variance"] += 1
                    else:
                        updated = update_group(
                            bundle, group, adv, cfg, deadline, losses, index, (old, ref)
                        )
                        summary["totals"]["backward_forward_input_tokens"] += inputs
                        state["updates"] += 1
                    state["groups"] += 1
                    entry = {
                        "group": state["groups"],
                        "start": start,
                        "trajectory_seeds": trajectory_seeds,
                        "trajectories": [json.loads(t.to_json()) for t in group],
                        "metrics": group_metrics(
                            [json.loads(t.to_json()) for t in group], latencies
                        ),
                        "rewards": [t.total_reward for t in group],
                        "advantages": adv,
                        "skipped": adv is None,
                        "update": updated,
                        "cache_seconds": cache_seconds,
                        "optimizer_update": state["updates"],
                        **stats,
                        "generated_token_counter": state["generated_tokens"],
                    }
                    groups.write(json.dumps(entry, sort_keys=True) + "\n")
                    groups.flush()
                identity = bundle.reference.check(bundle.policy.model, bundle.optimizer)
                summary["reference_checks"].append(
                    {
                        "after_group": state["groups"],
                        "after_tokens": state["generated_tokens"],
                        **identity,
                    }
                )
                summary.pop("pending_group", None)
                label = f"group-{state['groups']:03d}-update-{state['updates']:03d}" + (
                    "-tail" if tail else ""
                )
                path = checkpoint(bundle, label)
                if state["updates"] == 2 and not state["resumed"]:
                    expected = parameter_hash(bundle.policy.model, torch)
                    reference = bundle.reference.identity()
                    del bundle
                    gc.collect()
                    torch.cuda.empty_cache()
                    bundle = Bundle(cfg, baseline, pool["initial"][0], path)
                    restored = restore_checkpoint(bundle, path, config_hash, sources)
                    validate_state(restored, cfg)
                    if restored != state or parameter_hash(bundle.policy.model, torch) != expected:
                        raise RuntimeError("Resume state/actor drift")
                    bundle.reference.compare_identity(reference)
                    state = restored
                    state["resumed"] = True
                    summary["resume_checks"].append(
                        {
                            "after_update": 2,
                            "actor_identical": True,
                            "optimizer_identical": True,
                            "reference_identical": True,
                            "budget_seconds_not_reset": time.perf_counter() - started,
                        }
                    )
                summary.update(
                    peak_vram_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_vram_reserved_bytes=torch.cuda.max_memory_reserved(),
                    peak_rss_kib_linux=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                )
                write()
                print(
                    json.dumps(
                        {
                            "groups": state["groups"],
                            "updates": state["updates"],
                            "generated_tokens": state["generated_tokens"],
                            "tail": tail,
                        }
                    ),
                    flush=True,
                )
        summary.update(
            status="PARTIAL",
            stopping_reason="generated_token_budget",
            reference_final=bundle.reference.check(bundle.policy.model, bundle.optimizer),
            exact_generated_budget_met=state["generated_tokens"] == 512,
        )
        if sources != source_fingerprints() or digest(args.config) != config_hash:
            raise RuntimeError("Final source/config drift")
        validate_inputs(cfg)
        checkpoint(bundle, "final-budget-512")
        write()
    except BaseException as error:
        summary.update(
            status="BLOCKED",
            stopping_reason=repr(error),
            inflight_work_may_be_incomplete="pending_group" in summary,
        )
        write()
        raise


if __name__ == "__main__":
    main()
