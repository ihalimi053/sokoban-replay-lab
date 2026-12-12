"""Bounded, fixed-SFT collection only. No optimizer, validation, or test reads."""

from __future__ import annotations

import argparse
import importlib
import json
import random
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> None:
    from sokoban.collection import decision, draw, group_metrics, populations, summarize
    from sokoban.grpo_pilot import BudgetPolicy, validate_inputs, verified_download
    from sokoban.grpo_reference import parameter_hash, token_statistics
    from sokoban.hf_policy import HFPolicy
    from sokoban.model_baseline import digest, source_fingerprints
    from sokoban.policies import Generation
    from sokoban.reward import RewardConfig
    from sokoban.rollout import RolloutConfig, rollout, verify_trajectory
    from sokoban.sft_data import train_records

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    deadline = started + 600
    cfg = json.loads(args.config.read_text())
    if (
        cfg["groups_per_arm"] != 16
        or cfg["max_rollouts"] != 96
        or cfg["max_generated_tokens"] != 4608
        or cfg["max_seconds"] != 600
        or cfg["seed"] != 40401
    ):
        raise ValueError("Fixed bounded collection study required")
    if args.output.exists():
        raise ValueError("Never overwrite collection evidence")
    if digest(Path(cfg["previous_config"])) != cfg["previous_config_sha256"]:
        raise ValueError("Previous configuration changed")
    training = json.loads(Path(cfg["previous_config"]).read_text())
    validate_inputs(training)
    baseline = json.loads(Path(training["baseline_config"]).read_text())
    sources = source_fingerprints()
    config_hash = digest(args.config)
    records = train_records(Path("data/generated/cpu-v1/levels.jsonl"))
    tick = time.perf_counter()
    pool = populations(records)
    build_seconds = time.perf_counter() - tick
    rng = random.Random(cfg["seed"])
    starts = [draw(pool["initial"], rng, 1.0) for _ in range(16)]
    descendants = [draw(pool[str(1 + i % 4)], rng, 0.25) for i in range(16)]
    args.output.mkdir(parents=True)
    (args.output / "populations.json").write_text(json.dumps(pool, indent=2, sort_keys=True) + "\n")
    (args.output / "starts.json").write_text(
        json.dumps({"initial": starts, "descendants": descendants}, indent=2, sort_keys=True) + "\n"
    )
    result = {
        "status": "WIP",
        "source_sha256": sources,
        "config_sha256": config_hash,
        "population_build_seconds": build_seconds,
        "population_sizes": {k: len(v) for k, v in pool.items()},
        "initial_sft_sha256": training["initial_sft_sha256"],
        "physical_rollouts": 0,
        "physical_generated_tokens": 0,
        "optimizer_updates": 0,
        "validation_access": False,
        "test_access": False,
        "nested_design": "initial_group2 uses predeclared first2 of4 draws; never outcome filtered",
        "sampling": (
            "fixedSFT fullsoftmax T1/topk0/topp1; independent trajectory seeds; "
            "starts with replacement"
        ),
        "command": sys.argv,
    }

    def write() -> None:
        (args.output / "summary.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n"
        )

    write()
    try:
        download = verified_download(baseline)
        policy = HFPolicy(download["snapshot"], cfg["seed"])
        peft = importlib.import_module("peft")
        policy.model = peft.PeftModel.from_pretrained(
            policy.model, training["initial_sft"], is_trainable=False
        )
        policy.model.eval()
        policy.model.requires_grad_(False)
        policy.decode_config.do_sample = True
        policy.decode_config.temperature = 1.0
        policy.decode_config.top_k = 0
        policy.decode_config.top_p = 1.0
        torch = policy.torch
        initial_hash = parameter_hash(policy.model, torch)
        result["policy_weights_sha256"] = initial_hash
        result["generation_config"] = policy.decode_config.to_dict()
        arms = {"initial_group2": [], "initial_group4": [], "intermediate_group2": []}
        with (args.output / "groups.jsonl").open("x") as stream:
            for i in range(16):
                # Alternate schedules to reduce systematic warmup/thermal order bias.
                schedule = [
                    ("initial_group4", starts[i], 4),
                    ("intermediate_group2", descendants[i], 2),
                ]
                if i % 2:
                    schedule.reverse()
                for arm, start, size in schedule:
                    trajectories, latencies, seeds = [], [], []
                    for member in range(size):
                        if (
                            time.perf_counter() >= deadline
                            or result["physical_rollouts"] >= 96
                            or result["physical_generated_tokens"] + 48 > 4608
                        ):
                            raise TimeoutError("collection_budget")
                        seed = (
                            cfg["seed"] * 10000
                            + i * 4
                            + member
                            + (10000 if arm == "intermediate_group2" else 0)
                        )
                        torch.manual_seed(seed)
                        seeds.append(seed)
                        result["physical_rollouts"] += 1
                        tick = time.perf_counter()
                        t = rollout(
                            start["board"],
                            BudgetPolicy(policy, deadline),
                            RolloutConfig(**training["rollout"]),
                            RewardConfig(**baseline["rewards"]),
                            baseline["system_prompt"],
                        )
                        elapsed = time.perf_counter() - tick
                        verify_trajectory(t.to_json())
                        row = json.loads(t.to_json())
                        # Recomputed unfiltered conditional token logps, no rejection probabilities.
                        for turn in row["turns"]:
                            g = turn["generation"]
                            generation = Generation(
                                g["text"],
                                g["prompt"],
                                tuple(g["prompt_ids"]),
                                tuple(g["completion_ids"]),
                                g["seconds"],
                            )
                            with torch.no_grad():
                                logps, _ = token_statistics(policy.model, generation, torch)
                            turn["collection_logps"] = logps.cpu().tolist()
                        elapsed = time.perf_counter() - tick
                        result["physical_generated_tokens"] += t.output_tokens
                        trajectories.append(row)
                        latencies.append(elapsed)
                        # Per-episode flush preserves attempted/complete data on interruption.
                        with (args.output / "rollouts.jsonl").open("a") as episodes:
                            episodes.write(
                                json.dumps(
                                    {
                                        "arm": arm,
                                        "group": i,
                                        "member": member,
                                        "seed": seed,
                                        "start": start,
                                        "seconds": elapsed,
                                        "trajectory": row,
                                    },
                                    sort_keys=True,
                                )
                                + "\n"
                            )
                        write()
                    row = {
                        "arm": arm,
                        "group": i,
                        "start": start,
                        "trajectory_seeds": seeds,
                        "trajectories": trajectories,
                        "seconds": latencies,
                        "metrics": group_metrics(trajectories, latencies),
                    }
                    arms[arm].append(row)
                    stream.write(json.dumps(row, sort_keys=True) + "\n")
                    stream.flush()
                    if arm == "initial_group4":
                        nested = {
                            **row,
                            "arm": "initial_group2",
                            "trajectory_seeds": seeds[:2],
                            "trajectories": trajectories[:2],
                            "seconds": latencies[:2],
                            "metrics": group_metrics(trajectories[:2], latencies[:2]),
                        }
                        arms["initial_group2"].append(nested)
                        stream.write(json.dumps(nested, sort_keys=True) + "\n")
                        stream.flush()
                    if sources != source_fingerprints() or digest(args.config) != config_hash:
                        raise RuntimeError("Source/config drift")
                    validate_inputs(training)
                    print(json.dumps({"completed_arm": arm, "group": i + 1}), flush=True)
        if parameter_hash(policy.model, torch) != initial_hash:
            raise RuntimeError("Fixed collection policy mutated")
        result.update(
            status="PARTIAL",
            stopping_reason="planned_groups_complete",
            arms={
                k: summarize(v, build_seconds if k == "intermediate_group2" else 0)
                for k, v in arms.items()
            },
            mixed_parent_counts={
                k: len({g["start"]["origin"] for g in v if g["metrics"]["mixed_terminal"]})
                for k, v in arms.items()
            },
            mixed_strata={
                k: sorted({g["start"]["stratum"] for g in v if g["metrics"]["mixed_terminal"]})
                for k, v in arms.items()
            },
            peak_vram_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_vram_reserved_bytes=torch.cuda.max_memory_reserved(),
            peak_rss_kib_linux=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            seconds=time.perf_counter() - started,
            policy_unchanged=True,
        )
        result["decision"] = decision(result, cfg["decision_gate"])
        write()
    except BaseException as error:
        result.update(status="BLOCKED", error=repr(error), seconds=time.perf_counter() - started)
        write()
        raise


if __name__ == "__main__":
    main()
