"""Validation-only entry point composing a checkpoint with the unchanged rollout evaluator."""

from __future__ import annotations

import argparse
import importlib
import json
import resource
import time
from pathlib import Path
from typing import Any

from .evaluate import wilson
from .hf_policy import HFPolicy
from .model_baseline import digest, public_levels, source_fingerprints
from .reward import RewardConfig
from .rollout import RolloutConfig, Trajectory, rollout, verify_trajectory


def measure(trajectories: list[Trajectory]) -> dict[str, Any]:
    attempts = sum(len(t.turns) for t in trajectories)
    invalid = sum(turn.invalid_output for t in trajectories for turn in t.turns)
    legal = sum(
        turn.result.observation.result in ("moved", "pushed")
        for t in trajectories
        for turn in t.turns
    )
    solved = sum(t.solved for t in trajectories)
    count = len(trajectories)
    return {
        "episodes": count,
        "solved": solved,
        "solve_rate": solved / count if count else 0,
        "wilson_95": wilson(solved, count),
        "attempts": attempts,
        "invalid_outputs": invalid,
        "protocol_valid_rate": 1 - invalid / attempts if attempts else 0,
        "legal_moves": legal,
        "legal_move_rate": legal / attempts if attempts else 0,
        "blocked_moves": sum(
            turn.result.observation.result == "blocked" for t in trajectories for turn in t.turns
        ),
        "truncations": sum(t.truncated for t in trajectories),
        "token_budget_truncations": sum(
            t.stop_reason != "action_budget" and t.truncated for t in trajectories
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validation only; fixed baseline inference unchanged"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--policy", choices=["base", "sft"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Never overwrite validation runs")
    cfg = json.loads(args.config.read_text())
    baseline_path = Path(cfg["baseline_config"])
    if digest(baseline_path) != cfg["baseline_config_sha256"]:
        raise ValueError("Inference config changed")
    b = json.loads(baseline_path.read_text())
    download = json.loads(Path(b["model_download_receipt"]).read_text())
    levels = public_levels(Path(cfg["corpus"]), "validation", cfg["validation_count"])
    if len(levels) != 40:
        raise ValueError("Require complete predeclared40-level validation set")
    args.output.mkdir(parents=True)
    summary: dict[str, Any] = {
        "status": "WIP",
        "policy": args.policy,
        "split": "validation",
        "test_access": False,
        "baseline_config_sha256": digest(baseline_path),
        "sft_config_sha256": digest(args.config),
        "source_sha256": source_fingerprints(),
        "model_revision": download["revision"],
        "inference_settings": b,
        "completed": 0,
        "command": __import__("sys").argv,
    }
    summary_path = args.output / "summary.json"

    def write() -> None:
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    write()
    started = time.perf_counter()
    try:
        policy = HFPolicy(download["snapshot"], b["seed"])
        if args.policy == "sft":
            pilot = json.loads(Path("results/sft-v1/pilot/summary.json").read_text())
            if pilot["status"] != "PARTIAL" or pilot["optimizer_steps"] != cfg["optimizer_steps"]:
                raise ValueError("Bounded pilot did not complete")
            adapter = Path(pilot["checkpoint"])
            if digest(adapter / "adapter_model.safetensors") != pilot["reload"]["adapter_sha256"]:
                raise ValueError("Adapter checkpoint changed")
            peft = importlib.import_module("peft")
            policy.model = peft.PeftModel.from_pretrained(policy.model, adapter, is_trainable=False)
            policy.model.eval()
            policy.model.requires_grad_(False)
            summary.update(
                {
                    "adapter": str(adapter),
                    "adapter_sha256": pilot["reload"]["adapter_sha256"],
                    "fresh_process_reload": True,
                    "trainable_parameters": sum(
                        p.numel() for p in policy.model.parameters() if p.requires_grad
                    ),
                }
            )
            if summary["trainable_parameters"] != 0:
                raise ValueError("Evaluation model must be frozen")
        summary["generation_config"] = policy.decode_config.to_dict()
        trajectories = []
        latencies = []
        with (args.output / "episodes.jsonl").open("x") as stream:
            for level in levels:
                if time.perf_counter() - started >= 900:
                    raise RuntimeError("Validation wall cap exceeded")
                tick = time.perf_counter()
                t = rollout(
                    level.board,
                    policy,
                    RolloutConfig(**b["rollout"]),
                    RewardConfig(**b["rewards"]),
                    b["system_prompt"],
                )
                elapsed = time.perf_counter() - tick
                verify_trajectory(t.to_json())
                stream.write(
                    json.dumps(
                        {
                            "level": level.board_sha256,
                            "family_split": "validation",
                            "seconds": elapsed,
                            "trajectory": json.loads(t.to_json()),
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
                stream.flush()
                trajectories.append(t)
                latencies.append(elapsed)
                summary.update(measure(trajectories))
                summary.update(
                    {
                        "completed": len(trajectories),
                        "episode_seconds": latencies,
                        "peak_vram_allocated_bytes": policy.torch.cuda.max_memory_allocated(),
                        "peak_vram_reserved_bytes": policy.torch.cuda.max_memory_reserved(),
                        "peak_rss_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        "run_seconds": time.perf_counter() - started,
                    }
                )
                write()
                print(
                    json.dumps({"policy": args.policy, "validation_completed": len(trajectories)}),
                    flush=True,
                )
        summary.update(
            {
                "status": "PARTIAL",
                "episodes_sha256": digest(args.output / "episodes.jsonl"),
                "grpo_protocol_gate": summary["protocol_valid_rate"] >= 0.95,
                "grpo_gate_definition": "validation protocol validity >=95%; not planning evidence",
            }
        )
        write()
    except BaseException as error:
        summary.update({"status": "BLOCKED", "failure": f"{type(error).__name__}: {error}"})
        write()
        raise


if __name__ == "__main__":
    main()
