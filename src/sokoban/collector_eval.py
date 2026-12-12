"""Exploratory reused validation, composing the unchanged evaluator and new checkpoints."""

from __future__ import annotations

import argparse
import importlib
import json
import resource
import time
from pathlib import Path
from typing import Any

from .collector_grpo import validate_config, validate_state
from .grpo_pilot import validate_inputs, verified_download
from .grpo_validation import load_sft_outcomes, paired_outcomes
from .hf_policy import HFPolicy
from .model_baseline import digest, public_levels, source_fingerprints
from .reward import RewardConfig
from .rollout import RolloutConfig, rollout, verify_trajectory
from .sft_eval import measure


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-config", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Never overwrite validation")
    cfg = json.loads(args.train_config.read_text())
    validate_config(cfg)
    validate_inputs(cfg)
    source = source_fingerprints()
    summary = json.loads((args.run / "summary.json").read_text())
    if summary["status"] != "PARTIAL" or not summary["exact_generated_budget_met"]:
        raise ValueError("Training failed or did not meet the equal-token budget")
    checkpoint = Path(summary["last_checkpoint"])
    meta = json.loads((checkpoint / "manifest.json").read_text())
    if (
        meta["config_sha256"] != digest(args.train_config)
        or summary["config_sha256"] != meta["config_sha256"]
        or meta["source_sha256"] != source
        or summary["source_sha256"] != source
        or meta["reference"] != summary["reference_initial"]
        or meta["state"]["generated_tokens"] != 512
        or summary["state"] != meta["state"]
        or summary["generated_tokens"] != 512
        or summary["totals"]["generated_tokens"] != 512
        or summary["reference_final"] != summary["reference_initial"]
        or summary["seed"] != cfg["seed"]
        or summary["arm"] != cfg["arm"]
    ):
        raise ValueError("Checkpoint provenance mismatch")
    for filename, key in [
        ("adapter_model.safetensors", "adapter_sha256"),
        ("adapter_config.json", "adapter_config_sha256"),
        ("training_state.pt", "training_state_sha256"),
    ]:
        if digest(checkpoint / filename) != meta[key]:
            raise ValueError("Checkpoint bytes changed")
    validate_state(meta["state"], cfg)
    prior_path = Path(cfg["sft_validation_summary"])
    if digest(prior_path) != cfg["sft_validation_summary_sha256"]:
        raise ValueError("Accepted SFT reference changed")
    prior = json.loads(prior_path.read_text())
    episodes = prior_path.parent / "episodes.jsonl"
    if digest(episodes) != prior["episodes_sha256"]:
        raise ValueError("SFT validation episodes changed")
    baseline = json.loads(Path(cfg["baseline_config"]).read_text())
    if prior["baseline_config_sha256"] != digest(Path(cfg["baseline_config"])):
        raise ValueError("Original inference settings changed")
    before = load_sft_outcomes(episodes)
    levels = public_levels(Path("data/generated/cpu-v1/levels.jsonl"), "validation", 40)
    if set(before) != {r.board_sha256 for r in levels} or len(levels) != 40:
        raise ValueError("Validation identities changed")
    args.output.mkdir(parents=True)
    started = time.perf_counter()
    result: dict[str, Any] = {
        "status": "WIP",
        "split": "validation",
        "completed": 0,
        "source_sha256": source,
        "train_config_sha256": digest(args.train_config),
        "seed": cfg["seed"],
        "arm": cfg["arm"],
        "checkpoint": str(checkpoint),
        "adapter_sha256": meta["adapter_sha256"],
        "validation_role": "exploratory reused development validation; no held-out claim",
        "baseline_config_sha256": digest(Path(cfg["baseline_config"])),
        "inference_settings": baseline,
        "sft_reference": "cached accepted freshSFT from preceding repeatability experiment",
        "sft_validation_summary_sha256": digest(prior_path),
        "test_access": False,
    }

    def write() -> None:
        temp = args.output / "summary.pending.json"
        temp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        temp.replace(args.output / "summary.json")

    write()
    try:
        policy = HFPolicy(verified_download(baseline)["snapshot"], baseline["seed"])
        policy.model = importlib.import_module("peft").PeftModel.from_pretrained(
            policy.model, checkpoint, is_trainable=False
        )
        policy.model.eval()
        policy.model.requires_grad_(False)
        if policy.decode_config.to_dict() != prior["generation_config"]:
            raise ValueError("Decoder differs from original fixed evaluator")
        result["generation_config"] = policy.decode_config.to_dict()
        trajectories = []
        after = {}
        latencies = []
        with (args.output / "episodes.jsonl").open("x") as stream:
            for level in levels:
                if time.perf_counter() - started > 900:
                    raise TimeoutError("Validation wall cap")
                tick = time.perf_counter()
                t = rollout(
                    level.board,
                    policy,
                    RolloutConfig(**baseline["rollout"]),
                    RewardConfig(**baseline["rewards"]),
                    baseline["system_prompt"],
                )
                elapsed = time.perf_counter() - tick
                verify_trajectory(t.to_json())
                stream.write(
                    json.dumps(
                        {
                            "level": level.board_sha256,
                            "split": "validation",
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
                after[level.board_sha256] = t.solved
                result.update(
                    measure(trajectories), completed=len(trajectories), episode_seconds=latencies
                )
                write()
                print(json.dumps({"validation_completed": len(trajectories)}), flush=True)
        result.update(
            status="PARTIAL",
            paired_against_sft=paired_outcomes(before, after),
            episodes_sha256=digest(args.output / "episodes.jsonl"),
            run_seconds=time.perf_counter() - started,
            peak_vram_allocated_bytes=policy.torch.cuda.max_memory_allocated(),
            peak_vram_reserved_bytes=policy.torch.cuda.max_memory_reserved(),
            peak_rss_kib_linux=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        if source != source_fingerprints():
            raise RuntimeError("Evaluation source drift")
        write()
    except BaseException as error:
        result.update(status="BLOCKED", error=repr(error))
        write()
        raise


if __name__ == "__main__":
    main()
