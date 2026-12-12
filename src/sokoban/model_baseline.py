"""Untouched HF baseline runner with a reviewed-source freeze gate before test access."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import resource
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .evaluate import wilson
from .hf_policy import HFPolicy
from .reward import RewardConfig
from .rollout import SYSTEM_PROMPT, RolloutConfig, rollout, verify_trajectory


@dataclass(frozen=True)
class PublicLevel:
    board: str
    board_sha256: str
    split: str
    bucket: str


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def public_levels(path: Path, split: str, limit: int | None = None) -> list[PublicLevel]:
    """Verify frozen bytes, filter split first, expose no reference actions to policies.

    This deliberately does not use corpus.load(), which replays *all* reference
    solutions, including test. The mixed JSONL is read for hash/split routing only;
    nonselected records are never validated, replayed, or supplied to a policy.
    """
    if split not in ("train", "validation", "test") or (limit is not None and limit <= 0):
        raise ValueError("Invalid split/limit")
    raw = path.read_bytes()
    manifest = json.loads(path.with_suffix(".manifest.json").read_text())
    if hashlib.sha256(raw).hexdigest() != manifest["data_sha256"]:
        raise ValueError("Frozen corpus hash mismatch")
    selected = []
    for line in raw.splitlines():
        record = json.loads(line)
        if record["split"] != split:
            continue
        if digest_text(record["board"]) != record["board_sha256"]:
            raise ValueError("Board hash mismatch")
        selected.append(
            PublicLevel(record["board"], record["board_sha256"], split, record["bucket"])
        )
        if limit is not None and len(selected) == limit:
            break
    if not selected:
        raise ValueError("Empty selected split")
    if limit is None and len(selected) != manifest["split_counts"][split]:
        raise ValueError("Frozen split count mismatch")
    return selected


def digest_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def source_fingerprints() -> dict[str, str]:
    files = [
        *Path("src/sokoban").glob("*.py"),
        *Path("scripts").glob("*.py"),
        *Path("tests").glob("*.py"),
        Path("requirements-inference.txt"),
        Path("requirements-dev.txt"),
        Path("pyproject.toml"),
        Path(".github/workflows/ci.yml"),
    ]
    return {str(p): digest(p) for p in sorted(files)}


def validate_freeze(freeze: dict[str, Any], config_path: Path) -> None:
    if freeze["config_sha256"] != digest(config_path):
        raise ValueError("Frozen config changed")
    if freeze["source_sha256"] != source_fingerprints():
        raise ValueError("Frozen source inventory or contents changed")
    for name, expected in freeze["source_sha256"].items():
        if digest(Path(name)) != expected:
            raise ValueError(f"Frozen source changed: {name}")
    if digest(Path(freeze["review_receipt"])) != freeze["review_receipt_sha256"]:
        raise ValueError("Review evidence changed")
    if freeze["review_status"] != "accepted":
        raise ValueError("Independent review not accepted")


def main() -> None:
    parser = argparse.ArgumentParser(description="Untouched local HF multi-turn baseline")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "validation", "test"], required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--freeze", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.output.exists():
        parser.error("Run output exists; do not overwrite episodes or retry test")
    if args.split == "test":
        if args.freeze is None or args.limit is not None:
            parser.error("Full test requires an accepted freeze and forbids subsets")
        freeze = json.loads(args.freeze.read_text())
        validate_freeze(freeze, args.config)
        if digest(args.corpus) != freeze["corpus_sha256"]:
            parser.error("Frozen corpus bytes changed")
        if args.output != Path(freeze["test_output"]):
            parser.error("Test output path must match the sealed plan")
        for package, expected in freeze["inference_versions"].items():
            if importlib.metadata.version(package) != expected:
                parser.error(f"Frozen inference environment changed: {package}")
        marker = Path(freeze["test_claim_path"])
        # This persistent claim remains even on OOM/interruption; no silent test reruns.
        marker.parent.mkdir(parents=True, exist_ok=True)
        with marker.open("x") as stream:
            stream.write(
                json.dumps({"output": str(args.output), "config": digest(args.config)}) + "\n"
            )
    elif args.freeze is not None:
        validate_freeze(json.loads(args.freeze.read_text()), args.config)
    if config["decoding"] != {
        "do_sample": False,
        "num_beams": 1,
        "dtype": "float16",
        "attention": "sdpa",
        "constrained_actions": False,
    }:
        parser.error("Unsupported decoding configuration")
    if config["system_prompt"] != SYSTEM_PROMPT:
        parser.error("Prompt does not match versioned implementation")
    if config["model_download_sha256"] != digest(Path(config["model_download_receipt"])):
        parser.error("Model download provenance changed")
    download = json.loads(Path(config["model_download_receipt"]).read_text())
    if config["model_revision"] != download["revision"]:
        parser.error("Model revision mismatch")
    snapshot = Path(download["snapshot"])
    for name, info in download["files"].items():
        if digest(snapshot / name) != info["sha256"]:
            parser.error(f"Checkpoint file hash changed: {name}")
    levels = public_levels(args.corpus, args.split, args.limit)
    if args.split == "test" and len(levels) != freeze["expected_test_count"]:
        parser.error("Full frozen test count mismatch")
    rc = RolloutConfig(**config["rollout"])
    rewards = RewardConfig(**config["rewards"])
    args.output.mkdir(parents=True)
    started = time.perf_counter()
    summary: dict[str, Any] = {
        "status": "WIP",
        "split": args.split,
        "config_sha256": digest(args.config),
        "corpus_sha256": digest(args.corpus),
        "model_id": download["model_id"],
        "model_revision": download["revision"],
        "untouched": True,
        "rollout": asdict(rc),
        "rewards": asdict(rewards),
        "seed": config["seed"],
        "command": sys.argv,
        "source_sha256": source_fingerprints(),
        "completed": 0,
        "expected": len(levels),
    }
    summary_path = args.output / "summary.json"

    def write_summary() -> None:
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    write_summary()
    try:
        policy = HFPolicy(str(snapshot), config["seed"])
        torch = policy.torch
        summary["load_seconds"] = time.perf_counter() - started
        summary["gpu"] = torch.cuda.get_device_name(0)
        summary["torch_version"] = torch.__version__
        summary["package_versions"] = {
            n: importlib.metadata.version(n)
            for n in ("transformers", "tokenizers", "safetensors", "huggingface_hub")
        }
        summary["generation_config"] = policy.decode_config.to_dict()
        solved, invalid, blocked, turns, output_tokens, input_tokens = 0, 0, 0, 0, 0, 0
        generation_seconds = 0.0
        stop_counts: Counter[str] = Counter()
        rewards_seen: list[float] = []
        episode_latencies: list[float] = []
        bucket_counts: dict[str, list[int]] = {}
        output_path = args.output / "episodes.jsonl"
        with output_path.open("x") as stream:
            for level in levels:
                if time.perf_counter() - started >= config["max_run_seconds"]:
                    raise RuntimeError("Run wall-time budget exhausted; stop without retry")
                episode_start = time.perf_counter()
                trajectory = rollout(level.board, policy, rc, rewards, config["system_prompt"])
                seconds = time.perf_counter() - episode_start
                verification_start = time.perf_counter()
                verify_trajectory(trajectory.to_json())
                record = {
                    "level": level.board_sha256,
                    "split": level.split,
                    "bucket": level.bucket,
                    "seconds": seconds,
                    "verify_seconds": time.perf_counter() - verification_start,
                    "trajectory": asdict(trajectory),
                }
                stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
                stream.flush()
                solved += trajectory.solved
                invalid += sum(t.invalid_output for t in trajectory.turns)
                blocked += sum(t.result.observation.result == "blocked" for t in trajectory.turns)
                turns += len(trajectory.turns)
                output_tokens += trajectory.output_tokens
                input_tokens += trajectory.prompt_tokens
                generation_seconds += sum(t.generation.seconds for t in trajectory.turns)
                rewards_seen.append(trajectory.total_reward)
                episode_latencies.append(seconds)
                stop_counts[trajectory.stop_reason] += 1
                bucket = bucket_counts.setdefault(level.bucket, [0, 0])
                bucket[0] += trajectory.solved
                bucket[1] += 1
                count = len(episode_latencies)
                summary.update(
                    {
                        "completed": count,
                        "solved": solved,
                        "solve_rate": solved / count,
                        "truncations": count - solved,
                        "wilson_95": wilson(solved, count),
                        "invalid_outputs": invalid,
                        "invalid_output_rate": invalid / turns if turns else 0.0,
                        "blocked_moves": blocked,
                        "turns": turns,
                        "output_tokens": output_tokens,
                        "prompt_tokens": input_tokens,
                        "generation_seconds": generation_seconds,
                        "output_tokens_per_second": output_tokens / generation_seconds
                        if generation_seconds
                        else 0,
                        "episode_seconds": episode_latencies,
                        "stop_counts": dict(stop_counts),
                        "reward_totals": rewards_seen,
                        "buckets": bucket_counts,
                        "peak_vram_allocated_bytes": torch.cuda.max_memory_allocated(),
                        "peak_vram_reserved_bytes": torch.cuda.max_memory_reserved(),
                        "peak_process_rss_kib_linux": resource.getrusage(
                            resource.RUSAGE_SELF
                        ).ru_maxrss,
                        "run_seconds": time.perf_counter() - started,
                    }
                )
                write_summary()
                print(
                    json.dumps({"completed": count, "expected": len(levels), "split": args.split}),
                    flush=True,
                )
        summary.update(
            {
                "status": "PARTIAL",
                "episodes_sha256": digest(output_path),
                "run_seconds": time.perf_counter() - started,
                "limitations": [
                    "untouched greedy 0.5B inference, no training",
                    "small synthetic corpus; no mastery/generalization claim",
                    "model token masks exposed but no trainer or gradient validation",
                    "VRAM is process allocation/reservation, not whole-device usage",
                    "latency excludes replay audit; run time includes load and audit",
                ],
            }
        )
        write_summary()
    except BaseException as error:
        summary.update(
            {
                "status": "BLOCKED",
                "failure": f"{type(error).__name__}: {error}",
                "run_seconds": time.perf_counter() - started,
            }
        )
        write_summary()
        raise


if __name__ == "__main__":
    main()
