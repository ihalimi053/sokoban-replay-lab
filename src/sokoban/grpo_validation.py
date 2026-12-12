"""Final validation-only policy composition; original evaluator/prompt/reward untouched."""

from __future__ import annotations

import argparse
import importlib
import json
import time
from pathlib import Path
from typing import Any

from .grpo_pilot import validate_config, validate_inputs, validate_resume_state, verified_download
from .hf_policy import HFPolicy
from .model_baseline import digest, public_levels, source_fingerprints
from .reward import RewardConfig
from .rollout import RolloutConfig, rollout, verify_trajectory
from .sft_eval import measure


def paired_outcomes(before: dict[str, bool], after: dict[str, bool]) -> dict[str, Any]:
    if not before or before.keys() != after.keys():
        raise ValueError("Paired evaluation level mismatch")
    pairs = [{"level": key, "sft_solved": before[key], "grpo_solved": after[key]} for key in before]
    return {
        "count": len(pairs),
        "both_solved": sum(before[k] and after[k] for k in before),
        "sft_only": sum(before[k] and not after[k] for k in before),
        "grpo_only": sum(not before[k] and after[k] for k in before),
        "neither": sum(not before[k] and not after[k] for k in before),
        "pairs": pairs,
    }


def load_sft_outcomes(path: Path) -> dict[str, bool]:
    """Read the preserved SFT writer schema; do not rewrite its old records."""
    before = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            split = row.get("family_split", row.get("split"))
            if (
                row["level"] in before
                or split != "validation"
                or ("split" in row and row["split"] != split)
            ):
                raise ValueError("Duplicate/wrong-split SFT validation")
            verify_trajectory(json.dumps(row["trajectory"]))
            before[row["level"]] = row["trajectory"]["solved"]
    return before


def validate_source_amendment(
    expected: dict[str, str], current: dict[str, str], amendment: dict[str, Any]
) -> None:
    changed = {p for p in expected.keys() | current.keys() if expected.get(p) != current.get(p)}
    allowed = {"src/sokoban/grpo_validation.py", "tests/test_grpo_validation_schema.py"}
    if (
        not changed
        or not changed <= allowed
        or "src/sokoban/grpo_validation.py" not in changed
        or amendment.get("status") != "accepted"
        or amendment.get("training_snapshot") != expected
        or amendment.get("evaluation_snapshot") != current
    ):
        raise ValueError("Unapproved post-pilot source change")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Never overwrite validation")
    cfg = json.loads(args.config.read_text())
    training = json.loads(Path(cfg["pilot_config"]).read_text())
    validate_config(training)
    validate_inputs(training)
    if cfg["count"] != 40:
        raise ValueError("Validation count changed")
    baseline = json.loads(Path(training["baseline_config"]).read_text())
    summary = json.loads((args.pilot / "summary.json").read_text())
    if summary["status"] != "PARTIAL" or not summary["last_checkpoint"]:
        raise ValueError("No healthy completed pilot checkpoint")
    adapter = Path(summary["last_checkpoint"])
    meta = json.loads((adapter / "manifest.json").read_text())
    if (
        digest(adapter / "adapter_model.safetensors") != meta["adapter_sha256"]
        or digest(adapter / "adapter_config.json") != meta["adapter_config_sha256"]
        or digest(adapter / "training_state.pt") != meta["training_state_sha256"]
        or meta["config_sha256"] != digest(Path(cfg["pilot_config"]))
        or summary["config_sha256"] != meta["config_sha256"]
        or summary["source_sha256"] != meta["source_sha256"]
        or meta["reference"] != summary["reference_initial"]
    ):
        raise ValueError("GRPO checkpoint changed")
    validate_resume_state(meta["state"], training)
    baseline_hash = digest(Path(training["baseline_config"]))
    prior_summary = json.loads(Path("results/sft-v1/validation-sft/summary.json").read_text())
    if prior_summary["baseline_config_sha256"] != baseline_hash:
        raise ValueError("Evaluation settings changed")
    if digest(Path(cfg["source_sft_validation"])) != prior_summary["episodes_sha256"]:
        raise ValueError("Original SFT validation changed")
    current_sources = source_fingerprints()
    amendment = None
    if meta["source_sha256"] != current_sources:
        amendment_path = args.pilot.parent / "validation-source-amendment.json"
        amendment = json.loads(amendment_path.read_text())
        validate_source_amendment(meta["source_sha256"], current_sources, amendment)
        if (
            amendment["pilot_summary_sha256"] != digest(args.pilot / "summary.json")
            or digest(Path(amendment["review_receipt"])) != amendment["review_receipt_sha256"]
        ):
            raise ValueError("Validation-only repair evidence changed")
    before = load_sft_outcomes(Path(cfg["source_sft_validation"]))
    levels = public_levels(Path("data/generated/cpu-v1/levels.jsonl"), "validation", 40)
    if len(levels) != 40 or set(before) != {r.board_sha256 for r in levels}:
        raise ValueError("Validation identities changed")
    args.output.mkdir(parents=True)
    started = time.perf_counter()
    result: dict[str, Any] = {
        "status": "WIP",
        "source_sha256": source_fingerprints(),
        "baseline_config_sha256": baseline_hash,
        "split": "validation",
        "checkpoint": str(adapter),
        "adapter_sha256": meta["adapter_sha256"],
        "inference_settings": baseline,
        "completed": 0,
        "test_access": False,
        "validation_source_amendment": amendment,
        "training_source_sha256": meta["source_sha256"],
    }

    def write() -> None:
        (args.output / "summary.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n"
        )

    write()
    try:
        download = verified_download(baseline)
        policy = HFPolicy(download["snapshot"], baseline["seed"])
        peft = importlib.import_module("peft")
        policy.model = peft.PeftModel.from_pretrained(policy.model, adapter, is_trainable=False)
        policy.model.eval()
        policy.model.requires_grad_(False)
        result["generation_config"] = policy.decode_config.to_dict()
        if result["generation_config"] != prior_summary["generation_config"]:
            raise ValueError("Decoder changed")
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
                after[level.board_sha256] = t.solved
                latencies.append(elapsed)
                result.update(measure(trajectories))
                result.update({"completed": len(trajectories), "episode_seconds": latencies})
                write()
                print(json.dumps({"validation_completed": len(trajectories)}), flush=True)
        result.update(
            {
                "status": "PARTIAL",
                "paired": paired_outcomes(before, after),
                "episodes_sha256": digest(args.output / "episodes.jsonl"),
                "run_seconds": time.perf_counter() - started,
            }
        )
        write()
    except BaseException as error:
        result.update({"status": "BLOCKED", "failure": f"{type(error).__name__}: {error}"})
        write()
        raise


if __name__ == "__main__":
    main()
