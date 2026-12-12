"""Solver-teacher train descendants with exact rollout templates and assistant-only labels."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .corpus import family_id
from .engine import Game
from .model_baseline import digest
from .policies import Generation, GenerationLimits, Message, TokenLimit
from .reward import RewardConfig
from .rollout import RolloutConfig, rollout, verify_trajectory


@dataclass(frozen=True)
class SFTExample:
    origin: str
    family: str
    split: str
    turn: int
    action: str
    prompt: str
    input_ids: tuple[int, ...]
    labels: tuple[int, ...]
    prompt_length: int


def causal_parts(example: SFTExample) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Last supervised positions predict action then EOS, without a second causal shift."""
    p = example.prompt_length
    if (
        example.split != "train"
        or type(p) is not int
        or p < 1
        or example.action not in ("U", "D", "L", "R")
        or len(example.input_ids) != len(example.labels)
        or p >= len(example.input_ids)
        or example.labels[:p] != (-100,) * p
        or example.labels[p:] != example.input_ids[p:]
        or any(type(t) is not int or t < 0 for t in example.input_ids)
    ):
        raise ValueError("Invalid assistant-only SFT labels/split")
    return example.input_ids[:-1], example.labels[p:]


def train_records(path: Path) -> list[dict[str, Any]]:
    """Select train records first; stop at frozen train count, never inspect held-out paths."""
    manifest = json.loads(path.with_suffix(".manifest.json").read_text())
    if digest(path) != manifest["data_sha256"]:
        raise ValueError("Frozen corpus hash mismatch")
    expected = manifest["split_counts"]["train"]
    records = []
    with path.open() as stream:
        for line in stream:
            r = json.loads(line)
            if r["split"] != "train":
                continue
            if hashlib.sha256(r["board"].encode()).hexdigest() != r["board_sha256"]:
                raise ValueError("Training origin hash mismatch")
            if family_id(r["board"]) != r["family"]:
                raise ValueError("Training family mismatch")
            records.append(r)
            if len(records) == expected:
                break
    if not records or len(records) != expected:
        raise ValueError("Incomplete frozen train split")
    return records


class TeacherPolicy:
    def __init__(self, actions: str, tokenizer: Any) -> None:
        self.actions = iter(actions)
        self.tokenizer = tokenizer

    def generate(self, messages: Sequence[Message], limits: GenerationLimits) -> Generation:
        action = next(self.actions)
        chat = [{"role": m.role, "content": m.content} for m in messages]
        prompt = self.tokenizer.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True
        )
        prefix = tuple(self.tokenizer.encode(prompt, add_special_tokens=False))
        target = tuple(self.tokenizer.encode(action, add_special_tokens=False))
        target += (self.tokenizer.eos_token_id,)
        # Check alignment against the *whole* real chat template, not substring matching.
        full = self.tokenizer.apply_chat_template(
            chat + [{"role": "assistant", "content": action}],
            tokenize=True,
            add_generation_prompt=False,
        )
        combined = prefix + target
        if tuple(full[: len(combined)]) != combined:
            raise ValueError("Assistant token boundary does not match complete chat template")
        if tuple(full[len(combined) :]) != tuple(
            self.tokenizer.encode("\n", add_special_tokens=False)
        ):
            raise ValueError("Unexpected framing after assistant EOS")
        if (
            len(prefix) > limits.prompt_tokens
            or len(target) > limits.new_tokens
            or len(prefix) + len(target) > limits.total_tokens
        ):
            raise TokenLimit("teacher trajectory cannot fit rollout budgets")
        return Generation(action, prompt, prefix, target)


def build_examples(
    record: dict[str, Any], tokenizer: Any, config: dict[str, Any], sequence_cap: int
) -> tuple[list[SFTExample], str, int]:
    if record["split"] != "train":
        raise ValueError("Validation/test may not generate training descendants")
    # Independently verify original path before consuming it as supervision.
    game = Game(record["board"], config["rollout"]["action_budget"])
    for action in record["solution"]:
        result = game.step(action)
        if result.result not in ("moved", "pushed"):
            raise ValueError("Teacher path has an illegal attempt")
    if not game.observe().solved:
        raise ValueError("Unverified teacher solution")
    trajectory = rollout(
        record["board"],
        TeacherPolicy(record["solution"], tokenizer),
        RolloutConfig(**config["rollout"]),
        RewardConfig(**config["rewards"]),
        config["system_prompt"],
    )
    if not trajectory.solved:
        raise ValueError("Teacher rollout truncated before solve")
    verify_trajectory(trajectory.to_json())
    examples = []
    excluded = 0
    for i, turn in enumerate(trajectory.turns):
        g = turn.generation
        ids = g.prompt_ids + g.completion_ids
        if len(ids) > sequence_cap:
            excluded += 1
            continue
        example = SFTExample(
            record["board_sha256"],
            record["family"],
            "train",
            i,
            turn.action,
            g.prompt,
            ids,
            (-100,) * len(g.prompt_ids) + g.completion_ids,
            len(g.prompt_ids),
        )
        causal_parts(example)
        examples.append(example)
    return examples, trajectory.to_json(), excluded


def load_examples(path: Path) -> list[SFTExample]:
    manifest = json.loads(path.with_suffix(".manifest.json").read_text())
    if digest(path) != manifest["examples_sha256"]:
        raise ValueError("SFT data hash mismatch")
    examples = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        example = SFTExample(
            **(r | {"input_ids": tuple(r["input_ids"]), "labels": tuple(r["labels"])})
        )
        causal_parts(example)
        examples.append(example)
    if len(examples) != manifest["examples"] or not examples:
        raise ValueError("SFT dataset count mismatch")
    return examples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Never overwrite SFT training data")
    cfg = json.loads(args.config.read_text())
    baseline_path = Path(cfg["baseline_config"])
    if digest(baseline_path) != cfg["baseline_config_sha256"]:
        raise ValueError("Fixed baseline prompt/settings changed")
    baseline = json.loads(baseline_path.read_text())
    download = json.loads(Path(baseline["model_download_receipt"]).read_text())
    hf = importlib.import_module("transformers")
    tokenizer = hf.AutoTokenizer.from_pretrained(
        download["snapshot"], local_files_only=True, trust_remote_code=False
    )
    records = train_records(Path(cfg["corpus"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    examples, excluded, traces = [], 0, []
    for record in records:
        generated, trace, dropped = build_examples(record, tokenizer, baseline, cfg["sequence_cap"])
        examples.extend(generated)
        traces.append(
            json.dumps(
                {
                    "origin": record["board_sha256"],
                    "family": record["family"],
                    "split": "train",
                    "trajectory": json.loads(trace),
                },
                sort_keys=True,
            )
        )
        excluded += dropped
    with args.output.open("x") as stream:
        stream.write("".join(json.dumps(asdict(e), sort_keys=True) + "\n" for e in examples))
    trace_path = args.output.with_name("train-teacher-trajectories.jsonl")
    trace_path.write_text("\n".join(traces) + "\n")
    manifest = {
        "status": "PARTIAL",
        "source_split": "train",
        "train_levels": len(records),
        "examples": len(examples),
        "excluded_over_cap": excluded,
        "sequence_cap": cfg["sequence_cap"],
        "max_sequence": max(len(e.input_ids) for e in examples),
        "examples_sha256": digest(args.output),
        "traces_sha256": digest(trace_path),
        "corpus_sha256": digest(Path(cfg["corpus"])),
        "baseline_config_sha256": digest(baseline_path),
        "model_revision": download["revision"],
        "config_sha256": digest(args.config),
        "families": sorted({e.family for e in examples}),
        "supervision": "current assistant action tokens plus one EOS only; all prefix masked -100",
    }
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps({k: v for k, v in manifest.items() if k != "families"}, sort_keys=True))


if __name__ == "__main__":
    main()
