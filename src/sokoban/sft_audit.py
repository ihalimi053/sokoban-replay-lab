"""CPU-only teacher-step accounting; historical inputs are never rewritten."""

from __future__ import annotations

import argparse
import importlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .engine import Game
from .model_baseline import digest, source_fingerprints
from .sft_data import SFTExample, build_examples, causal_parts, load_examples, train_records


def complete_gate(examples: list[SFTExample], expected: int, cap: int, eos: int) -> None:
    """Fail closed on a missing/duplicate step, masked action, or context overflow."""
    if len(examples) != expected or len({(e.origin, e.turn) for e in examples}) != expected:
        raise ValueError("Missing or duplicated expected steps")
    for e in examples:
        _, targets = causal_parts(e)
        if len(e.input_ids) > cap or len(targets) != 2 or targets[-1] != eos:
            raise ValueError("Context policy or action/EOS supervision failed")


def audit_record(
    record: dict[str, Any], tokenizer: Any, baseline: dict[str, Any], cap: int
) -> tuple[list[SFTExample], dict[str, Any], list[dict[str, Any]]]:
    expected = len(record["solution"])
    if expected != record["solution_length"]:
        raise ValueError("Solver path length mismatch")
    # Reconstruct the teacher with the frozen production prompt/engine, not saved labels.
    historical, encoded, excluded = build_examples(record, tokenizer, baseline, 1024)
    corrected, regenerated, corrected_excluded = build_examples(record, tokenizer, baseline, cap)
    if encoded != regenerated or corrected_excluded:
        raise ValueError("Corrected full history still drops an action")
    complete_gate(corrected, expected, cap, tokenizer.eos_token_id)
    trace = json.loads(encoded)
    if len(trace["turns"]) != expected or not trace["solved"]:
        raise ValueError("Incomplete demonstration")
    old = {e.turn: e for e in historical}
    if len(old) != len(historical) or expected - len(old) != excluded:
        raise ValueError("Unexpected historical duplicate/drop")
    game = Game(record["board"], baseline["rollout"]["action_budget"])
    ledger = []
    for e, turn in zip(corrected, trace["turns"], strict=True):
        result = game.step(e.action)
        if (
            result.result not in ("moved", "pushed")
            or result.board != turn["result"]["observation"]["board"]
        ):
            raise ValueError("Demonstration replay mismatch")
        target = tuple(tokenizer.encode(e.action, add_special_tokens=False)) + (
            tokenizer.eos_token_id,
        )
        if e.input_ids[e.prompt_length :] != target or e.labels[e.prompt_length :] != target:
            raise ValueError("Action tokenization/supervision mismatch")
        retained = e.turn in old
        if retained and old[e.turn] != e:
            raise ValueError("Historical retained bytes differ")
        if retained != (len(e.input_ids) <= 1024):
            raise ValueError("First dropping stage differs from context retention")
        terminal = e.turn == expected - 1
        if terminal and (not result.solved or result.result != "pushed"):
            raise ValueError("Missing final push")
        ledger.append(
            {
                "origin": e.origin,
                "family": e.family,
                "split": "train",
                "turn": e.turn,
                "action": e.action,
                "type": "push" if result.result == "pushed" else "walk",
                "terminal": terminal,
                "generated": True,
                "solver_filtered": False,
                "tokenized": True,
                "sequence_tokens": len(e.input_ids),
                "historical_retained": retained,
                "historical_supervised": retained,
                "first_historical_drop": None if retained else "retention_sequence_cap",
                "drop_reason": None if retained else "full prompt + action + EOS exceeds1024",
                "corrected_retained": True,
                "corrected_supervised": True,
                "action_token_ids": list(target[:-1]),
                "eos_token_id": target[-1],
                "supervised_tokens": len(target),
            }
        )
    return corrected, trace, ledger


def run(output: Path, cap: int) -> None:
    if output.exists() or cap != 2048:
        raise ValueError("New version only; declared context policy2048 required")
    baseline_path = Path("configs/baseline-v1.json")
    baseline = json.loads(baseline_path.read_text())
    historical_path = Path("data/generated/sft-v1/train.jsonl")
    historical = load_examples(historical_path)
    steps_path = Path("results/sft-v1/pilot/steps.jsonl")
    indices = [
        i for s in steps_path.read_text().splitlines() for i in json.loads(s)["example_indices"]
    ]
    if len(indices) != 512 or len(set(indices)) != 512:
        raise ValueError("Historical pilot subset not reconstructed")
    preserved = [
        historical_path,
        historical_path.with_suffix(".manifest.json"),
        steps_path,
        Path("data/generated/sft-v1/train-teacher-trajectories.jsonl"),
    ]
    for directory in [
        "checkpoints/sokoban-qwen05b-sft-v1",
        "checkpoints/sokoban-qwen05b-memorization-v1",
    ]:
        preserved.extend(p for p in Path(directory).rglob("*") if p.is_file())
    before = {str(p): digest(p) for p in preserved}
    download = json.loads(Path(baseline["model_download_receipt"]).read_text())
    tokenizer = importlib.import_module("transformers").AutoTokenizer.from_pretrained(
        download["snapshot"], local_files_only=True, trust_remote_code=False
    )
    examples: list[SFTExample] = []
    ledgers: list[dict[str, Any]] = []
    traces = []
    per_level = []
    records = train_records(Path("data/generated/cpu-v1/levels.jsonl"))
    for r in records:
        made, trace, ledger = audit_record(r, tokenizer, baseline, cap)
        examples.extend(made)
        ledgers.extend(ledger)
        traces.append(
            {
                "origin": r["board_sha256"],
                "family": r["family"],
                "split": "train",
                "trajectory": trace,
            }
        )
        per_level.append(
            {
                "origin": r["board_sha256"],
                "family": r["family"],
                "expected": len(ledger),
                "historical_retained": sum(x["historical_retained"] for x in ledger),
                "corrected_supervised": len(made),
                "types": {
                    kind: {
                        "expected": sum(x["type"] == kind for x in ledger),
                        "historical_retained": sum(
                            x["type"] == kind and x["historical_retained"] for x in ledger
                        ),
                        "corrected_supervised": sum(x["type"] == kind for x in ledger),
                    }
                    for kind in ["walk", "push"]
                },
            }
        )
    complete_gate(examples, sum(r["solution_length"] for r in records), cap, tokenizer.eos_token_id)
    actual = {(e.origin, e.turn): e for e in historical}
    reconstructed = {(e.origin, e.turn): e for e in examples if len(e.input_ids) <= 1024}
    if actual != reconstructed or len(actual) != len(historical):
        raise ValueError("Historical retained dataset cannot be reproduced exactly")
    if before != {str(p): digest(p) for p in preserved}:
        raise ValueError("Historical data/checkpoint mutation")
    output.mkdir(parents=True)

    def jsonl(name: str, values: list[Any]) -> None:
        (output / name).write_text("".join(json.dumps(v, sort_keys=True) + "\n" for v in values))

    jsonl("train.jsonl", [asdict(e) for e in examples])
    jsonl("train-teacher-trajectories.jsonl", traces)
    jsonl("step-ledger.jsonl", ledgers)
    jsonl(
        "omitted-terminals.jsonl",
        [x for x in ledgers if x["terminal"] and not x["historical_retained"]],
    )
    jsonl("historical-512-subset.jsonl", [asdict(historical[i]) for i in indices])
    (output / "per-level.json").write_text(json.dumps(per_level, indent=2) + "\n")
    manifest = {
        "status": "PARTIAL",
        "version": "sft-complete-v2",
        "source_split": "train",
        "context_policy": {
            "historical_cap": 1024,
            "corrected_cap": cap,
            "handling": (
                "preserve full histories; cap2048; no truncation/reset/filtering; "
                "Kaggle fit unmeasured"
            ),
        },
        "train_levels": len(records),
        "expected_steps": len(ledgers),
        "examples": len(examples),
        "historical_retained": len(historical),
        "historical_pilot_subset": len(indices),
        "historical_dropped": len(ledgers) - len(historical),
        "omitted_terminal_actions": sum(
            x["terminal"] and not x["historical_retained"] for x in ledgers
        ),
        "corrected_terminal_actions": sum(x["terminal"] for x in ledgers),
        "supervised_tokens": sum(x["supervised_tokens"] for x in ledgers),
        "historical_supervised_tokens": sum(len(causal_parts(e)[1]) for e in historical),
        "max_sequence": max(len(e.input_ids) for e in examples),
        "excluded_over_cap": 0,
        "counts_by_type": {
            kind: {
                "expected": sum(x["type"] == kind for x in ledgers),
                "historical_retained": sum(
                    x["type"] == kind and x["historical_retained"] for x in ledgers
                ),
                "corrected_supervised": sum(x["type"] == kind for x in ledgers),
            }
            for kind in ["walk", "push"]
        },
        "counts_by_action": dict(Counter(x["action"] for x in ledgers)),
        "examples_sha256": digest(output / "train.jsonl"),
        "files_sha256": {str(p): digest(p) for p in output.iterdir()},
        "historical_preserved_sha256": before,
        "baseline_config_sha256": digest(baseline_path),
        "model_revision": baseline["model_revision"],
        "corpus_sha256": digest(Path("data/generated/cpu-v1/levels.jsonl")),
        "source_sha256": source_fingerprints(),
        "validation_test_access": False,
        "GPU_or_model_forward": False,
        "duplicate_step_keys": 0,
        "supervision": "current assistant action plusEOS only; full prompt masked-100",
    }
    (output / "train.manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                k: v
                for k, v in manifest.items()
                if k not in ["source_sha256", "files_sha256", "historical_preserved_sha256"]
            },
            sort_keys=True,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequence-cap", type=int, default=2048)
    args = parser.parse_args()
    run(args.output, args.sequence_cap)


if __name__ == "__main__":
    main()
