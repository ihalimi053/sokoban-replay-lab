"""CPU-only frozen paired-data preparation; no model forward or test selection."""

import importlib
import json
import random
from dataclasses import asdict
from pathlib import Path

from sokoban.engine import Game
from sokoban.fresh_reset import batches, reset_example, reset_messages
from sokoban.memorization import Oracle
from sokoban.model_baseline import digest, public_levels, source_fingerprints
from sokoban.sft_data import causal_parts, load_examples

ROOT = Path("data/generated/fresh-reset-v1")


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def jsonl(path, values):
    path.write_text("".join(json.dumps(v, sort_keys=True, allow_nan=False) + "\n" for v in values))


def main():
    ROOT.mkdir(parents=True, exist_ok=False)
    b = json.loads(Path("configs/baseline-v1.json").read_text())
    download = json.loads(Path(b["model_download_receipt"]).read_text())
    tokenizer = importlib.import_module("transformers").AutoTokenizer.from_pretrained(
        download["snapshot"], local_files_only=True, trust_remote_code=False
    )
    examples = load_examples(Path("data/generated/sft-complete-v2/train.jsonl"))
    assert len(examples) == 1153 and max(len(e.input_ids) for e in examples) == 1859
    traces = [
        json.loads(line)
        for line in Path("data/generated/sft-complete-v2/train-teacher-trajectories.jsonl")
        .read_text()
        .splitlines()
    ]
    by_key = {(e.origin, e.turn): e for e in examples}
    a, reset, ledger = [], [], []
    terminal = 0
    for row in traces:
        from sokoban.rollout import verify_trajectory

        t = verify_trajectory(json.dumps(row["trajectory"]))
        assert row["split"] == "train" and t.solved
        game = Game(t.initial_board, 40)
        for i, turn in enumerate(t.turns):
            e = by_key[row["origin"], i]
            assert e.action == turn.action
            assert e.prompt == turn.generation.prompt
            assert e.input_ids == turn.generation.prompt_ids + turn.generation.completion_ids
            assert e.labels[e.prompt_length :] == (
                tokenizer.encode(e.action, add_special_tokens=False)[0],
                tokenizer.eos_token_id,
            )
            causal_parts(e)
            board = game.observe().board
            final = i == len(t.turns) - 1
            if final:
                terminal += 1
            if i:
                fresh = reset_example(e, board, tokenizer, b)
                assert len(fresh.input_ids) <= 2048
                a.append(asdict(e))
                reset.append(asdict(fresh))
                ledger.append(
                    {
                        "origin": e.origin,
                        "family": e.family,
                        "split": "train",
                        "turn": i,
                        "board": board,
                        "action": e.action,
                        "terminal": final,
                        "history_tokens": len(e.input_ids),
                        "reset_tokens": len(fresh.input_ids),
                    }
                )
            game.step(e.action)
        assert game.observe().solved
    assert terminal == 160 and len(a) == len(reset) == 993
    assert sum(r["terminal"] for r in ledger) == 155
    jsonl(ROOT / "pass1.jsonl", [asdict(e) for e in examples])
    jsonl(ROOT / "pass2-A.jsonl", a)
    jsonl(ROOT / "pass2-B.jsonl", reset)
    jsonl(ROOT / "pair-ledger.jsonl", ledger)
    # Select fixed midpoint of a shortest solution for every validation level, with
    # no model outcomes consulted. Solver fields are scoring-only, never messages.
    levels = public_levels(Path("data/generated/cpu-v1/levels.jsonl"), "validation", 40)
    assert len(levels) == 40
    oracle = Oracle()
    probes = []
    from sokoban.solver import SearchBudget, solve

    for level in levels:
        solution = solve(level.board, SearchBudget(10000, 20000, 80))
        assert solution.status == "solved" and solution.actions is not None
        if len(solution.actions) == 1:
            continue
        offset = max(1, len(solution.actions) // 2)
        assert offset < len(solution.actions)
        game = Game(level.board, 40)
        for action in solution.actions[:offset]:
            game.step(action)
        board = game.observe().board
        scored = oracle.score(board)
        assert scored["complete"] and scored["good_actions"]
        messages = [asdict(m) for m in reset_messages(board, b)]
        probes.append(
            {
                "origin": level.board_sha256,
                "split": "validation",
                "offset": offset,
                "board": board,
                "messages": messages,
                "scoring_only": scored,
            }
        )
    jsonl(ROOT / "validation-starts.jsonl", [asdict(level) for level in levels])
    jsonl(ROOT / "validation-probes.jsonl", probes)
    write(ROOT / "baseline.json", b)
    old = json.loads(Path("configs/sft-v1.json").read_text())
    smoke = json.loads(Path("data/generated/colab-smoke-v1/payload/plan.json").read_text())
    seeds = [71001, 71002, 71003]
    orders = {}
    for seed in seeds:
        rng = random.Random(seed)
        first = list(range(1153))
        second = list(range(993))
        rng.shuffle(first)
        rng.shuffle(second)
        orders[str(seed)] = {"pass1": first, "pass2": second}
    plan = {
        "version": 1,
        "name": "fresh-reset-v1",
        "seeds": seeds,
        "model_id": b["model_id"],
        "model_revision": b["model_revision"],
        "model_files": smoke["model_files"],
        "packages": smoke["packages"],
        "expected_torch": "2.14.1+cu130",
        "lora": old["lora"],
        "optimizer": old["optimizer"],
        "gradient_accumulation": 4,
        "sequence_cap": 2048,
        "pass1_examples": 1153,
        "pass2_examples": 993,
        "pass1_updates": len(batches(list(range(1153)), 4)),
        "pass2_updates": len(batches(list(range(993)), 4)),
        "schedule": "constant LambdaLR; continuous counter across both passes",
        "orders": orders,
        "checkpoint_selection": "last after exact two complete passes only",
        "shared_first_pass": True,
        "arm_order": ["A", "B"],
        "global_free_wall_seconds": 14400,
        "pair_hard_seconds": 7200,
        "pair_cli_seconds": 7320,
        "resource_cleanup_grace_seconds": 240,
        "wall_scope": (
            "14400s allocation/upload/setup/pairs/evaluation/download; cleanup up to240s extra"
        ),
        "continuation_rule": (
            "only elapsed setup+first complete pair+download and quota; "
            "reserve1.25x firstpair per remaining pair plus300s; never consult metrics"
        ),
        "primary": "free-play solves/40 validation starts with unchanged baseline",
        "secondary": (
            "one deterministic midpoint per validation shortest path of length>=2; "
            "fresh-reset greedy optimal-action membership over all equally good actions"
        ),
        "uncertainty": (
            "paired board-cluster bootstrap: resample40boards jointly across "
            "all completed seeds,10000draws seed71888; exploratory95percentile; "
            "per-seed paired gains/losses"
        ),
        "input_changes": [
            "remove previous user/assistant messages and action-result feedback",
            "remaining actions reset to40 rather than40-turn",
            "remaining output tokens reset to160 rather than160-2*turn",
            "remaining total tokens reset to100000 rather than history cumulative usage",
        ],
        "input_unchanged": [
            "current board incl goals/player/crates",
            "system prompt",
            "Reply with one U/D/L/R instruction",
            "assistant action+EOS target",
            "chat template",
            "origin/family/split provenance outside model inputs",
        ],
        "no_test": True,
        "grpo_paused": True,
        "no_local_gpu": True,
    }
    write(ROOT / "plan.json", plan)
    prepared = {
        "status": "PARTIAL_PENDING_INDEPENDENT_REVIEW",
        "source_sha256": source_fingerprints(),
        "audited_train_sha256": digest(Path("data/generated/sft-complete-v2/train.jsonl")),
        "baseline_sha256": digest(Path("configs/baseline-v1.json")),
        "expected_retained_supervised": {"pass1": 1153, "pass2_each": 993},
        "terminal_pushes": {"pass1": 160, "pass2_each": 155, "initial_only": 5},
        "supervised_tokens": {"pass1": 2306, "pass2_each": 1986},
        "max_sequences": {
            "pass1": max(len(e.input_ids) for e in examples),
            "A": max(len(e["input_ids"]) for e in a),
            "B": max(len(e["input_ids"]) for e in reset),
        },
        "tokens": {
            "pass1": sum(len(e.input_ids) - 1 for e in examples),
            "A": sum(len(e["input_ids"]) - 1 for e in a),
            "B": sum(len(e["input_ids"]) - 1 for e in reset),
        },
        "validation_levels": 40,
        "secondary_states": len(probes),
        "test_access": False,
        "files_sha256": {p.name: digest(p) for p in ROOT.iterdir() if p.is_file()},
    }
    write(ROOT / "prepared.json", prepared)
    print(
        json.dumps(
            {k: v for k, v in prepared.items() if k not in ["source_sha256", "files_sha256"]}
        )
    )


if __name__ == "__main__":
    main()
