"""Audit the returned train-only rollouts and save exact-history recovery candidates."""

import importlib
import json
from collections import Counter
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from sokoban.model_baseline import digest
from sokoban.recovery import continuation, distance, replay_histories, transition_kind
from sokoban.rollout import verify_trajectory
from sokoban.sft_data import SFTExample, causal_parts
from sokoban.solver import SearchBudget, solve

ROOT = Path("results/recovery-study-v1")
DATA = Path("data/generated/recovery-study-v1/payload")


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def main():
    plan = json.loads((DATA / "plan.json").read_text())
    baseline = json.loads((DATA / "baseline.json").read_text())
    levels = json.loads((DATA / "starts.json").read_text())
    train = {r["board_sha256"]: r for r in levels}
    seeds = json.loads((ROOT / "completed.json").read_text())
    assert seeds == plan["seeds"]
    manifest = Path(baseline["model_download_receipt"])
    assert digest(manifest) == baseline["model_download_sha256"]
    snapshot = json.loads(manifest.read_text())
    for name, info in snapshot["files"].items():
        if name != "model.safetensors":
            assert digest(Path(snapshot["snapshot"]) / name) == info["sha256"]
    tokenizer = importlib.import_module("transformers").AutoTokenizer.from_pretrained(
        snapshot["snapshot"], local_files_only=True, trust_remote_code=False
    )
    budget = SearchBudget(**plan["solver_budget"])

    @lru_cache(maxsize=5000)
    def search(board):
        return solve(board, budget)

    examples = []
    reports = []
    exclusions = Counter()
    by_prompt = {}
    for seed in seeds:
        directory = ROOT / f"seed-{seed}-returned"
        hashes = json.loads((directory / "output-manifest.json").read_text())
        assert all(digest(directory / f) == h for f, h in hashes.items())
        meta = json.loads((directory / "collection.json").read_text())
        assert meta["optimizer_updates"] == 0
        assert meta["input_manifest_sha256"] == digest(DATA / "input-manifest.json")
        rows = [
            json.loads(line) for line in (directory / "episodes.jsonl").read_text().splitlines()
        ]
        assert [row["origin"] for row in rows] == list(train)
        for row in rows:
            parent = train[row["origin"]]
            assert row["split"] == parent["split"] == "train"
            assert row["family"] == parent["family"] and row["seed"] == seed
            assert row["adapter_sha256"] == plan["adapters"][str(seed)]
            t = verify_trajectory(json.dumps(row["trajectory"]))
            assert t.initial_board == parent["board"]
            assert asdict(t.config) == baseline["rollout"]
            assert asdict(t.reward_config) == baseline["rewards"]
            assert t.system_prompt == baseline["system_prompt"]
            histories = replay_histories(t, tokenizer)
            distances = [search(h.board) for h in histories]
            assert distances[0].status == "solved"
            first_recoverable = first_detour = first_push = first_action_loss = None
            annotations = []
            repeated_tail = 0
            seen = {histories[0].board}
            for i, turn in enumerate(t.turns):
                before, after = histories[i : i + 2]
                before_result, after_result = distances[i : i + 2]
                result = turn.result.observation.result
                kind = transition_kind(before_result, after_result, result)
                d0, d1 = distance(before_result), distance(after_result)
                repeated = after.board in seen
                repeated_tail = repeated_tail + 1 if repeated else 0
                seen.add(after.board)
                annotation = {
                    "turn": i + 1,
                    "output": turn.generation.text,
                    "action": turn.action,
                    "engine_result": result,
                    "kind": kind,
                    "before": before.board,
                    "after": after.board,
                    "distance_before": d0,
                    "distance_after": d1,
                    "solver_before": before_result.status,
                    "solver_after": after_result.status,
                    "proof_or_cut": after_result.reason,
                    "actions_left": after.actions_left,
                    "repeated_result_board": repeated,
                }
                annotations.append(annotation)
                if kind == "irreversible_push" and first_push is None:
                    first_push = i
                if (
                    first_action_loss is None
                    and d0 is not None
                    and d1 is not None
                    and d0 <= before.actions_left
                    and d1 > after.actions_left
                ):
                    first_action_loss = i
                want_recovery = first_recoverable is None or (
                    kind == "detour" and first_detour is None
                )
                if kind in ("detour", "blocked", "invalid_output") and want_recovery:
                    assert after_result.actions
                    fits, _ = continuation(t, after, after_result.actions, tokenizer)
                    annotation["recovery_witness"] = fits
                    if fits == "fits":
                        if first_recoverable is None:
                            first_recoverable = i
                        if kind == "detour" and first_detour is None:
                            first_detour = i
            if t.solved:
                outcome = "solved"
            elif first_push is not None:
                outcome = "irreversible_push"
            elif any(r.status == "search_budget_exhausted" for r in distances):
                outcome = "solver_unknown"
            elif t.stop_reason != "action_budget":
                outcome = "token_truncation"
            elif repeated_tail >= plan["repeated_tail_minimum"]:
                outcome = "repetition_to_action_limit"
            else:
                outcome = "other_action_limit"
            report = {
                "origin": row["origin"],
                "seed": seed,
                "split": "train",
                "adapter_sha256": row["adapter_sha256"],
                "outcome": outcome,
                "bucket": parent["bucket"],
                "stop_reason": t.stop_reason,
                "turns": len(t.turns),
                "prompt_tokens": t.prompt_tokens,
                "output_tokens": t.output_tokens,
                "repeated_tail": repeated_tail,
                "repeated_tail_results": dict(
                    Counter(
                        a["engine_result"] for a in annotations[len(annotations) - repeated_tail :]
                    )
                ),
                "first_recoverable": first_recoverable,
                "first_board_detour": first_detour,
                "first_irreversible_push": first_push,
                "first_action_infeasible": first_action_loss,
                "annotations": annotations,
            }
            reports.append(report)
            if t.solved:
                continue
            # Save at most one true board detour (or one recoverable format/blocked
            # mistake if no detour) and one pre-push example per failed episode.
            recover = first_detour if first_detour is not None else first_recoverable
            locations = [
                (
                    "after_detour" if first_detour is not None else "after_stall",
                    recover + 1 if recover is not None else None,
                ),
                ("before_irreversible_push", first_push),
            ]
            for kind, index in locations:
                if index is None:
                    continue
                if index >= len(t.turns):
                    exclusions[kind + "/no_recorded_next_prompt"] += 1
                    continue
                history = histories[index]
                witness = distances[index].actions
                assert witness
                feasibility, target = continuation(t, history, witness, tokenizer)
                if feasibility != "fits" or target is None:
                    exclusions[kind + "/" + feasibility] += 1
                    continue
                original = t.turns[index].generation
                assert (original.prompt, original.prompt_ids) == (target.prompt, target.prompt_ids)
                assert target.completion_ids == (
                    tokenizer.encode(witness[0], add_special_tokens=False)[0],
                    tokenizer.eos_token_id,
                )
                full_ids = target.prompt_ids + target.completion_ids
                if len(full_ids) > plan["max_supervised_sequence"]:
                    exclusions[kind + "/over_2048"] += 1
                    continue
                key = (row["origin"], target.prompt, witness[0])
                provenance = {
                    "kind": kind,
                    "episode_seed": seed,
                    "adapter_sha256": row["adapter_sha256"],
                    "turn": index,
                    "model_action_at_label": t.turns[index].action,
                }
                if key in by_prompt:
                    by_prompt[key]["sources"].append(provenance)
                    continue
                example = SFTExample(
                    row["origin"],
                    row["family"],
                    "train",
                    index,
                    witness[0],
                    target.prompt,
                    full_ids,
                    (-100,) * len(target.prompt_ids) + target.completion_ids,
                    len(target.prompt_ids),
                )
                causal_parts(example)
                candidate = {
                    "sources": [provenance],
                    "board": history.board,
                    "actions_left": history.actions_left,
                    "history": [asdict(m) for m in history.messages],
                    "witness_scoring_only": witness,
                    "example": asdict(example),
                }
                examples.append(candidate)
                by_prompt[key] = candidate

    with (ROOT / "recovery-candidates.jsonl").open("x") as stream:
        for row in examples:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    write(ROOT / "annotated-episodes.json", reports)
    summary = {
        "episodes": len(reports),
        "unique_training_boards": len(train),
        "outcomes": dict(Counter(r["outcome"] for r in reports)),
        "by_seed": {
            seed: dict(Counter(r["outcome"] for r in reports if r["seed"] == seed))
            for seed in seeds
        },
        "failed_with_recoverable_mistake": sum(
            r["outcome"] != "solved" and r["first_recoverable"] is not None for r in reports
        ),
        "failed_with_board_detour": sum(
            r["outcome"] != "solved" and r["first_board_detour"] is not None for r in reports
        ),
        "totals": {
            k: sum(r[k] for r in reports) for k in ("turns", "prompt_tokens", "output_tokens")
        },
        "unknown_state_visits": sum(
            a["solver_after"] == "search_budget_exhausted"
            for r in reports
            for a in r["annotations"]
        ),
        "examples_by_kind": dict(
            Counter(kind for row in examples for kind in {p["kind"] for p in row["sources"]})
        ),
        "unique_examples": len(examples),
        "merged_candidate_occurrences": sum(len(row["sources"]) - 1 for row in examples),
        "candidate_exclusions": dict(exclusions),
        "solver_cache": search.cache_info()._asdict(),
        "analysis_definition": {
            "recoverable": "shortest solver witness replayed with original remaining budgets",
            "repetition": "action truncation with at least four consecutive repeated result boards",
            "detour": "legal move or push not reducing exact shortest distance by one",
            "indices": "first_* fields are zero-based indices into annotations",
        },
    }
    write(ROOT / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
