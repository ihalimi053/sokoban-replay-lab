"""CPU-only transfer diagnosis from accepted raw episodes and training labels."""

import hashlib
import importlib
import io
import json
import zipfile
from collections import Counter
from functools import lru_cache
from itertools import combinations
from pathlib import Path

from fresh_reset_job import write

from sokoban.recovery import continuation, distance, replay_histories
from sokoban.rollout import verify_trajectory
from sokoban.solver import SearchBudget, solve

ROOT = Path("results/transfer-diagnosis-v1")
PREVIOUS = Path("results/recovery-sft-v1")
DATA = Path("data/generated/recovery-sft-v1/payload")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def bound(path, manifest):
    expected = manifest["artifacts_sha256"].get(str(path)) or manifest.get(
        "raw_output_bindings", {}
    ).get(str(path))
    assert expected and sha(path) == expected, path


@lru_cache(maxsize=8000)
def search(board):
    return solve(board, SearchBudget(10000, 20000, 80))


def consequence(before_board, after_board, remaining, result, action):
    before, after = search(before_board), search(after_board)
    d0, d1 = distance(before), distance(after)
    if before.status == "search_budget_exhausted" or after.status == "search_budget_exhausted":
        kind = "unknown"
    elif before.status == "proven_unsolvable":
        kind = "already_proven_deadlock"
    elif after.status == "proven_unsolvable":
        kind = "proven_deadlock"
    elif d0 is not None and d1 is not None and d0 <= remaining + 1 and d1 > remaining:
        kind = "loss_within_action_budget"
    elif result == "invalid_action":
        kind = "invalid_output"
    elif result == "blocked":
        kind = "blocked"
    elif d0 is not None and d1 == d0 - 1:
        kind = "good_move"
    else:
        kind = "distance_detour"
    return {
        "kind": kind,
        "before": before_board,
        "after": after_board,
        "action": action,
        "engine_result": result,
        "distance_before": d0,
        "distance_after": d1,
        "remaining_actions": remaining,
        "solver_before": before.status,
        "solver_after": after.status,
        "proof_or_cut": after.reason,
        "action_budget_recoverable": d1 is not None and d1 <= remaining,
    }


def annotate(t):
    before = t.initial_board
    out = []
    for i, turn in enumerate(t.turns, 1):
        obs = turn.result.observation
        entry = consequence(before, obs.board, obs.remaining, obs.result, turn.action)
        entry.update(turn=i, raw_output=turn.generation.text, invalid=turn.invalid_output)
        out.append(entry)
        before = obs.board
    return out


def divergence(left, right, label_left, label_right):
    shared_board = left.initial_board
    for i, (a, b) in enumerate(zip(left.turns, right.turns, strict=False), 1):
        if (a.action, a.generation.text, a.generation.completion_ids) == (
            b.action,
            b.generation.text,
            b.generation.completion_ids,
        ):
            shared_board = a.result.observation.board
            continue
        consequences = {}
        for name, turn in [(label_left, a), (label_right, b)]:
            obs = turn.result.observation
            consequences[name] = consequence(
                shared_board, obs.board, obs.remaining, obs.result, turn.action
            )
            consequences[name]["raw_output"] = turn.generation.text
        return {
            "turn": i,
            "shared_board": shared_board,
            "arms": consequences,
            "equivalent_good_moves": all(c["kind"] == "good_move" for c in consequences.values()),
        }
    raise ValueError("Different solve outcome without a divergent attempted output")


def first_kind(annotations, kinds):
    return next((a["turn"] for a in annotations if a["kind"] in kinds), None)


def main():
    ROOT.mkdir(exist_ok=False)
    manifest = read(PREVIOUS / "manifest.json")
    assert manifest["status"] == "VERIFIED"
    assert sha(PREVIOUS / "manifest.json") == read(PREVIOUS / "receipt.json")["manifest_sha256"]
    for name in ("analysis.json", "design.json", "completed.json"):
        bound(PREVIOUS / name, manifest)
    plan = read(DATA / "plan.json")
    starts = rows(DATA / "validation-starts.jsonl")
    assert len(starts) == 40 and all(r["split"] == "validation" for r in starts)
    by_id = {r["board_sha256"]: r["board"] for r in starts}
    trajectories, all_annotations = {}, {}
    findings, format_71003, format_71002 = [], [], []
    invalid_moves = []
    summary = {}
    for item in read(PREVIOUS / "completed.json"):
        seed = item["seed"]
        archive_path = Path(item["archive"])
        assert sha(archive_path) == item["sha256"]
        with zipfile.ZipFile(Path("results/fresh-reset-v1") / f"seed-{seed}-returned.zip") as z:
            raw = z.read("episodes-A.jsonl")
            assert (
                hashlib.sha256(raw).hexdigest() == plan["references"][str(seed)]["episodes_sha256"]
            )
            groups = {"before": [json.loads(line) for line in io.BytesIO(raw)]}
        with zipfile.ZipFile(archive_path) as z:
            for arm in ("control", "recovery"):
                groups[arm] = [
                    json.loads(line) for line in io.BytesIO(z.read(f"episodes-{arm}.jsonl"))
                ]
        for arm, episodes in groups.items():
            assert len(episodes) == 40 and [r["level"] for r in episodes] == list(by_id)
            for row in episodes:
                t = verify_trajectory(json.dumps(row["trajectory"]))
                assert t.initial_board == by_id[row["level"]]
                key = seed, arm, row["level"]
                trajectories[key] = t
                all_annotations[key] = annotate(t)
        for a, b in combinations(("before", "control", "recovery"), 2):
            changed = []
            for board in by_id:
                left, right = trajectories[seed, a, board], trajectories[seed, b, board]
                if left.solved != right.solved:
                    detail = {
                        "seed": seed,
                        "board": board,
                        "left": a,
                        "right": b,
                        "left_solved": left.solved,
                        "right_solved": right.solved,
                        "first_divergence": divergence(left, right, a, b),
                        "first_bad_decision": {
                            arm: first_kind(
                                all_annotations[seed, arm, board],
                                {
                                    "distance_detour",
                                    "invalid_output",
                                    "blocked",
                                    "loss_within_action_budget",
                                    "proven_deadlock",
                                },
                            )
                            for arm in (a, b)
                        },
                        "first_irrecoverable": {
                            arm: first_kind(
                                all_annotations[seed, arm, board],
                                {"loss_within_action_budget", "proven_deadlock"},
                            )
                            for arm in (a, b)
                        },
                    }
                    findings.append(detail)
                    changed.append(detail)
            summary[f"{seed}/{a}->{b}"] = {
                "gains": sum(r["right_solved"] for r in changed),
                "losses": sum(r["left_solved"] for r in changed),
            }
        for board in by_id:
            if seed == 71003:
                ann = all_annotations[seed, "recovery", board]
                invalid = [a for a in ann if a["invalid"]]
                if invalid:
                    first_bad = first_kind(
                        ann,
                        {
                            "distance_detour",
                            "blocked",
                            "invalid_output",
                            "loss_within_action_budget",
                            "proven_deadlock",
                        },
                    )
                    irreversible = first_kind(ann, {"proven_deadlock", "loss_within_action_budget"})
                    info = {
                        "board": board,
                        "invalid_count": len(invalid),
                        "first_bad_decision": first_bad,
                        "first_irrecoverable": irreversible,
                        "invalid_turns": [a["turn"] for a in invalid],
                        "invalid_outputs": dict(Counter(a["raw_output"] for a in invalid)),
                        "control_solved": trajectories[seed, "control", board].solved,
                        "recovery_solved": trajectories[seed, "recovery", board].solved,
                        "timing_to_first_bad": dict(
                            Counter(
                                "before"
                                if a["turn"] < first_bad
                                else "at"
                                if a["turn"] == first_bad
                                else "after"
                                for a in invalid
                            )
                        ),
                        "timing_to_irrecoverable": dict(
                            Counter(
                                "before_or_at"
                                if irreversible is None or a["turn"] <= irreversible
                                else "after"
                                for a in invalid
                            )
                        ),
                    }
                    format_71003.append(info)
                    invalid_moves.extend(invalid)
            if seed == 71002:
                original = trajectories[seed, "before", board]
                for arm in ("control", "recovery"):
                    final = trajectories[seed, arm, board]
                    if final.solved and not original.solved:
                        ann = all_annotations[seed, "before", board]
                        bad = [a for a in ann if a["invalid"]]
                        format_71002.append(
                            {
                                "board": board,
                                "arm": arm,
                                "prior_invalid": len(bad),
                                "prior_all_invalid": len(bad) == len(original.turns),
                                "prior_first_irrecoverable": first_kind(
                                    ann, {"proven_deadlock", "loss_within_action_budget"}
                                ),
                                "prior_first_invalid": bad[0]["turn"] if bad else None,
                                "current_invalid": sum(t.invalid_output for t in final.turns),
                            }
                        )

    download = read(Path("results/model-download/manifest.json"))
    tokenizer = importlib.import_module("transformers").AutoTokenizer.from_pretrained(
        download["snapshot"], local_files_only=True, trust_remote_code=False
    )
    checked_histories = {}
    for finding in findings:
        i = finding["first_divergence"]["turn"]
        for arm in (finding["left"], finding["right"]):
            key = finding["seed"], arm, finding["board"]
            t = trajectories[key]
            if key not in checked_histories:
                checked_histories[key] = replay_histories(t, tokenizer)
            h = checked_histories[key][i]
            result = search(h.board)
            witness = result.actions
            detail = finding["first_divergence"]["arms"][arm]
            if witness is None:
                detail["full_budget_witness"] = result.status
            else:
                status, _ = continuation(t, h, witness, tokenizer)
                detail["full_budget_witness"] = status
                detail["solver_witness_scoring_only"] = witness
            if detail["kind"] == "distance_detour" and detail["full_budget_witness"] not in (
                "fits",
                "already_solved",
            ):
                detail["kind"] = "detour_with_unverified_token_budget"
            elif detail["kind"] == "distance_detour":
                detail["kind"] = "recoverable_detour"

    recovery_path = Path("results/recovery-study-v1/recovery-candidates.jsonl")
    recovery_manifest = read(Path("results/recovery-study-v1/manifest.json"))
    bound(recovery_path, recovery_manifest)
    candidates = rows(recovery_path)
    labels = []
    for i, row in enumerate(candidates):
        e = row["example"]
        r = search(row["board"])
        assert r.status == "solved" and e["split"] == "train"
        assert (
            len(e["input_ids"]) <= 2048
            and e["labels"][: e["prompt_length"]] == [-100] * e["prompt_length"]
        )
        assert e["labels"][e["prompt_length"] :] == e["input_ids"][e["prompt_length"] :]
        labels.append(
            {
                "slot": i,
                "origin": e["origin"],
                "family": e["family"],
                "action": e["action"],
                "roles": sorted({s["kind"] for s in row["sources"]}),
                "sources": row["sources"],
                "distance": len(r.actions),
                "remaining": row["actions_left"],
                "prompt_tokens": e["prompt_length"],
                "turn": e["turn"],
                "sequence_tokens": len(e["input_ids"]),
            }
        )
    pairing = read(PREVIOUS / "design.json")["pairings"]
    gaps = [abs(p["control_prompt_tokens"] - p["recovery_prompt_tokens"]) for p in pairing]
    assert len(gaps) == 33
    coverage = {
        "labels": len(labels),
        "origins": len({r["origin"] for r in labels}),
        "families": len({r["family"] for r in labels}),
        "directions": dict(Counter(r["action"] for r in labels)),
        "roles_overlap": dict(Counter(k for r in labels for k in r["roles"])),
        "distance_histogram": dict(Counter(r["distance"] for r in labels)),
        "prompt_tokens_sorted": sorted(r["prompt_tokens"] for r in labels),
        "turn_histogram": dict(Counter(r["turn"] for r in labels)),
        "remaining_histogram": dict(Counter(r["remaining"] for r in labels)),
        "absolute_length_gaps_sorted": sorted(gaps),
        "gaps_above": {
            threshold: sum(g > threshold for g in gaps) for threshold in (16, 32, 64, 128, 256, 512)
        },
        "relative_gaps_above": {
            str(ratio): sum(
                abs(p["control_prompt_tokens"] - p["recovery_prompt_tokens"])
                / p["control_prompt_tokens"]
                > ratio
                for p in pairing
            )
            for ratio in (0.1, 0.25, 0.5, 1)
        },
        "training_causal_tokens": read(PREVIOUS / "design.json")["causal_input_tokens"],
        "labels_per_family": dict(Counter(r["family"] for r in labels)),
    }
    write(
        ROOT / "findings.json",
        {
            "pairwise": summary,
            "discordant": findings,
            "invalid_71003": format_71003,
            "new_solves_71002": format_71002,
            "training_coverage": coverage,
            "solver_unknown_state_visits": sum(
                a["kind"] == "unknown" for ann in all_annotations.values() for a in ann
            ),
            "input_episodes": len(trajectories),
        },
    )
    write(ROOT / "training-labels.json", labels)
    write(
        ROOT / "annotated-trajectories.json",
        [
            {"seed": seed, "arm": arm, "board": board, "annotations": ann}
            for (seed, arm, board), ann in all_annotations.items()
        ],
    )
    bindings = {
        str(p): sha(p)
        for p in (
            PREVIOUS / "manifest.json",
            PREVIOUS / "receipt.json",
            recovery_path,
            PREVIOUS / "design.json",
            DATA / "plan.json",
        )
    }
    bindings.update(
        {
            str(Path(e["archive"])): sha(Path(e["archive"]))
            for e in read(PREVIOUS / "completed.json")
        }
    )
    write(ROOT / "inputs.json", bindings)
    print(
        json.dumps(
            {
                "pairs": summary,
                "invalid_71003": format_71003,
                "new_solves_71002": format_71002,
                "training_coverage": coverage,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
