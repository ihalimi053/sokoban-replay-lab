"""Replay and analyze the matched recovery SFT experiment on CPU."""

import csv
import hashlib
import importlib
import io
import json
import random
import zipfile
from collections import Counter
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from fresh_reset_job import sha, write
from prepare_recovery_sft import DATA, PREVIOUS, ROOT, read, read_rows

from sokoban.model_baseline import digest_text
from sokoban.recovery import replay_histories, transition_kind
from sokoban.rollout import verify_trajectory
from sokoban.solver import SearchBudget, solve


def summarize_episode(t, search):
    counts = Counter()
    first_push = None
    seen = {t.initial_board}
    before = t.initial_board
    for i, turn in enumerate(t.turns, 1):
        after = turn.result.observation
        counts["attempts"] += 1
        counts["invalid_outputs"] += turn.invalid_output
        counts["blocked_moves"] += after.result == "blocked"
        if after.result in ("moved", "pushed"):
            counts["legal_moves"] += 1
            counts["legal_revisits"] += after.board in seen
        if after.result == "pushed":
            counts["pushes"] += 1
            kind = transition_kind(search(before), search(after.board), "pushed")
            counts["unknown_pushes"] += kind == "unknown"
            if kind == "irreversible_push":
                counts["irreversible_pushes"] += 1
                if first_push is None:
                    first_push = {
                        "turn": i,
                        "action": turn.action,
                        "before": before,
                        "after": after.board,
                        "proof": search(after.board).reason,
                    }
        seen.add(after.board)
        before = after.board
    return {
        "solved": int(t.solved),
        "truncated": int(t.truncated),
        "stop_reason": t.stop_reason,
        "prompt_tokens": t.prompt_tokens,
        "generated_tokens": t.output_tokens,
        "first_irreversible_push": first_push,
        **{
            key: counts[key]
            for key in (
                "attempts",
                "invalid_outputs",
                "blocked_moves",
                "legal_moves",
                "legal_revisits",
                "pushes",
                "irreversible_pushes",
                "unknown_pushes",
            )
        },
    }


def board_interval(deltas, count=10000):
    """Resample each shared board once per draw, taking its entire seed vector."""
    rng = random.Random(71888)
    n = len(deltas)
    draws = sorted(sum(deltas[rng.randrange(n)] for _ in range(n)) / n for _ in range(count))
    return [draws[count * 25 // 1000 - 1], draws[count * 975 // 1000 - 1]]


def read_probes(directory, arm, rehearsal, inputs, optimal, tokenizer):
    rows = read(directory / ("rehearsal-" + arm + ".json"))
    assert [row["slot"] for row in rows] == list(range(33))
    out = []
    for row, e, probe, good in zip(rows, rehearsal, inputs, optimal, strict=True):
        g = row["generation"]
        assert g["prompt"] == e["prompt"]
        assert g["prompt_ids"] == e["input_ids"][: e["prompt_length"]]
        assert (
            tokenizer.apply_chat_template(
                probe["history"], tokenize=False, add_generation_prompt=True
            )
            == g["prompt"]
        )
        limits = probe["limits"]
        assert len(g["prompt_ids"]) <= limits["prompt_tokens"]
        assert 0 < len(g["completion_ids"]) <= limits["new_tokens"]
        assert len(g["prompt_ids"] + g["completion_ids"]) <= limits["total_tokens"]
        ids = g["completion_ids"]
        if ids and ids[-1] == tokenizer.eos_token_id:
            ids = ids[:-1]
        text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        assert text == g["text"]
        action = text.strip()
        out.append(
            {
                "slot": row["slot"],
                "exact": action == e["action"],
                "optimal": action in good,
                "invalid": action not in ("U", "D", "L", "R"),
            }
        )
    return out


def main():
    payload = DATA / "payload"
    plan = read(payload / "plan.json")
    design = read(ROOT / "design.json")
    completed = read(ROOT / "completed.json")
    assert [entry["seed"] for entry in completed] == plan["seeds"]
    baseline = read(payload / "baseline.json")
    levels = read_rows(payload / "validation-starts.jsonl")
    starts = {row["board_sha256"]: row["board"] for row in levels}
    assert len(starts) == 40 and all(row["split"] == "validation" for row in levels)
    rehearsal = read(payload / "recovery.json")
    inputs = read(payload / "rehearsal-inputs.json")
    model = read(Path(baseline["model_download_receipt"]))
    assert sha(Path(baseline["model_download_receipt"])) == baseline["model_download_sha256"]
    tokenizer = importlib.import_module("transformers").AutoTokenizer.from_pretrained(
        model["snapshot"],
        local_files_only=True,
        trust_remote_code=False,
    )
    budget = SearchBudget(**plan["solver_budget"])
    search = lru_cache(maxsize=10000)(lambda board: solve(board, budget))
    summaries = {}
    comparisons = []
    selected = None
    for entry in completed:
        seed = str(entry["seed"])
        directory = ROOT / f"seed-{seed}-returned"
        assert sha(Path(entry["archive"])) == entry["sha256"]
        assert all(
            sha(directory / p) == h for p, h in read(directory / "output-manifest.json").items()
        )
        stats = read(directory / "pair.json")
        assert stats["input_manifest_sha256"] == sha(payload / "input-manifest.json")
        assert stats["arm_start_hashes"]["control"] == stats["arm_start_hashes"]["recovery"]
        assert stats["arm_start_hashes"]["control"] == stats["shared_state_sha256"]
        assert stats["shared_file_sha256"] == sha(directory / "shared-state.pt")
        ref = plan["references"][seed]
        assert stats["before_adapter_sha256"] == ref["adapter_sha256"]
        step_rows = read_rows(directory / "steps.jsonl")
        for phase in ("ordinary", "control", "recovery"):
            expected = plan["orders"][seed]["ordinary" if phase == "ordinary" else "additional"]
            steps = [s for s in step_rows if s["phase"] == phase]
            assert [i for s in steps for i in s["indices"]] == expected
            offset = 0 if phase == "ordinary" else 16
            assert [s["scheduler_step"] for s in steps] == list(
                range(offset + 1, offset + 1 + len(steps))
            )
            assert all(s["learning_rate"] == plan["learning_rate"] for s in steps)
            assert stats["training"][phase]["examples"] == len(expected)
            assert (
                stats["training"][phase]["causal_input_tokens"]
                == (design["causal_input_tokens"][phase])
            )

        with zipfile.ZipFile(PREVIOUS / f"seed-{seed}-returned.zip") as original:
            raw = original.read("episodes-A.jsonl")
            assert hashlib.sha256(raw).hexdigest() == ref["episodes_sha256"]
        episode_groups = {"before": [json.loads(line) for line in io.BytesIO(raw)]}
        for arm in ("control", "recovery"):
            episode_groups[arm] = read_rows(directory / ("episodes-" + arm + ".jsonl"))
            assert (
                sha(directory / ("adapter-" + arm) / "adapter_model.safetensors")
                == (stats["checkpoint"][arm]["adapter_sha256"])
            )
        arms = {}
        details = {}
        for arm, episodes in episode_groups.items():
            assert [row["level"] for row in episodes] == list(starts)
            outcomes = {}
            for row in episodes:
                t = verify_trajectory(json.dumps(row["trajectory"]))
                board = starts[row["level"]]
                assert t.initial_board == board and digest_text(board) == row["level"]
                assert asdict(t.config) == baseline["rollout"]
                assert asdict(t.reward_config) == baseline["rewards"]
                assert t.system_prompt == baseline["system_prompt"]
                replay_histories(t, tokenizer)
                outcomes[row["level"]] = summarize_episode(t, search)
            total = Counter()
            for outcome in outcomes.values():
                total.update({key: value for key, value in outcome.items() if type(value) is int})
                total["episodes_with_irreversible_push"] += bool(outcome["first_irreversible_push"])
            if arm != "before":
                assert total["solved"] == stats["evaluation"][arm]["solved"]
            probe = read_probes(
                directory, arm, rehearsal, inputs, design["rehearsal_optimal_actions"], tokenizer
            )
            arms[arm] = {
                **total,
                "rehearsal": {
                    "total": len(probe),
                    **{k: sum(row[k] for row in probe) for k in ("exact", "optimal", "invalid")},
                },
                "rehearsal_slots": probe,
            }
            details[arm] = outcomes
        gained, lost = [], []
        delta = []
        for board in starts:
            a, b = (details[arm][board]["solved"] for arm in ("control", "recovery"))
            delta.append(b - a)
            if a != b:
                (gained if b else lost).append(board)
                comparisons.append(
                    {
                        "seed": int(seed),
                        "board": board,
                        "before": details["before"][board]["solved"],
                        "control": a,
                        "recovery": b,
                    }
                )
                if selected is None or (not selected["gain"] and b):
                    pair = {
                        arm: next(r["trajectory"] for r in rows if r["level"] == board)
                        for arm, rows in episode_groups.items()
                    }
                    selected = {
                        "seed": int(seed),
                        "board_sha256": board,
                        "gain": bool(b),
                        "validation_start": starts[board],
                        "trajectories": pair,
                        "diagnostics": {arm: rows[board] for arm, rows in details.items()},
                    }
        summaries[seed] = {
            "arms": arms,
            "details": details,
            "delta": delta,
            "gains": gained,
            "losses": lost,
            "paired_interval": board_interval(delta),
            "training": stats["training"],
            "evaluation": stats["evaluation"],
        }
    for data in summaries.values():
        assert len(data["delta"]) == 40
    joint = [sum(s["delta"][i] for s in summaries.values()) / len(summaries) for i in range(40)]
    summary = {
        "seeds": summaries,
        "mean_paired_effect": sum(joint) / len(joint),
        "paired_cluster_interval": board_interval(joint),
        "effective_board_clusters": 40,
        "selected_replay_exists": selected is not None,
    }
    write(ROOT / "analysis.json", summary)
    if selected is not None:
        write(ROOT / "changed-outcome-replay.json", selected)
    with (ROOT / "discordant-levels.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["seed", "board", "before", "control", "recovery"]
        )
        writer.writeheader()
        writer.writerows(comparisons)
    for seed, data in summaries.items():
        print(
            seed,
            {
                arm: (r["solved"], r["rehearsal"]["exact"], r["rehearsal"]["optimal"])
                for arm, r in data["arms"].items()
            },
            len(data["gains"]),
            len(data["losses"]),
        )
    print(summary["mean_paired_effect"], summary["paired_cluster_interval"])


if __name__ == "__main__":
    main()
