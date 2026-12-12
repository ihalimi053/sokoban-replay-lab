"""Recheck raw validation trajectories against the engine and bootstrap shared boards."""

import hashlib
import json
import random
import sys
import zipfile
from pathlib import Path
from statistics import mean

from sokoban import Game, replay

SEEDS = (20261202, 20261203, 20261204)


def audit(raw, boards):
    counts = dict(solved=0, attempts=0, blocked=0, truncated=0, deadlocked=0, solve_moves=0)
    outcomes = {}
    for line in raw:
        r = json.loads(line)
        g = Game.from_json(line)
        o = g.observe()
        b = r["initial"]
        if b in outcomes or r["max_steps"] != 40 or not (o.truncated or o.solved):
            raise ValueError("Duplicate, unfinished or wrong action budget")
        outcomes[b] = int(o.solved)
        counts["solved"] += o.solved
        counts["truncated"] += o.truncated
        counts["attempts"] += len(r["actions"])
        counts["blocked"] += sum(s["result"] == "blocked" for s in r["history"])
        counts["deadlocked"] += o.deadlocked
        counts["solve_moves"] += len(r["actions"]) * o.solved
    if set(outcomes) != set(boards):
        raise ValueError("Unpaired boards")
    return counts, [outcomes[b] for b in boards]


def summarize(values):
    # Training seeds fixed. Each draw uses the same levels for all policies and seeds.
    rng = random.Random(71888)
    draws = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(10000))
    return [mean(values), draws[249], draws[9749]]


def main():
    path = Path(sys.argv[1])
    with zipfile.ZipFile("data/generated/puffer-v1/job.zip") as z:
        boards = json.loads(z.read("levels.json"))["validation"]
    if len(set(boards)) != 40:
        raise ValueError("Expected 40 boards")
    result = {}
    means = {}
    archive = Path("results/puffer-v1/llm-actions.json")
    reference = json.loads(archive.read_text()) if archive.exists() else {}
    for arm in ("grpo", "sft", "bc", "ppo"):
        rows = []
        result[arm] = []
        for seed in (71001, 71002, 71003) if arm == "sft" else SEEDS:
            if arm in ("grpo", "sft"):
                key = f"{arm}-{seed}"
                if arm == "grpo":
                    folder = Path(f"results/grpo-repeatability-v1/seed-{seed}/validation")
                    file = folder / "episodes.jsonl"
                else:
                    folder = Path(f"results/fresh-reset-v1/seed-{seed}-returned")
                    file = folder / "episodes-A.jsonl"
                if file.exists():
                    if arm == "grpo":
                        sha = json.loads((folder / "summary.json").read_text())["episodes_sha256"]
                    else:
                        sha = json.loads((folder / "output-manifest.json").read_text())[file.name]
                    if hashlib.sha256(file.read_bytes()).hexdigest() != sha:
                        raise ValueError("Historical episode hash mismatch")
                    records = [
                        json.loads(line)["trajectory"]["replay_json"]
                        for line in file.read_text().splitlines()
                    ]
                    compact = {
                        hashlib.sha256(r["initial"].encode()).hexdigest(): r["actions"]
                        for r in map(json.loads, records)
                    }
                    item = dict(source_sha256=sha, actions=compact)
                    if key in reference and reference[key] != item:
                        raise ValueError("Archived actions changed")
                    reference[key] = item
                else:
                    records = [
                        replay(
                            b, reference[key]["actions"][hashlib.sha256(b.encode()).hexdigest()], 40
                        ).to_json()
                        for b in boards
                    ]
            else:
                records = (path / f"{seed}-{arm}.jsonl").read_text().splitlines()
            counts, row = audit(records, boards)
            rows.append(row)
            result[arm].append(dict(seed=seed, **counts))
        means[arm] = list(map(mean, zip(*rows, strict=True)))
        result[arm + "_rate"] = summarize(means[arm])
    for a, b in (("ppo", "grpo"), ("ppo", "bc"), ("bc", "grpo"), ("ppo", "sft")):
        result[a + "_minus_" + b] = summarize(
            [u - v for u, v in zip(means[a], means[b], strict=True)]
        )
    if not archive.exists():
        archive.write_text(json.dumps(reference, sort_keys=True))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
