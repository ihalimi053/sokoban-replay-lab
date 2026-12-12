"""Small seeded synthetic corpus with conservative geometry-family isolation."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from .engine import Board
from .solver import SearchBudget, solve, verify_solution

GENERATOR_VERSION = "random-enclosed-v1"
Split = Literal["train", "validation", "test"]


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def canonical(text: str) -> str:
    """Minimum of eight exact dihedral transforms, including rectangular rotations."""
    grid = tuple(text.splitlines())
    variants: list[str] = []
    for _ in range(4):
        variants.append("\n".join(grid))
        variants.append("\n".join(row[::-1] for row in grid))
        grid = tuple("".join(row[x] for row in reversed(grid)) for x in range(len(grid[0])))
    return min(variants)


def family_id(board: str) -> str:
    """Group all goals/crates/player variants of the same wall geometry together."""
    walls = "\n".join("".join("#" if c == "#" else " " for c in row) for row in board.splitlines())
    return sha256(canonical(walls))


def difficulty(length: int) -> str:
    # Action-optimal length buckets, not claims of minimum push depth or hardness.
    return "moves_01_04" if length <= 4 else "moves_05_08" if length <= 8 else "moves_09_plus"


@dataclass(frozen=True)
class LevelRecord:
    board: str
    board_sha256: str
    canonical_sha256: str
    family: str
    split: Split
    seed: int
    candidate_index: int
    generator: str
    source: str
    license: str
    solution: str
    solution_length: int
    solution_pushes: int
    floor_area: int
    crates: int
    bucket: str
    solver_expanded: int
    solver_discovered: int


def candidate(rng: random.Random) -> str:
    width, height = rng.choice([(6, 6), (7, 6), (7, 7)])
    interior = [(x, y) for y in range(1, height - 1) for x in range(1, width - 1)]
    walls = set(rng.sample(interior, rng.randint(2, min(7, len(interior) - 5))))
    floors = [p for p in interior if p not in walls]
    crate_count = rng.choice([1, 1, 2])
    selected = rng.sample(floors, crate_count * 2 + 1)
    goals = set(selected[:crate_count])
    crates = set(selected[crate_count : crate_count * 2])
    player = selected[-1]
    return "\n".join(
        "".join(
            "#"
            if x in (0, width - 1) or y in (0, height - 1) or (x, y) in walls
            else "@"
            if (x, y) == player
            else "$"
            if (x, y) in crates
            else "."
            if (x, y) in goals
            else " "
            for x in range(width)
        )
        for y in range(height)
    )


def generate(
    *, seed: int, train: int, validation: int, test: int, max_candidates: int, budget: SearchBudget
) -> tuple[list[LevelRecord], dict[str, int]]:
    counts = (train, validation, test)
    if any(type(n) is not int or n < 0 for n in counts) or sum(counts) == 0:
        raise ValueError("Split sizes must be nonnegative integers with positive total")
    if type(max_candidates) is not int or max_candidates <= 0 or type(seed) is not int:
        raise ValueError("Invalid candidate limit or seed")
    rng = random.Random(seed)
    records: list[LevelRecord] = []
    families: set[str] = set()
    rejected: Counter[str] = Counter()
    # Split membership uses a separate seeded shuffle of accepted families, never difficulty.
    for index in range(max_candidates):
        board = candidate(rng)
        family = family_id(board)
        if family in families:
            rejected["duplicate_family"] += 1
            continue
        result = solve(board, budget)
        if result.status != "solved":
            rejected[result.status] += 1
            continue
        if not result.actions:
            rejected["initially_solved"] += 1
            continue
        pushes = verify_solution(board, result.actions)
        parsed = Board.parse(board)
        families.add(family)
        records.append(
            LevelRecord(
                board,
                sha256(board),
                sha256(canonical(board)),
                family,
                "train",
                seed,
                index,
                GENERATOR_VERSION,
                "original procedural generation; no imported levels",
                "CC0-1.0",
                result.actions,
                len(result.actions),
                pushes,
                len(board.replace("\n", "")) - len(parsed.walls),
                len(parsed.crates),
                difficulty(len(result.actions)),
                result.expanded,
                result.discovered,
            )
        )
        if len(records) == sum(counts):
            break
    if len(records) != sum(counts):
        raise RuntimeError(
            f"Candidate budget exhausted: {len(records)}/{sum(counts)} accepted; "
            f"rejected={dict(rejected)}. No partial frozen corpus emitted."
        )
    rng_split = random.Random(seed ^ 0x5A17)
    rng_split.shuffle(records)
    assignments: list[Split] = []
    split_names: tuple[Split, ...] = ("train", "validation", "test")
    for split, count in zip(split_names, counts, strict=True):
        assignments.extend([split] * count)
    # Retain one representative per wall family; future variants must use this same family.
    records = [
        LevelRecord(**(asdict(r) | {"split": split}))
        for r, split in zip(records, assignments, strict=True)
    ]
    validate(records)
    return records, dict(rejected)


def validate(records: list[LevelRecord]) -> None:
    """Fail on corrupt provenance/metrics, leakage, duplicates, or replay disagreement."""
    if not records:
        raise ValueError("Empty corpus")
    families: dict[str, str] = {}
    canonical_ids: set[str] = set()
    for r in records:
        for value in (
            r.seed,
            r.candidate_index,
            r.solution_length,
            r.solution_pushes,
            r.floor_area,
            r.crates,
            r.solver_expanded,
            r.solver_discovered,
        ):
            if type(value) is not int or value < 0:
                raise ValueError("Invalid metadata integer")
        parsed = Board.parse(r.board)
        if r.split not in ("train", "validation", "test"):
            raise ValueError("Unknown split")
        if (
            r.board_sha256 != sha256(r.board)
            or r.canonical_sha256 != sha256(canonical(r.board))
            or r.family != family_id(r.board)
        ):
            raise ValueError("Level hash mismatch")
        if r.family in families and families[r.family] != r.split:
            raise ValueError("Wall-family leakage across splits")
        families[r.family] = r.split
        if r.canonical_sha256 in canonical_ids:
            raise ValueError("Duplicate/rotation/reflection level")
        canonical_ids.add(r.canonical_sha256)
        if (
            r.generator != GENERATOR_VERSION
            or r.license != "CC0-1.0"
            or r.source != "original procedural generation; no imported levels"
            or type(r.seed) is not int
            or type(r.candidate_index) is not int
            or r.candidate_index < 0
        ):
            raise ValueError("Invalid provenance")
        if (
            not r.solution
            or any(a not in "UDLR" for a in r.solution)
            or r.solution_length != len(r.solution)
            or r.solution_pushes != verify_solution(r.board, r.solution)
            or r.crates != len(parsed.crates)
            or r.floor_area != len(r.board.replace("\n", "")) - len(parsed.walls)
            or r.bucket != difficulty(r.solution_length)
        ):
            raise ValueError("Solution/metadata mismatch")


def load(path: Path) -> list[LevelRecord]:
    raw = path.read_bytes()
    manifest = json.loads(path.with_suffix(".manifest.json").read_text())
    if manifest["data_sha256"] != hashlib.sha256(raw).hexdigest():
        raise ValueError("Frozen corpus content hash mismatch")
    text = raw.decode("utf-8")
    records = [LevelRecord(**json.loads(line)) for line in text.splitlines()]
    validate(records)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a bounded solver-verified synthetic corpus"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--train", type=int, default=160)
    parser.add_argument("--validation", type=int, default=40)
    parser.add_argument("--test", type=int, default=200)
    parser.add_argument("--max-candidates", type=int, default=12000)
    parser.add_argument("--max-expansions", type=int, default=600)
    parser.add_argument("--max-states", type=int, default=1500)
    parser.add_argument("--max-depth", type=int, default=40)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; frozen corpora are never overwritten")
    budget = SearchBudget(args.max_expansions, args.max_states, args.max_depth)
    records, rejected = generate(
        seed=args.seed,
        train=args.train,
        validation=args.validation,
        test=args.test,
        max_candidates=args.max_candidates,
        budget=budget,
    )
    text = "".join(json.dumps(asdict(r), sort_keys=True) + "\n" for r in records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation protects a frozen corpus even if another writer races us.
    with args.output.open("x") as stream:
        stream.write(text)
    manifest = {
        "version": 1,
        "generator": GENERATOR_VERSION,
        "seed": args.seed,
        "data_sha256": sha256(text),
        "search_budget": asdict(budget),
        "max_candidates": args.max_candidates,
        "accepted": len(records),
        "rejected": rejected,
        "split_counts": dict(Counter(r.split for r in records)),
        "bucket_counts": {
            split: dict(Counter(r.bucket for r in records if r.split == split))
            for split in ("train", "validation", "test")
        },
        "license": "CC0-1.0",
        "families": "one representative per dihedral wall geometry",
        "limitations": [
            "small synthetic selection-biased corpus",
            "not a human puzzle benchmark",
            "push count on action-optimal solution, not minimum pushes",
        ],
    }
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
