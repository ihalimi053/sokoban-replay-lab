"""Generate extra demonstrations exclusively on existing training wall geometries."""

import json
import random
from pathlib import Path

from stage_puffer import levels

from sokoban.corpus import family_id
from sokoban.solver import SearchBudget, solve

BASE = Path("data/generated/puffer-tune-v1")


def split(train):
    if len(train) != 160 or len({family_id(b) for b, _ in train}) != 160:
        raise ValueError("Expected 160 distinct train families")
    ordered = sorted(train, key=lambda item: family_id(item[0]))
    random.Random(82641).shuffle(ordered)
    return ordered[40:], [b for b, _ in ordered[:40]]


def augment(board):
    # Resample pieces within this geometry, keeping only replayed shortest paths.
    rng = random.Random(family_id(board))
    empty = [" " if c not in "#\n" else c for c in board]
    floors = [i for i, c in enumerate(empty) if c == " "]
    seen = {board}
    extra = []
    for _ in range(120):
        chars = empty.copy()
        for pos, c in zip(rng.sample(floors, 3), "@.$", strict=True):
            chars[pos] = c
        b = "".join(chars)
        if b in seen:
            continue
        seen.add(b)
        result = solve(b, SearchBudget(600, 1500, 40))
        if result.status == "solved" and result.actions:
            extra.append([b, result.actions])
        if len(extra) == 8:
            break
    return extra


def build():
    BASE.mkdir(exist_ok=True, parents=True)
    data = levels(Path("data/generated/cpu-v1/levels.jsonl"))
    train = data["train"]
    fit, dev = split(train)
    extra = {b: augment(b) for b, _ in train}
    for name, examples, boards in [("search", fit, dev), ("final", train, data["validation"])]:
        variants = [v for b, _ in examples for v in extra[b]]
        families = {family_id(b) for b, _ in examples}
        if families.intersection(map(family_id, boards)) or any(
            family_id(b) not in families for b, _ in variants
        ):
            raise ValueError("Family leak")
        record = dict(train=examples, extra=variants, boards=boards)
        with (BASE / f"{name}.json").open("x") as f:
            json.dump(record, f)
        print(name, len(examples), len(variants), len(boards), flush=True)


if __name__ == "__main__":
    build()
