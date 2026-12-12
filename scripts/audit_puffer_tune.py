"""Replay all sampled steps, validate the Protein decision and compare paired outcomes."""

import json
import math
import sys
from pathlib import Path
from statistics import mean

from analyze_puffer import SEEDS, audit, summarize
from stage_puffer_tune import DATA, RUN, sha

from sokoban import replay
from sokoban.corpus import family_id
from sokoban.reward import RewardAdapter


def load(file):
    return json.loads(file.read_text())


def verify_data(search, final):
    fit = {family_id(b) for b, _ in search["train"]}
    dev = set(map(family_id, search["boards"]))
    train = {family_id(b) for b, _ in final["train"]}
    val = set(map(family_id, final["boards"]))
    if (
        (len(fit), len(dev), len(train), len(val)) != (120, 40, 160, 40)
        or fit | dev != train
        or train & val
    ):
        raise ValueError("Family leak or count mismatch")
    if len(search["train"]) != 120 or len(final["train"]) != 160:
        raise ValueError("Duplicate fitting board")
    if len(search["boards"]) != 40 or len(final["boards"]) != 40:
        raise ValueError("Duplicate board")
    for dataset, allowed in ((search, fit), (final, train)):
        if any(family_id(b) not in allowed for b, _ in dataset["extra"]):
            raise ValueError("Extra data outside fitting families")


def check_rollouts(folder, data, stem, seed, updates, workers, expected_cfg):
    import numpy as np

    record = load(folder / f"{stem}.json")
    if (
        record["cfg"] != expected_cfg
        or record["seed"] != seed
        or record["workers"] != workers
        or len(record["updates"]) != updates
    ):
        raise ValueError("Configuration mismatch")
    with np.load(folder / f"{stem}-rollouts.npz", allow_pickle=False) as logs:
        actions, rewards, dones = (logs[k] for k in ("actions", "rewards", "done"))
    if (
        any(a.shape != (updates * 32, 32) for a in (actions, rewards, dones))
        or actions.min() < 0
        or actions.max() > 3
    ):
        raise ValueError("Corrupt trace")
    starts = [b for b, _ in data["train"]]
    streams = [np.random.default_rng(seed + i) for i in range(4 if workers else 1)]

    def start(i):
        return RewardAdapter(starts[streams[i // 8 if workers else 0].integers(len(starts))], 40)

    games = [start(i) for i in range(32)]
    for k, row in enumerate(actions):
        for i, a in enumerate(row):
            result = games[i].step("UDLR"[a])
            done = result.observation.terminated or result.observation.truncated
            if dones[k, i] != done or rewards[k, i] != np.float32(result.reward):
                raise ValueError(f"Training replay mismatch {stem} {k} {i}")
            if done:
                games[i] = start(i)
    for u, metrics in enumerate(record["updates"]):
        r = rewards[u * 32 : (u + 1) * 32]
        if (
            not all(math.isfinite(x) for x in metrics.values())
            or metrics["episodes"] != int(dones[u * 32 : (u + 1) * 32].sum())
            or metrics["solved"] != int((r > 0).sum())
            or metrics["blocked"] != int((np.isclose(r, -0.06) | np.isclose(r, -1.06)).sum())
            or abs(r.mean() - metrics["reward"]) > 1e-6
        ):
            raise ValueError("Training metrics mismatch")
    return record


def rank(rows):
    if sorted(r["trial"] for r in rows) != list(range(10)):
        raise ValueError("Incomplete sweep")
    return sorted(rows, key=lambda r: (-r["solved"], r["cost"], r["trial"]))[:3]


def select(rows):
    leaders = rank(rows)
    if any("confirm" not in row for row in leaders):
        raise ValueError("Missing confirmation")
    return min(leaders, key=lambda r: (-r["solved"] - r["confirm"], r["cost"], r["trial"]))


def verify_search(folder, data):
    if load(folder / "versions.json")["data_sha256"] != sha(DATA / "search.json"):
        raise ValueError("Search inputs changed")
    workers = load(RUN / "speed.json")["workers"]

    def check(row, confirm):
        i = row["trial"]
        stem = f"confirm-{i}" if confirm else f"trial-{i}"
        rec = check_rollouts(
            folder, data, stem, 82645 if confirm else 82644, 8, workers, row["cfg"]
        )
        scores = []
        for b, episode in zip(data["boards"], load(folder / f"{stem}-dev.json"), strict=True):
            o = replay(b, episode["actions"], 40).observe()
            if o.solved != episode["solved"] or not (o.solved or o.truncated):
                raise ValueError("Development replay mismatch")
            scores.append(o.solved)
        if rec["solved"] != sum(scores):
            raise ValueError("Wrong count")
        if not confirm and (
            row["solved"] != sum(scores) or row["cost"] != rec["bc_seconds"] + rec["ppo_seconds"]
        ):
            raise ValueError("Wrong objective")
        return sum(scores)

    rows = [load(folder / f"suggestion-{i}.json") for i in range(10)]
    for row in rows:
        check(row, False)
    for row in rank(rows):
        row["confirm"] = check(row, True)
    if select(rows) != load(folder / "selected.json"):
        raise ValueError("Incorrect selection")
    return dict(
        trials=rows,
        selected=select(rows),
        steps=13 * 8192,
        episodes=13 * 40,
        selected_sha256=sha(folder / "selected.json"),
    )


def by_crates(boards, outcomes):
    counts = {}
    for b, results in zip(boards, zip(*outcomes, strict=True), strict=True):
        crates = str(b.count("$") + b.count("*"))
        group = counts.setdefault(crates, dict(boards=0, attempts=0, solved=0))
        group["boards"] += 1
        group["attempts"] += len(results)
        group["solved"] += sum(results)
    return counts


def compare(folder, data, winner):
    boards = data["boards"]
    speed = load(folder / "speed.json")
    workers = speed["workers"]
    if load(folder / "selected.json") != winner or load(folder / "versions.json")[
        "data_sha256"
    ] != sha(DATA / "final.json"):
        raise ValueError("Unbound inputs")
    arms = ["tuned", "original-data"] + ([] if winner["trial"] == 0 else ["center"])
    rows = {}
    means = {}
    training = {}
    center = {
        k: v["mean"] for k, v in load(RUN / "search/space.json").items() if isinstance(v, dict)
    }
    old = Path("results/puffer-v1/colab/out")
    for arm in arms + ["v1"]:
        if arm != "v1":
            cfg = center if arm == "center" else dict(winner["cfg"])
            if arm == "original-data":
                cfg["mix"] = 0.0
            train = [
                check_rollouts(folder, data, f"{seed}-{arm}", seed, 32, workers, cfg)
                for seed in SEEDS
            ]
            training[arm] = dict(
                seconds=sum(r["bc_seconds"] + r["ppo_seconds"] for r in train),
                ppo_seconds=sum(r["ppo_seconds"] for r in train),
                peak_kib=max(r["peak_kib"] for r in train),
                episodes=sum(m["episodes"] for r in train for m in r["updates"]),
            )
        for stage in ["bc", "ppo"]:
            key = f"{arm}-{stage}"
            counts = []
            outcomes = []
            for seed in SEEDS:
                path = (
                    old / f"{seed}-{stage}.jsonl" if arm == "v1" else folder / f"{seed}-{key}.jsonl"
                )
                info, scores = audit(path.read_text().splitlines(), boards)
                counts.append(dict(seed=seed, **info))
                outcomes.append(scores)
            means[key] = list(map(mean, zip(*outcomes, strict=True)))
            rows[key] = dict(
                counts=counts, rate=summarize(means[key]), by_crates=by_crates(boards, outcomes)
            )
    diff = {
        name: summarize([a - b for a, b in zip(means["tuned-ppo"], m, strict=True)])
        for name, m in means.items()
        if name != "tuned-ppo"
    }
    return dict(results=rows, tuned_ppo_minus=diff, training=training, workers=workers)


def main():
    search = load(DATA / "search.json")
    final = load(DATA / "final.json")
    verify_data(search, final)
    if sys.argv[1] == "search":
        result = verify_search(RUN / "search", search)
    else:
        winner = load(RUN / "search-audit.json")["selected"]
        result = compare(Path(sys.argv[1]), final, winner)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
