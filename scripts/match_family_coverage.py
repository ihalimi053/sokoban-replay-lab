"""Extract exact-history candidate labels and solve the frozen coverage matching problem."""

import importlib
import json
import time
from collections import Counter
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from family_coverage import DATA, ROOT
from fresh_reset_job import sha, write

from sokoban.recovery import continuation, replay_histories, transition_kind
from sokoban.rollout import verify_trajectory
from sokoban.sft_data import SFTExample, causal_parts
from sokoban.solver import SearchBudget, solve


def read(path):
    return json.loads(path.read_text())


def extract():
    payload = DATA / "payload"
    plan = read(payload / "plan.json")
    freeze = read(DATA / "freeze.json")
    assert sha(payload / "plan.json") == freeze["plan_sha256"]
    inputs = read(payload / "input-manifest.json")
    assert inputs == freeze["files_sha256"]
    assert all(sha(payload / name) == expected for name, expected in inputs.items())
    baseline = read(payload / "baseline.json")
    download_path = Path(baseline["model_download_receipt"])
    assert sha(download_path) == baseline["model_download_sha256"]
    snapshot = read(download_path)
    for name, info in snapshot["files"].items():
        if name != "model.safetensors":
            assert sha(Path(snapshot["snapshot"]) / name) == info["sha256"]
    tokenizer = importlib.import_module("transformers").AutoTokenizer.from_pretrained(
        snapshot["snapshot"], local_files_only=True, trust_remote_code=False
    )
    starts = read(payload / "starts.json")
    origins = {s["board_sha256"]: s for s in starts}
    completed = read(ROOT / "completed.json")
    assert completed == plan["seeds"]
    search = lru_cache(maxsize=10000)(
        lambda board: solve(board, SearchBudget(**plan["solver_budget"]))
    )
    candidates = {}
    excluded = Counter()
    reports = []
    for seed in completed:
        folder = ROOT / f"seed-{seed}-returned"
        manifest = read(folder / "output-manifest.json")
        assert set(manifest) == {
            str(p.relative_to(folder))
            for p in folder.rglob("*")
            if p.is_file() and p.name != "output-manifest.json"
        }
        assert all(sha(folder / name) == expected for name, expected in manifest.items())
        meta = read(folder / "collection.json")
        assert meta["plan_sha256"] == freeze["plan_sha256"]
        assert meta["input_manifest_sha256"] == sha(payload / "input-manifest.json")
        assert (
            meta["adapter_sha256"] == plan["adapters"][str(seed)] and meta["optimizer_updates"] == 0
        )
        episodes = [
            json.loads(line) for line in (folder / "episodes.jsonl").read_text().splitlines()
        ]
        assert [row["origin"] for row in episodes] == list(origins)
        for row in episodes:
            assert row["seed"] == seed
            assert row["adapter_sha256"] == plan["adapters"][str(seed)]
            origin = origins[row["origin"]]
            assert row["split"] == origin["split"] == "train" and row["family"] == origin["family"]
            t = verify_trajectory(json.dumps(row["trajectory"]))
            assert t.initial_board == origin["board"]
            assert (
                asdict(t.config) == baseline["rollout"]
                and asdict(t.reward_config) == baseline["rewards"]
            )
            assert t.system_prompt == baseline["system_prompt"]
            histories = replay_histories(t, tokenizer)
            results = [search(h.board) for h in histories]
            summary = {
                "seed": seed,
                "origin": row["origin"],
                "family": row["family"],
                "solved": t.solved,
                "attempts": len(t.turns),
                "labels": 0,
                "solver_cuts": sum(r.status == "search_budget_exhausted" for r in results),
            }
            reports.append(summary)
            if t.solved:
                continue
            detour_boards = set()
            first_push_seen = False
            for i, turn in enumerate(t.turns):
                kind = transition_kind(results[i], results[i + 1], turn.result.observation.result)
                if kind == "detour" and len(detour_boards) < 2:
                    index, role = i + 1, "after_detour"
                    if histories[index].board in detour_boards:
                        continue
                elif kind == "irreversible_push" and not first_push_seen:
                    index, role = i, "before_irreversible_push"
                    first_push_seen = True
                else:
                    continue
                if index >= len(t.turns):
                    excluded[role + "/no_recorded_prompt"] += 1
                    continue
                h = histories[index]
                witness = results[index].actions
                if not witness:
                    excluded[role + "/missing_solvable_witness"] += 1
                    continue
                status, g = continuation(t, h, witness, tokenizer)
                if status != "fits" or g is None:
                    excluded[role + "/" + status] += 1
                    continue
                assert (g.prompt, g.prompt_ids) == (
                    t.turns[index].generation.prompt,
                    t.turns[index].generation.prompt_ids,
                )
                target = tuple(
                    tokenizer.encode(witness[0], add_special_tokens=False)
                    + [tokenizer.eos_token_id]
                )
                assert g.completion_ids == target and len(target) == 2
                ids = g.prompt_ids + target
                if len(ids) > plan["max_supervised_sequence"]:
                    excluded[role + "/context_cap"] += 1
                    continue
                if role == "after_detour":
                    detour_boards.add(h.board)
                example = SFTExample(
                    row["origin"],
                    row["family"],
                    "train",
                    index,
                    witness[0],
                    g.prompt,
                    ids,
                    (-100,) * len(g.prompt_ids) + target,
                    len(g.prompt_ids),
                )
                causal_parts(example)
                key = row["origin"], g.prompt, witness[0]
                source = {
                    "seed": seed,
                    "turn": index,
                    "trigger_turn": i + 1,
                    "role": role,
                    "trigger_result": turn.result.observation.result,
                    "adapter_sha256": plan["adapters"][str(seed)],
                }
                if key not in candidates:
                    candidates[key] = {
                        "example": asdict(example),
                        "board": h.board,
                        "family": row["family"],
                        "roles": [],
                        "sources": [],
                        "distance": len(witness),
                        "remaining": h.actions_left,
                        "history": [asdict(m) for m in h.messages],
                        "limits": {
                            "new_tokens": min(
                                t.config.max_new_tokens,
                                t.config.output_token_budget - h.output_used,
                            ),
                            "prompt_tokens": t.config.max_prompt_tokens,
                            "total_tokens": t.config.total_token_budget - h.total_used,
                        },
                        "witness_scoring_only": witness,
                    }
                candidate = candidates[key]
                candidate["roles"] = sorted(set(candidate["roles"]) | {role})
                candidate["sources"].append(source)
                summary["labels"] += 1
    ordered = sorted(
        candidates.values(),
        key=lambda c: (c["family"], c["example"]["prompt"], c["example"]["action"]),
    )
    for i, c in enumerate(ordered):
        c["id"] = i
    write(ROOT / "pool.json", ordered)
    write(
        ROOT / "collection-summary.json",
        {
            "episodes": len(reports),
            "unique_families": len(origins),
            "solved": sum(r["solved"] for r in reports),
            "candidate_count": len(ordered),
            "candidate_families": len({c["family"] for c in ordered}),
            "roles_overlap": dict(Counter(role for c in ordered for role in c["roles"])),
            "labels_per_family": dict(Counter(c["family"] for c in ordered)),
            "exclusions": dict(excluded),
            "episodes_detail": reports,
            "pool_sha256": sha(ROOT / "pool.json"),
        },
    )
    return ordered, plan


def match(candidates, plan):
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    tolerances = plan["matching"]
    n = plan["labels_per_arm"]
    nf = plan["narrow_families"]
    bf = plan["broad_families"]
    per_family = n // nf
    families = sorted({c["family"] for c in candidates})
    if len(families) < bf:
        report = {
            "accepted": False,
            "solver_status": "necessary_family_count_failed",
            "candidate_count": len(candidates),
            "candidate_families": len(families),
            "required_broad_families": bf,
            "inconclusive_reason": "Too few eligible families for the frozen design",
        }
        write(ROOT / "matching-result.json", report)
        return report
    edges = []
    for i, a in enumerate(candidates):
        for j, b in enumerate(candidates):
            if a["example"]["action"] != b["example"]["action"]:
                continue
            la, lb = (c["example"]["prompt_length"] for c in (a, b))
            if (
                abs(a["distance"] - b["distance"]) > tolerances["distance_gap"]
                or abs(a["remaining"] - b["remaining"]) > tolerances["remaining_actions_gap"]
                or abs(la - lb) > tolerances["prompt_gap"]
                or abs(la - lb) > tolerances["prompt_relative_gap"] * min(la, lb)
            ):
                continue
            for role in sorted(set(a["roles"]) & set(b["roles"])):
                edges.append((i, j, role, abs(la - lb)))
    base = len(edges)
    row_ids, col_ids, values, lows, highs = [], [], [], [], []

    def constraint(items, low, high):
        row = len(lows)
        for col, value in items:
            row_ids.append(row)
            col_ids.append(col)
            values.append(value)
        lows.append(low)
        highs.append(high)

    constraint([(k, 1) for k in range(base)], n, n)
    for role, count in plan["roles"].items():
        constraint([(k, 1) for k, e in enumerate(edges) if e[2] == role], count, count)
    for i in range(len(candidates)):
        constraint([(k, 1) for k, e in enumerate(edges) if e[0] == i], 0, 1)
    for f, family in enumerate(families):
        constraint(
            [(k, 1) for k, e in enumerate(edges) if candidates[e[0]]["family"] == family]
            + [(base + f, -per_family)],
            0,
            0,
        )
        constraint(
            [(k, 1) for k, e in enumerate(edges) if candidates[e[1]]["family"] == family], 0, 1
        )
    # Since broad contributes one label per family, exactly n labels means n families.
    assert bf == n
    constraint([(base + f, 1) for f in range(len(families))], nf, nf)
    ratio = tolerances["total_prompt_relative_gap"]
    constraint(
        [
            (
                k,
                candidates[e[1]]["example"]["prompt_length"]
                - (1 + ratio) * candidates[e[0]]["example"]["prompt_length"],
            )
            for k, e in enumerate(edges)
        ],
        -np.inf,
        0,
    )
    constraint(
        [
            (
                k,
                candidates[e[0]]["example"]["prompt_length"]
                - (1 + ratio) * candidates[e[1]]["example"]["prompt_length"],
            )
            for k, e in enumerate(edges)
        ],
        -np.inf,
        0,
    )
    size = base + len(families)
    matrix = coo_matrix((values, (row_ids, col_ids)), shape=(len(lows), size)).tocsc()
    before = time.monotonic()
    result = milp(
        np.array([e[3] / 64 for e in edges] + [0.0] * len(families)),
        integrality=np.ones(size),
        bounds=Bounds(np.zeros(size), np.ones(size)),
        constraints=LinearConstraint(matrix, lows, highs),
        options={"time_limit": tolerances["seconds"], "presolve": True},
    )
    report = {
        "solver_status": int(result.status),
        "message": result.message,
        "seconds": time.monotonic() - before,
        "edge_count": base,
        "candidate_count": len(candidates),
        "candidate_families": len(families),
        "accepted": False,
        "inconclusive_reason": "No integer feasible witness under the frozen constraints",
    }
    if result.x is not None:
        selection = np.rint(result.x)
        product = matrix @ selection
        if (
            np.max(np.abs(selection - result.x)) < 1e-5
            and np.all((selection == 0) | (selection == 1))
            and np.all(product >= np.asarray(lows) - 1e-5)
            and np.all(product <= np.asarray(highs) + 1e-5)
        ):
            selected = [edges[k] for k in range(base) if selection[k] > 0.5]
            narrow = [candidates[e[0]] for e in selected]
            broad = [candidates[e[1]] for e in selected]
            assert len(selected) == n
            assert len({c["id"] for c in narrow}) == len({c["id"] for c in broad}) == n
            assert set(Counter(c["family"] for c in narrow).values()) == {per_family}
            assert (
                len({c["family"] for c in narrow}) == nf and len({c["family"] for c in broad}) == bf
            )
            assert Counter(e[2] for e in selected) == plan["roles"]
            for a, b, edge in zip(narrow, broad, selected, strict=True):
                assert a["example"]["action"] == b["example"]["action"]
                assert edge[2] in a["roles"] and edge[2] in b["roles"]
                assert abs(a["distance"] - b["distance"]) <= tolerances["distance_gap"]
                assert abs(a["remaining"] - b["remaining"]) <= tolerances["remaining_actions_gap"]
                la, lb = (c["example"]["prompt_length"] for c in (a, b))
                assert abs(la - lb) <= tolerances["prompt_gap"]
                assert abs(la - lb) <= tolerances["prompt_relative_gap"] * min(la, lb)
            totals = [sum(c["example"]["prompt_length"] for c in arm) for arm in (narrow, broad)]
            assert abs(totals[0] - totals[1]) <= ratio * min(totals)
            report.update(
                accepted=True,
                inconclusive_reason=None,
                pairings=[
                    {"narrow_id": e[0], "broad_id": e[1], "role": e[2], "length_gap": e[3]}
                    for e in selected
                ],
                prompt_tokens={
                    name: sum(c["example"]["prompt_length"] for c in arm)
                    for name, arm in [("narrow", narrow), ("broad", broad)]
                },
                length_gaps_sorted=sorted(e[3] for e in selected),
                identical_labels_overlap=len({c["id"] for c in narrow} & {c["id"] for c in broad}),
            )
            write(ROOT / "narrow-labels.json", narrow)
            write(ROOT / "broad-labels.json", broad)
    write(ROOT / "matching-result.json", report)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    pool, config = extract()
    match(pool, config)
