"""Freeze the matched recovery-supervision design using verified local inputs."""

import argparse
import ast
import hashlib
import importlib
import json
import random
import shutil
import tarfile
import zipfile
from collections import Counter, defaultdict
from dataclasses import asdict
from functools import cache
from pathlib import Path

from fresh_reset_job import sha, write

from sokoban.memorization import Oracle
from sokoban.model_baseline import source_fingerprints
from sokoban.policies import GenerationLimits
from sokoban.recovery import continuation, replay_histories
from sokoban.rollout import verify_trajectory
from sokoban.sft_data import load_examples

DATA = Path("data/generated/recovery-sft-v1")
ROOT = Path("results/recovery-sft-v1")
RECOVERY = Path("results/recovery-study-v1")
PREVIOUS = Path("results/fresh-reset-v1")
HISTORICAL_DATA = Path("data/generated/fresh-reset-v1")


def read(path):
    return json.loads(path.read_text())


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def check_bound(path, manifest):
    if sha(path) != manifest["artifacts_sha256"][str(path)]:
        raise ValueError(f"Verified artifact changed: {path}")


def closest_subset(targets, available):
    """For sorted lengths, a minimum-L1 assignment exists without crossings."""

    @cache
    def match(i, j):
        if i == len(targets):
            return 0, ()
        if len(available) - j < len(targets) - i:
            return float("inf"), ()
        skip = match(i, j + 1)
        rest, indices = match(i + 1, j + 1)
        take = rest + abs(available[j] - targets[i]), (j, *indices)
        return min(take, skip)

    cost, chosen = match(0, 0)
    if cost == float("inf"):
        raise ValueError("Too few same-origin demonstrations for no-replacement matching")
    return chosen


def select_controls(treatment, demonstrations):
    """Pin shared prompts, then solve exact same-board, no-replacement L1 matching."""
    bindings = {}
    used = set()
    grouped = defaultdict(list)
    pool = defaultdict(list)
    for e in demonstrations:
        pool[e.origin].append(e)
    for i, item in enumerate(treatment):
        e = item["example"]
        matches = [d for d in pool[e["origin"]] if d.prompt == e["prompt"]]
        if matches:
            assert len(matches) == 1 and matches[0].action == e["action"]
            bindings[i] = matches[0]
            used.add((matches[0].origin, matches[0].turn))
        else:
            grouped[e["origin"]].append(i)
    for origin, indices in grouped.items():
        targets = sorted(indices, key=lambda i: (treatment[i]["example"]["prompt_length"], i))
        available = sorted(
            (d for d in pool[origin] if (origin, d.turn) not in used),
            key=lambda d: (d.prompt_length, d.turn),
        )

        lengths = [treatment[i]["example"]["prompt_length"] for i in targets]
        selected = closest_subset(lengths, [d.prompt_length for d in available])
        for i, j in zip(targets, selected, strict=True):
            bindings[i] = available[j]
    controls = [bindings[i] for i in range(len(treatment))]
    assert len({(e.origin, e.turn) for e in controls}) == len(treatment)
    return controls


def verified_inputs():
    prior = read(PREVIOUS / "manifest.json")
    recovery = read(RECOVERY / "manifest.json")
    assert prior["status"] == recovery["status"] == "VERIFIED"
    for directory in (PREVIOUS, RECOVERY):
        assert read(directory / "receipt.json")["manifest_sha256"] == sha(
            directory / "manifest.json"
        )
    for file in ("recovery-candidates.jsonl", "summary.json"):
        check_bound(RECOVERY / file, recovery)
    for file in ("plan.json", "prepared.json"):
        check_bound(HISTORICAL_DATA / file, prior)
    check_bound(Path("results/recovery-study-v1-review/final-receipt.json"), recovery)
    return prior, recovery


def data_for_training(payload, prior, recovery):
    baseline_file = Path("configs/baseline-v1.json")
    assert sha(baseline_file) == "c7b823bd424b410534315ccb09d730d6cf410d00d99e8bf4f2b26fb2aca713e1"
    shutil.copyfile(baseline_file, payload / "baseline.json")
    baseline = read(baseline_file)
    download_receipt = Path(baseline["model_download_receipt"])
    assert sha(download_receipt) == baseline["model_download_sha256"]
    download = read(download_receipt)
    snapshot = Path(download["snapshot"])
    for name in ("tokenizer.json", "tokenizer_config.json", "config.json"):
        assert sha(snapshot / name) == download["files"][name]["sha256"]
    tokenizer = importlib.import_module("transformers").AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False
    )

    demos_path = Path("data/generated/sft-complete-v2/train.jsonl")
    assert sha(demos_path) == "c28cd2160b9b39bb4af9074fb12f00a9c44a02891a7908a66f7b1151aff22666"
    demos = load_examples(demos_path)
    assert len(demos) == 1153
    candidates = read_rows(RECOVERY / "recovery-candidates.jsonl")
    assert len(candidates) == 33
    historical_plan = read(HISTORICAL_DATA / "plan.json")
    seeds = historical_plan["seeds"]
    verified = {}
    for seed in seeds:
        stem = f"seed-{seed}-returned"
        check_bound(RECOVERY / f"{stem}.zip", recovery)
        with zipfile.ZipFile(RECOVERY / f"{stem}.zip") as archive:
            original = archive.read("episodes.jsonl")
        for line in original.splitlines():
            row = json.loads(line)
            assert row["seed"] == seed and row["split"] == "train"
            t = verify_trajectory(json.dumps(row["trajectory"]))
            verified[seed, row["origin"]] = (row, t, replay_histories(t, tokenizer))

    counts = {k: Counter() for k in ("boards", "checkpoints", "roles", "roles_per_source")}
    probes = []
    optimal_actions = []
    oracle = Oracle()
    for item in candidates:
        e = item["example"]
        counts["boards"][e["origin"]] += 1
        counts["checkpoints"].update({str(s["episode_seed"]) for s in item["sources"]})
        counts["roles"].update({s["kind"] for s in item["sources"]})
        for s in item["sources"]:
            counts["roles_per_source"][s["kind"]] += 1
            row, t, history = verified[s["episode_seed"], e["origin"]]
            i = s["turn"]
            h = history[i]
            g = t.turns[i].generation
            assert row["adapter_sha256"] == s["adapter_sha256"]
            assert row["family"] == e["family"] and e["split"] == "train"
            assert h.board == item["board"] and h.actions_left == item["actions_left"]
            assert [asdict(m) for m in h.messages] == item["history"]
            assert h.actions_left == baseline["rollout"]["action_budget"] - i
            assert (g.prompt, list(g.prompt_ids)) == (
                e["prompt"],
                e["input_ids"][: e["prompt_length"]],
            )
            witness = item["witness_scoring_only"]
            status, teacher = continuation(t, h, witness, tokenizer)
            assert status == "fits" and teacher is not None and teacher.text == e["action"]
            assert teacher.completion_ids == tuple(
                tokenizer.encode(e["action"], add_special_tokens=False) + [tokenizer.eos_token_id]
            )
            assert len(teacher.completion_ids) == 2
            assert teacher.prompt_ids + teacher.completion_ids == tuple(e["input_ids"])
            assert tuple(e["labels"]) == (-100,) * len(teacher.prompt_ids) + teacher.completion_ids
            assert e["prompt_length"] == len(teacher.prompt_ids) and len(e["input_ids"]) <= 2048
        score = oracle.score(item["board"])
        assert score["complete"] and e["action"] in score["good_actions"]
        optimal_actions.append(score["good_actions"])
        c = t.config
        probes.append(
            {
                "history": item["history"],
                "limits": asdict(
                    GenerationLimits(
                        min(c.max_new_tokens, c.output_token_budget - h.output_used),
                        c.max_prompt_tokens,
                        c.total_token_budget - h.total_used,
                    )
                ),
            }
        )

    control = select_controls(candidates, demos)
    recovery_rows = [item["example"] for item in candidates]
    starts = Path("data/generated/recovery-study-v1/payload/starts.json")
    check_bound(starts, recovery)
    excluded_origins = {row["board_sha256"] for row in read(starts)}
    assert len(excluded_origins) == 12 and set(counts["boards"]) <= excluded_origins
    all_origins = sorted({e.origin for e in demos} - excluded_origins)
    select = random.Random(76233)
    common = [
        select.choice([e for e in demos if e.origin == b]) for b in select.sample(all_origins, 64)
    ]
    rows = {
        "ordinary": [asdict(e) for e in common],
        "control": [asdict(e) for e in control],
        "recovery": recovery_rows,
    }
    orders = {}
    for seed in seeds:
        rng = random.Random(seed)
        ordinary = list(range(64))
        rng.shuffle(ordinary)
        first, second = list(range(33)), list(range(33))
        rng.shuffle(first)
        rng.shuffle(second)
        orders[str(seed)] = {"ordinary": ordinary, "additional": first + second}
    for name, examples in rows.items():
        write(payload / (name + ".json"), examples)
    write(payload / "rehearsal-inputs.json", probes)
    # This accepted file has only the 40 public validation starts.
    level_file = HISTORICAL_DATA / "validation-starts.jsonl"
    assert (
        sha(level_file)
        == read(HISTORICAL_DATA / "prepared.json")["files_sha256"]["validation-starts.jsonl"]
    )
    val = read_rows(level_file)
    assert len(val) == len({r["board_sha256"] for r in val}) == 40
    assert all(r["split"] == "validation" for r in val)
    shutil.copyfile(level_file, payload / level_file.name)
    reference = {}
    for seed in seeds:
        stem = f"seed-{seed}-returned"
        check_bound(PREVIOUS / f"{stem}.zip", prior)
        dest = payload / "adapters" / str(seed)
        dest.mkdir(parents=True)
        with zipfile.ZipFile(PREVIOUS / f"{stem}.zip") as archive:
            for name in ("adapter_model.safetensors", "adapter_config.json"):
                (dest / name).write_bytes(archive.read("adapter-A/" + name))
            reference[str(seed)] = {
                "adapter_sha256": sha(dest / "adapter_model.safetensors"),
                "episodes_sha256": hashlib.sha256(archive.read("episodes-A.jsonl")).hexdigest(),
            }

    plan = {
        key: historical_plan[key]
        for key in (
            "seeds",
            "model_id",
            "model_revision",
            "model_files",
            "packages",
            "expected_torch",
        )
    }
    plan.update(
        references=reference,
        orders=orders,
        common_count=64,
        additional_count=66,
        common_updates=16,
        additional_updates=17,
        accumulation=4,
        context_cap=2048,
        learning_rate=5e-5,
        weight_decay=0,
        gradient_clip=1.0,
        schedule="constant",
        optimizer_start="fresh AdamW at accepted adapter, then shared exact snapshot",
        selection="final adapter only",
        sft_seed_for_common_selection=76233,
        worker_wall_seconds=960,
        work_wall_seconds=3600,
        cleanup_seconds=240,
        validation="40 same original starts, frozen unconstrained greedy evaluator",
        reference="previous verified Arm A replay on same suite and runtime stack",
        primary="treatment minus control solve rate; per-seed discordant board IDs",
        interval="10000 resamples of 40 shared board clusters, seed 71888, percentile 95%",
        rehearsal="exact labeled action, using unaltered histories and remaining token limits",
        solver_budget={"max_expansions": 10000, "max_states": 20000, "max_depth": 80},
        no_test=True,
        grpo_paused=True,
    )
    write(payload / "plan.json", plan)
    overlap = [
        i
        for i, (a, b) in enumerate(zip(control, recovery_rows, strict=True))
        if a.prompt == b["prompt"] and a.action == b["action"]
    ]
    assert len(overlap) == 1
    bindings = [
        {
            "slot": i,
            "origin": a.origin,
            "control_turn": a.turn,
            "recovery_turn": b["turn"],
            "control_prompt_tokens": a.prompt_length,
            "recovery_prompt_tokens": b["prompt_length"],
            "control_action": a.action,
            "recovery_action": b["action"],
            "sources": item["sources"],
        }
        for i, (a, b, item) in enumerate(zip(control, recovery_rows, candidates, strict=True))
    ]
    write(
        ROOT / "design.json",
        {
            "labels": len(candidates),
            "excluded": 0,
            "breakdown": counts,
            "rehearsal_optimal_actions": optimal_actions,
            "prior_candidate_exclusions": read(RECOVERY / "summary.json")["candidate_exclusions"],
            "exact_demonstration_overlap_slots": overlap,
            "pairings": bindings,
            "causal_input_tokens": {
                name: sum(len(e["input_ids"]) - 1 for e in examples)
                * (1 if name == "ordinary" else 2)
                for name, examples in rows.items()
            },
            "max_sequence_tokens": max(len(e["input_ids"]) for e in recovery_rows),
            "accepted_recovery_manifest": sha(RECOVERY / "manifest.json"),
            "accepted_history_manifest": sha(PREVIOUS / "manifest.json"),
        },
    )


def stage():
    prior, recovery = verified_inputs()
    ROOT.mkdir(exist_ok=False)
    payload = DATA / "payload"
    payload.mkdir(parents=True, exist_ok=False)
    data_for_training(payload, prior, recovery)
    source = payload / "src/sokoban"
    source.mkdir(parents=True)
    for name in (
        "__init__",
        "corpus",
        "engine",
        "evaluate",
        "hf_policy",
        "model_baseline",
        "policies",
        "reward",
        "rollout",
        "sft_data",
        "sft_train",
        "solver",
    ):
        shutil.copyfile(Path("src/sokoban") / f"{name}.py", source / f"{name}.py")
    for name in ("recovery_sft_job.py", "fresh_reset_job.py", "kaggle_gpu_probe.py"):
        shutil.copyfile(Path("scripts") / name, payload / name)
    supervisor = Path("scripts/run_repeatability.py").read_text()
    node = next(
        n
        for n in ast.parse(supervisor).body
        if isinstance(n, ast.FunctionDef) and n.name == "bounded_process"
    )
    (payload / "process_control.py").write_text(
        "import os\nimport signal\nimport subprocess\n\n\n"
        + ast.get_source_segment(supervisor, node)
        + "\n"
    )
    hashes = {str(p.relative_to(payload)): sha(p) for p in payload.rglob("*") if p.is_file()}
    write(payload / "input-manifest.json", hashes)
    archive = DATA / "bundle.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name in sorted([*hashes, "input-manifest.json"]):
            tar.add(payload / name, arcname=name, recursive=False)
    remote = (
        Path("scripts/fresh_reset_remote.py")
        .read_text()
        .replace("__BUNDLE_SHA__", sha(archive))
        .replace("/content/fresh-reset-v1", "/content/recovery-sft-v1")
        .replace("sokoban-fresh-reset.tar.gz", "sokoban-recovery-sft.tar.gz")
        .replace("fresh_reset_job.py", "recovery_sft_job.py")
        .replace(
            "    seed = int",
            '    worker_wall = json.loads((ROOT / "plan.json").read_text())'
            '["worker_wall_seconds"]\n    seed = int',
        )
        .replace("                7200,", "                worker_wall,")
    )
    compile(remote, "recovery-sft-colab", "exec")
    assert "7200" not in remote
    (DATA / "execute.py").write_text(remote)
    write(
        ROOT / "freeze.json",
        {
            "source_sha256": source_fingerprints(),
            "bundle_sha256": sha(archive),
            "execute_sha256": sha(DATA / "execute.py"),
            "plan_sha256": sha(payload / "plan.json"),
            "design_sha256": sha(ROOT / "design.json"),
            "input_manifest_sha256": sha(payload / "input-manifest.json"),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.parse_args()
    stage()
