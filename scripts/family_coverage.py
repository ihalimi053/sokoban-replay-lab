"""Frozen collection and CPU matching for narrow versus broad recovery coverage."""

import argparse
import inspect
import json
import random
import shutil
import tarfile
from pathlib import Path

import run_recovery_colab as prior
from fresh_reset_job import sha, write

from sokoban.sft_data import train_records

ROOT = Path("results/family-coverage-v1")
DATA = Path("data/generated/family-coverage-v1")


def stage():
    ROOT.mkdir(exist_ok=False)
    payload = DATA / "payload"
    payload.mkdir(parents=True)
    previous = Path("data/generated/recovery-study-v1/payload")
    manifest = json.loads(Path("results/recovery-study-v1/manifest.json").read_text())
    assert manifest["status"] == "VERIFIED"
    assert (
        sha(Path("results/recovery-study-v1/manifest.json"))
        == json.loads(Path("results/recovery-study-v1/receipt.json").read_text())["manifest_sha256"]
    )
    for name in ("plan.json", "starts.json"):
        assert sha(previous / name) == manifest["artifacts_sha256"][str(previous / name)]
    assert (
        sha(previous / "input-manifest.json")
        == manifest["artifacts_sha256"][str(previous / "input-manifest.json")]
    )
    plan = json.loads((previous / "plan.json").read_text())
    original = json.loads((previous / "starts.json").read_text())
    common = json.loads(Path("data/generated/recovery-sft-v1/payload/ordinary.json").read_text())
    common_origins = {e["origin"] for e in common}
    assert len(common_origins) == 64
    original_ids = {r["board_sha256"] for r in original}
    records = train_records(Path("data/generated/cpu-v1/levels.jsonl"))
    extra = sorted(
        (
            r
            for r in records
            if r["board_sha256"] not in common_origins | original_ids and r["solution_length"] >= 3
        ),
        key=lambda r: r["board_sha256"],
    )
    extra = random.Random(81440).sample(extra, 28)
    fields = ("board", "board_sha256", "family", "split", "bucket")
    starts = original + [{k: r[k] for k in fields} for r in extra]
    assert len(starts) == len({r["family"] for r in starts}) == 40
    assert not {r["board_sha256"] for r in starts} & common_origins
    write(payload / "starts.json", starts)
    for name in ("baseline.json",):
        assert (
            sha(previous / name)
            == "c7b823bd424b410534315ccb09d730d6cf410d00d99e8bf4f2b26fb2aca713e1"
        )
        shutil.copyfile(previous / name, payload / name)
    for seed in plan["seeds"]:
        dest = payload / "adapters" / str(seed)
        dest.mkdir(parents=True)
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            p = previous / "adapters" / str(seed) / name
            # The accepted collection archive binds the original adapter input manifest.
            expected = json.loads((previous / "input-manifest.json").read_text())[
                str(p.relative_to(previous))
            ]
            assert sha(p) == expected
            shutil.copyfile(p, dest / name)
        assert sha(dest / "adapter_model.safetensors") == plan["adapters"][str(seed)]
    plan.pop("levels_per_bucket", None)
    plan["original12_levels_per_bucket"] = 4
    plan.update(
        levels=40,
        episodes=120,
        selection_seed=81440,
        worker_wall_seconds=600,
        work_wall_seconds=2400,
        cleanup_seconds=240,
        narrow_families=11,
        broad_families=33,
        labels_per_arm=33,
        roles={"after_detour": 22, "before_irreversible_push": 11},
        max_detour_examples_per_episode=2,
        matching={
            "type_and_action": "exact",
            "distance_gap": 2,
            "prompt_gap": 64,
            "prompt_relative_gap": 0.25,
            "remaining_actions_gap": 4,
            "total_prompt_relative_gap": 0.05,
            "seconds": 120,
        },
        training={
            "common": 64,
            "additional_presentations": 66,
            "updates": 33,
            "learning_rate": 5e-5,
            "worker_seconds": 960,
            "work_seconds": 3600,
        },
        inconclusive=[
            "fewer than33eligiblefamilies",
            "no verified feasible matching within120s",
            "missing matchedroles or budgets",
            "missing seed pair or integrity gate",
        ],
        expansion_rule=(
            "allthree broad solve counts strictly exceed narrow; mean gain>=2/40; "
            "report collected GPU minutes per gained solve; validation remains exploratory"
        ),
        eligibility=(
            "failedTRAINepisodes only, first2 unique postlegalnonoptimalmove states "
            "with solverwitness fitting originalremainingbudgets plus "
            "firstpreprovenirreversiblepush; original cap2048 action+EOS; "
            "dedup sameorigin,prompt,target withprovenance"
        ),
    )
    write(payload / "plan.json", plan)
    for module in ("src",):
        shutil.copytree(
            previous / module, payload / module, ignore=shutil.ignore_patterns("__pycache__")
        )
    shutil.copyfile(previous / "process_control.py", payload / "process_control.py")
    shutil.copyfile(Path("scripts/kaggle_gpu_probe.py"), payload / "kaggle_gpu_probe.py")
    collector = (
        Path("scripts/recovery_rollouts.py")
        .read_text()
        .replace("len(levels) != 12", "len(levels) != 40")
        .replace(
            'len({row["family"] for row in levels}) != 12',
            'len({row["family"] for row in levels}) != 40',
        )
        .replace("Expected 12 distinct training families", "Expected 40 distinct training families")
    )
    (payload / "recovery_rollouts.py").write_text(collector)
    hashes = {str(p.relative_to(payload)): sha(p) for p in payload.rglob("*") if p.is_file()}
    write(payload / "input-manifest.json", hashes)
    bundle = DATA / "bundle.tar.gz"
    with tarfile.open(bundle, "w:gz") as archive:
        for name in sorted([*hashes, "input-manifest.json"]):
            archive.add(payload / name, arcname=name, recursive=False)
    remote = (
        Path("scripts/fresh_reset_remote.py")
        .read_text()
        .replace("__BUNDLE_SHA__", sha(bundle))
        .replace("/content/fresh-reset-v1", "/content/family-coverage-v1")
        .replace("sokoban-fresh-reset.tar.gz", "sokoban-family-coverage.tar.gz")
        .replace("fresh_reset_job.py", "recovery_rollouts.py")
        .replace("                7200,", "                600,")
    )
    compile(remote, "family-collector", "exec")
    (DATA / "execute.py").write_text(remote)
    write(
        DATA / "freeze.json",
        {
            "bundle_sha256": sha(bundle),
            "execute_sha256": sha(DATA / "execute.py"),
            "plan_sha256": sha(payload / "plan.json"),
            "files_sha256": hashes,
        },
    )
    # Reuse the existing CLI runner, with only paths, count and caps changed.
    run = inspect.getsource(prior.run)
    run = (
        run.replace('meta["episodes"] == 12', 'meta["episodes"] == 40')
        .replace('"480"', '"660"')
        .replace("args, 540", "args, 720")
        .replace(
            "/content/sokoban-recovery-study.tar.gz", "/content/sokoban-family-coverage.tar.gz"
        )
    )
    compile(run, "family-cli-run", "exec")
    (ROOT / "collection-run.py.txt").write_text(run)
    write(
        ROOT / "design-freeze.json",
        {
            "data_freeze_sha256": sha(DATA / "freeze.json"),
            "cli_function_sha256": sha(ROOT / "collection-run.py.txt"),
            "study": plan,
        },
    )


def collect():
    freeze = json.loads((DATA / "freeze.json").read_text())
    design = json.loads((ROOT / "design-freeze.json").read_text())
    assert sha(DATA / "freeze.json") == design["data_freeze_sha256"]
    assert sha(ROOT / "collection-run.py.txt") == design["cli_function_sha256"]
    assert sha(DATA / "bundle.tar.gz") == freeze["bundle_sha256"]
    assert sha(DATA / "execute.py") == freeze["execute_sha256"]
    prior.ROOT, prior.DATA, prior.SESSION = ROOT, DATA, "sokoban-family-coverage-v1"
    namespace = dict(vars(prior))
    # The legacy runner checks source_fingerprints, while this study binds its explicit files.
    namespace["source_fingerprints"] = lambda: freeze.get("source_sha256", {})
    source = (
        (ROOT / "collection-run.py.txt")
        .read_text()
        .replace(
            'freeze["source_sha256"] == source_fingerprints()',
            'sha(DATA / "payload/plan.json") == freeze["plan_sha256"]',
        )
    )
    exec(compile(source, "family-cli-run", "exec"), namespace)
    namespace["run"]()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["stage", "collect"])
    args = parser.parse_args()
    stage() if args.mode == "stage" else collect()
