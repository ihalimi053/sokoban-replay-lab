"""Stage and collect a bounded, training-only recovery study through the Colab CLI."""

import ast
import json
import random
import re
import shutil
import signal
import subprocess
import time
import zipfile
from pathlib import Path

import run_fresh_reset_colab as prior

from sokoban.model_baseline import source_fingerprints
from sokoban.sft_data import train_records

ROOT = Path("results/recovery-study-v1")
DATA = Path("data/generated/recovery-study-v1")
SESSION = "sokoban-recovery-20261210"
SEEDS = [71001, 71002, 71003]
sha = prior.sha
write = prior.write


def stage():
    DATA.mkdir(parents=True, exist_ok=False)
    payload = DATA / "payload"
    payload.mkdir()
    previous = Path("results/fresh-reset-v1")
    receipt = Path("results/fresh-reset-v1-postreview/receipt.json")
    assert sha(receipt) == "a69ef4c73c722072762a1cfbded6b01d66718587b7f712e7dfd64cd127ae53db"
    accepted = json.loads((previous / "manifest.json").read_text())
    assert accepted["status"] == "VERIFIED" and accepted["review_receipt_sha256"] == sha(receipt)
    frozen = Path("data/generated/fresh-reset-v1")
    assert sha(frozen / "plan.json") == accepted["artifacts_sha256"][str(frozen / "plan.json")]
    old_plan = json.loads((frozen / "plan.json").read_text())
    baseline = Path("configs/baseline-v1.json")
    assert sha(baseline) == "c7b823bd424b410534315ccb09d730d6cf410d00d99e8bf4f2b26fb2aca713e1"
    shutil.copyfile(baseline, payload / "baseline.json")

    train = train_records(Path("data/generated/cpu-v1/levels.jsonl"))
    assert len(train) == 160
    rng = random.Random(73110)
    chosen = []
    buckets = ["moves_01_04", "moves_05_08", "moves_09_plus"]
    for bucket in buckets:
        candidates = sorted(
            (r for r in train if r["bucket"] == bucket), key=lambda r: r["board_sha256"]
        )
        chosen.extend(rng.sample(candidates, 4))
    fields = ("board", "board_sha256", "family", "split", "bucket")
    write(payload / "starts.json", [{key: r[key] for key in fields} for r in chosen])

    adapters = {}
    for seed in SEEDS:
        zip_path = previous / f"seed-{seed}-returned.zip"
        assert sha(zip_path) == accepted["artifacts_sha256"][str(zip_path)]
        dest = payload / "adapters" / str(seed)
        dest.mkdir(parents=True)
        folder = previous / f"seed-{seed}-returned/adapter-A"
        with zipfile.ZipFile(zip_path) as archive:
            for name in ("adapter_config.json", "adapter_model.safetensors"):
                assert (folder / name).read_bytes() == archive.read("adapter-A/" + name)
                shutil.copyfile(folder / name, dest / name)
        adapters[str(seed)] = sha(dest / "adapter_model.safetensors")

    plan = {
        key: old_plan[key]
        for key in ("model_id", "model_revision", "model_files", "packages", "expected_torch")
    }
    plan.update(
        seeds=SEEDS,
        adapters=adapters,
        split="train",
        selection_seed=73110,
        levels_per_bucket=4,
        attempts_per_episode=40,
        worker_wall_seconds=300,
        work_wall_seconds=1800,
        collector="production greedy history, all three Arm A finals",
        solver_budget={"max_expansions": 10000, "max_states": 20000, "max_depth": 80},
        repeated_tail_minimum=4,
        max_supervised_sequence=2048,
        prior_verified_receipt_sha256=sha(receipt),
    )
    write(payload / "plan.json", plan)
    source_root = payload / "src/sokoban"
    source_root.mkdir(parents=True)
    for module in (
        "__init__",
        "corpus",
        "engine",
        "evaluate",
        "hf_policy",
        "model_baseline",
        "policies",
        "reward",
        "rollout",
        "solver",
    ):
        shutil.copyfile(Path("src/sokoban") / f"{module}.py", source_root / f"{module}.py")
    for name in ("recovery_rollouts.py", "kaggle_gpu_probe.py"):
        shutil.copyfile(Path("scripts") / name, payload / name)
    supervisor = Path("scripts/run_repeatability.py").read_text()
    node = next(
        node
        for node in ast.parse(supervisor).body
        if isinstance(node, ast.FunctionDef) and node.name == "bounded_process"
    )
    (payload / "process_control.py").write_text(
        "import os\nimport signal\nimport subprocess\n\n\n"
        + ast.get_source_segment(supervisor, node)
        + "\n"
    )
    files = {str(p.relative_to(payload)): sha(p) for p in payload.rglob("*") if p.is_file()}
    write(payload / "input-manifest.json", files)
    # Only regular relative paths are allowed by the reviewed remote setup.
    import tarfile

    bundle = DATA / "bundle.tar.gz"
    with tarfile.open(bundle, "w:gz") as archive:
        for name in sorted([*files, "input-manifest.json"]):
            archive.add(payload / name, arcname=name, recursive=False)
    remote = (
        Path("scripts/fresh_reset_remote.py")
        .read_text()
        .replace("__BUNDLE_SHA__", sha(bundle))
        .replace("/content/fresh-reset-v1", "/content/recovery-study-v1")
        .replace("sokoban-fresh-reset.tar.gz", "sokoban-recovery-study.tar.gz")
        .replace("fresh_reset_job.py", "recovery_rollouts.py")
        .replace("                7200,", "                300,")
    )
    compile(remote, "recovery-colab", "exec")
    (DATA / "execute.py").write_text(remote)
    write(
        DATA / "freeze.json",
        {
            "source_sha256": source_fingerprints(),
            "bundle_sha256": sha(bundle),
            "execute_sha256": sha(DATA / "execute.py"),
            "files_sha256": files,
            "plan_sha256": sha(payload / "plan.json"),
        },
    )


def run():
    freeze = json.loads((DATA / "freeze.json").read_text())
    assert freeze["source_sha256"] == source_fingerprints()
    for name, field in [("bundle.tar.gz", "bundle_sha256"), ("execute.py", "execute_sha256")]:
        assert sha(DATA / name) == freeze[field]
    plan = json.loads((DATA / "payload/plan.json").read_text())
    assert sha(DATA / "payload/plan.json") == freeze["plan_sha256"]
    prior.ROOT, prior.SESSION = ROOT, SESSION
    started = time.monotonic()
    deadline = started + plan["work_wall_seconds"]
    owned = False
    completed = []

    def command(name, args, limit=120):
        path = ROOT / (name + ".log")
        tick = time.monotonic()
        argv = [prior.CLI, *args]
        try:
            with path.open("x") as log:
                code = subprocess.run(
                    argv,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    timeout=max(1, min(limit, deadline - tick)),
                    check=False,
                ).returncode
        except subprocess.TimeoutExpired:
            code = 124
        with (ROOT / "cli-commands.jsonl").open("a") as log:
            log.write(
                json.dumps(
                    {
                        "command": argv,
                        "exit_code": code,
                        "seconds": time.monotonic() - tick,
                        "log": str(path),
                        "sha256": sha(path),
                    }
                )
                + "\n"
            )
        return code, path.read_text()

    def require(name, args, limit=120):
        code, output = command(name, args, limit)
        if code:
            raise RuntimeError(f"{name} exited {code}")
        return output

    def stage_and_fetch(stage, name, seed=None):
        args = [
            "exec",
            "-s",
            SESSION,
            "-f",
            str(DATA / "execute.py"),
            "--env",
            "SOKOBAN_STAGE=" + stage,
            "--timeout",
            "480",
        ]
        if seed is not None:
            args.extend(["--env", "SOKOBAN_SEED=" + str(seed)])
        code, log = command(name, args, 540)
        markers = [
            line.split("CLI_ARTIFACT=", 1)[1]
            for line in log.splitlines()
            if "CLI_ARTIFACT=" in line
        ]
        if not markers:
            raise RuntimeError(f"{name} exited {code} without export. See {name}.log")
        marker = json.loads(markers[-1])
        archive = ROOT / (name + "-returned.zip")
        require("download-" + name, ["download", "-s", SESSION, marker["path"], str(archive)])
        assert sha(archive) == marker["sha256"]
        destination = archive.with_suffix("")
        with zipfile.ZipFile(archive) as result:
            for member in result.namelist():
                assert not Path(member).is_absolute() and ".." not in Path(member).parts
            assert len(result.namelist()) == len(set(result.namelist()))
            result.extractall(destination)
        hashes = json.loads((destination / "output-manifest.json").read_text())
        assert set(hashes) == {
            str(p.relative_to(destination))
            for p in destination.rglob("*")
            if p.is_file() and p.name != "output-manifest.json"
        }
        assert all(sha(destination / name) == expected for name, expected in hashes.items())
        if code:
            raise RuntimeError(f"{name} exited {code}. Downloaded diagnostics in {destination}")
        return destination

    def interrupt(signum, frame):
        raise SystemExit(f"Interrupted ({signum})")

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    with (ROOT / "launch.json").open("x") as claim:
        json.dump({"session": SESSION, "freeze_sha256": sha(DATA / "freeze.json")}, claim)
    try:
        assert SESSION not in require("sessions-before", ["sessions"])
        usage = require("usage", ["usage"])
        match = re.search(r"Current balance:\s*([\d.]+)", usage)
        if not match or float(match[1]) != 0:
            raise RuntimeError("Could not verify zero paid compute balance")
        owned = True
        require("allocate", ["new", "-s", SESSION, "--gpu", "T4"], 240)
        require(
            "upload",
            [
                "upload",
                "-s",
                SESSION,
                str(DATA / "bundle.tar.gz"),
                "/content/sokoban-recovery-study.tar.gz",
            ],
            240,
        )
        setup = stage_and_fetch("setup", "setup")
        assert (
            json.loads((setup / "ready.json").read_text())["bundle_sha256"]
            == (freeze["bundle_sha256"])
        )
        for seed in plan["seeds"]:
            result = stage_and_fetch("pair", f"seed-{seed}", seed)
            meta = json.loads((result / "collection.json").read_text())
            assert meta["episodes"] == 12 and meta["seed"] == seed
            assert meta["adapter_sha256"] == plan["adapters"][str(seed)]
            assert meta["plan_sha256"] == freeze["plan_sha256"]
            assert json.loads((result / "controller.json").read_text())["exit_code"] == 0
            completed.append(seed)
            write(ROOT / "completed.json", completed)
    except BaseException as error:
        write(ROOT / "execution-failure.json", {"error": repr(error), "completed": completed})
        raise
    finally:
        if owned:
            prior.release_runtime(started)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["stage", "run"])
    if parser.parse_args().stage == "stage":
        ROOT.mkdir(parents=True, exist_ok=True)
        stage()
    else:
        run()
