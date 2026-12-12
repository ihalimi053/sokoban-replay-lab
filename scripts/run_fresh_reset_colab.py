"""CLI-only free Colab execution with score-blind time decisions and per-pair downloads."""

import argparse
import hashlib
import json
import re
import signal
import subprocess
import time
import zipfile
from pathlib import Path

CLI = "colab"
ROOT = Path("results/fresh-reset-v1")
DATA = Path("data/generated/fresh-reset-v1")
SESSION = "sokoban-fresh-reset-20261208"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def audit_zip(path, expected, stage):
    assert sha(path) == expected
    destination = path.with_suffix("")
    destination.mkdir(exist_ok=False)
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        assert len(names) == len(set(names))
        assert all(not Path(n).is_absolute() and ".." not in Path(n).parts for n in names)
        assert all(not n.endswith((".bin",)) for n in names)
        z.extractall(destination)
    manifest = json.loads((destination / "output-manifest.json").read_text())
    assert set(manifest) == {
        str(p.relative_to(destination))
        for p in destination.rglob("*")
        if p.is_file() and p.name != "output-manifest.json"
    }
    for n, h in manifest.items():
        assert sha(destination / n) == h
    if stage == "setup":
        assert json.loads((destination / "ready.json").read_text())["status"] == "READY"
    else:
        # Only completion/provenance, never solve counts or probe accuracy before
        # deciding continuation. The controller leaves evaluation scores unread.
        assert json.loads((destination / "controller.json").read_text())["exit_code"] == 0
        assert not (destination / "failure.json").exists()
        provenance = json.loads((destination / "pair-provenance.json").read_text())
        assert provenance["arm_start_hashes"]["A"] == provenance["arm_start_hashes"]["B"]
        for arm in ["A", "B"]:
            assert (destination / ("adapter-" + arm) / "adapter_model.safetensors").exists()
            assert sum(1 for _ in (destination / ("episodes-" + arm + ".jsonl")).open()) == 40
    return destination


def release_runtime(started, run=subprocess.run):
    observations = {}
    for name, args in [("release", ["stop", "-s", SESSION]), ("sessions-after", ["sessions"])]:
        tick = time.monotonic()
        logpath = ROOT / (name + ".log")
        code = None
        error = None
        try:
            with logpath.open("x") as log:
                result = run(
                    [CLI, *args],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    timeout=120,
                    check=False,
                )
                code = result.returncode
        except BaseException as exc:
            error = repr(exc)
        observations[name] = {
            "command": [CLI, *args],
            "exit_code": code,
            "error": error,
            "seconds": time.monotonic() - tick,
            "log_sha256": sha(logpath) if logpath.exists() else None,
        }
        write(ROOT / (name + ".json"), observations[name])
    listing = (ROOT / "sessions-after.log").read_text()
    # An allocation can succeed remotely before the CLI saves its local alias.
    # Such endpoints appear as '[?] gpu-...' rather than SESSION. Alias absence
    # therefore does not prove release. Require the explicit server-empty marker.
    known = observations["sessions-after"]["exit_code"] == 0
    absent = True if known and "[colab] No active sessions found on server." in listing else None
    write(
        ROOT / "lifecycle.json",
        {
            "status": "RELEASED" if absent is True else "UNKNOWN",
            "observations": observations,
            "owned_session_absent": absent,
            "total_local_wall_seconds": time.monotonic() - started,
        },
    )


def main():
    def interrupted(signum, frame):
        raise SystemExit("Controller interrupted: " + str(signum))

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", type=Path, required=True)
    args = parser.parse_args()
    freeze = json.loads(args.freeze.read_text())
    assert freeze["status"] == "VERIFIED_PREEXECUTION"
    assert sha(DATA / "upload-manifest.json") == freeze["upload_manifest_sha256"]
    assert sha(Path(freeze["review_receipt"])) == freeze["review_receipt_sha256"]
    upload = json.loads((DATA / "upload-manifest.json").read_text())
    for name, h in upload["source_sha256"].items():
        assert sha(Path(name)) == h, name
    assert sha(DATA / "bundle.tar.gz") == upload["bundle_sha256"]
    assert sha(DATA / "execute.py") == upload["execute_sha256"]
    plan = json.loads((DATA / "plan.json").read_text())
    started = time.monotonic()
    deadline = started + plan["global_free_wall_seconds"]
    command_path = ROOT / "cli-commands.jsonl"
    if command_path.exists():
        raise ValueError("Preserve prior executions; do not silently rerun")

    def command(args, name, limit=180, allow_failure=False):
        before = time.monotonic()
        logpath = ROOT / (name + ".log")
        timeout = max(1, min(limit, deadline - before))
        print("CLI_START", name, flush=True)
        with logpath.open("x") as stream:
            try:
                r = subprocess.run(
                    [CLI, *args],
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    timeout=timeout,
                    check=False,
                )
                code = r.returncode
            except subprocess.TimeoutExpired:
                code = 124
        record = {
            "command": [CLI, *args],
            "exit_code": code,
            "seconds": time.monotonic() - before,
            "log": str(logpath),
            "log_sha256": sha(logpath),
        }
        with command_path.open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        print("CLI_END", name, code, round(record["seconds"], 2), flush=True)
        if code and not allow_failure:
            raise RuntimeError(name + " failed: " + str(code))
        return logpath.read_text(), code

    decisions = []
    completed = []
    allocated = False
    try:
        text, _ = command(["sessions"], "sessions-before")
        assert SESSION not in text, "Session name already owned elsewhere"
        usage, _ = command(["usage"], "usage-before")
        balance = re.search(r"Current balance:\s*([\d.]+)", usage)
        assert balance and float(balance[1]) == 0.0, "Require no paid compute units"
        # Mark ownership before request, so an ambiguous timeout still triggers stop.
        allocated = True
        command(["new", "-s", SESSION, "--gpu", "T4"], "allocate", 240)
        command(
            [
                "upload",
                "-s",
                SESSION,
                str(DATA / "bundle.tar.gz"),
                "/content/sokoban-fresh-reset.tar.gz",
            ],
            "upload",
            300,
        )
        text, _ = command(
            [
                "exec",
                "-s",
                SESSION,
                "-f",
                str(DATA / "execute.py"),
                "--env",
                "SOKOBAN_STAGE=setup",
                "--timeout",
                "660",
            ],
            "setup",
            720,
        )
        marker = json.loads(
            next(
                line.split("CLI_ARTIFACT=", 1)[1]
                for line in text.splitlines()
                if "CLI_ARTIFACT=" in line
            )
        )
        setupzip = ROOT / "setup-returned.zip"
        command(["download", "-s", SESSION, marker["path"], str(setupzip)], "download-setup", 180)
        audit_zip(setupzip, marker["sha256"], "setup")
        first_pair_seconds = None
        for index, seed in enumerate(plan["seeds"]):
            if index:
                usage, _ = command(["usage"], "usage-" + str(seed))
                balance = re.search(r"Current balance:\s*([\d.]+)", usage)
                remaining = deadline - time.monotonic()
                needed = 1.25 * first_pair_seconds * (len(plan["seeds"]) - index) + 300
                proceed = bool(balance and float(balance[1]) == 0.0 and remaining >= needed)
                decision = {
                    "next_seed": seed,
                    "remaining_seconds": remaining,
                    "required_seconds": needed,
                    "first_pair_including_download_seconds": first_pair_seconds,
                    "quota_observation": (
                        "zero paid units; free availability not numerically exposed"
                    ),
                    "continue": proceed,
                    "evaluation_metrics_read": False,
                }
                decisions.append(decision)
                write(ROOT / "continuation-decisions.json", decisions)
                print("BLIND_CONTINUATION", json.dumps(decision), flush=True)
                if not proceed:
                    break
            tick = time.monotonic()
            text, code = command(
                [
                    "exec",
                    "-s",
                    SESSION,
                    "-f",
                    str(DATA / "execute.py"),
                    "--env",
                    "SOKOBAN_STAGE=pair",
                    "--env",
                    "SOKOBAN_SEED=" + str(seed),
                    "--timeout",
                    "7260",
                ],
                "seed-" + str(seed),
                7320,
                allow_failure=True,
            )
            markers = [
                line.split("CLI_ARTIFACT=", 1)[1]
                for line in text.splitlines()
                if "CLI_ARTIFACT=" in line
            ]
            if not markers:
                raise RuntimeError("No saved pair artifact marker; stop, do not rerun")
            marker = json.loads(markers[-1])
            path = ROOT / ("seed-" + str(seed) + "-returned.zip")
            command(
                ["download", "-s", SESSION, marker["path"], str(path)], "download-" + str(seed), 180
            )
            audit_zip(path, marker["sha256"], "pair")
            if code:
                raise RuntimeError("Pair incomplete; downloaded failure evidence")
            elapsed = time.monotonic() - tick
            if first_pair_seconds is None:
                first_pair_seconds = elapsed
                write(
                    ROOT / "first-pair-timing.json",
                    {
                        "allocation_setup_first_pair_download_seconds": time.monotonic() - started,
                        "pair_including_download_seconds": elapsed,
                        "evaluation_metrics_read": False,
                    },
                )
            completed.append(
                {"seed": seed, "zip_sha256": sha(path), "pair_including_download_seconds": elapsed}
            )
            write(ROOT / "completed-pairs.json", completed)
        write(
            ROOT / "execution-summary.json",
            {
                "status": "COMPLETE" if len(completed) == 3 else "PARTIAL_TIME_OR_QUOTA",
                "completed": completed,
                "seconds_before_release": time.monotonic() - started,
                "decisions_blind_to_scores": True,
                "test_access": False,
            },
        )
    except BaseException as e:
        write(
            ROOT / "execution-failure.json",
            {
                "status": "BLOCKED",
                "error": repr(e),
                "completed": completed,
                "elapsed_seconds": time.monotonic() - started,
            },
        )
        raise
    finally:
        if allocated:
            release_runtime(started)


if __name__ == "__main__":
    main()
