"""Launch the frozen recovery SFT experiment through the official free Colab CLI."""

import json
import re
import signal
import subprocess
import time
import zipfile
from pathlib import Path

import run_fresh_reset_colab as prior
from fresh_reset_job import sha, write
from prepare_recovery_sft import DATA, ROOT, read

SESSION = "sokoban-recovery-sft-v1"


def run():
    frozen = read(ROOT / "freeze.json")
    plan = read(DATA / "payload/plan.json")
    expected = {
        DATA / "bundle.tar.gz": frozen["bundle_sha256"],
        DATA / "execute.py": frozen["execute_sha256"],
        DATA / "payload/plan.json": frozen["plan_sha256"],
        DATA / "payload/input-manifest.json": frozen["input_manifest_sha256"],
        ROOT / "design.json": frozen["design_sha256"],
    }
    assert all(sha(path) == h for path, h in expected.items())
    assert all(sha(Path(name)) == h for name, h in frozen["source_sha256"].items())
    review = ROOT.parent / "recovery-sft-v1-review" / "preflight.json"
    accepted = read(review)
    assert accepted["status"] == "PASS" and accepted["freeze_sha256"] == sha(ROOT / "freeze.json")
    prior.ROOT, prior.SESSION = ROOT, SESSION
    started = time.monotonic()
    deadline = started + plan["work_wall_seconds"]
    owned = False
    done = []

    def command(name, args, limit=120, required=True):
        path = ROOT / (name + ".log")
        tick = time.monotonic()
        argv = [prior.CLI, *args]
        if deadline <= tick:
            raise TimeoutError("Colab work cap reached")
        try:
            with path.open("x") as log:
                code = subprocess.run(
                    argv,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    timeout=min(limit, deadline - tick),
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
                        "log_sha256": sha(path),
                    }
                )
                + "\n"
            )
        if code and required:
            raise RuntimeError(f"{name} exited {code}. See {path}")
        return code, path.read_text()

    def execute(stage, name, seed=None):
        args = [
            "exec",
            "-s",
            SESSION,
            "-f",
            str(DATA / "execute.py"),
            "--env",
            "SOKOBAN_STAGE=" + stage,
            "--timeout",
            "1050",
        ]
        if seed is not None:
            args.extend(["--env", "SOKOBAN_SEED=" + str(seed)])
        code, log = command(name, args, 1100, required=False)
        markers = [
            line.split("CLI_ARTIFACT=", 1)[1]
            for line in log.splitlines()
            if "CLI_ARTIFACT=" in line
        ]
        if not markers:
            raise RuntimeError(f"{name} exited {code} without export")
        marker = json.loads(markers[-1])
        assert marker["path"] == f"/content/recovery-sft-v1/{name}.zip"
        archive = ROOT / (name + "-returned.zip")
        rc, _ = command(
            "download-" + name,
            [
                "download",
                "-s",
                SESSION,
                marker["path"],
                str(archive),
            ],
            required=False,
        )
        if rc or not archive.is_file() or sha(archive) != marker["sha256"]:
            archive = ROOT / (name + "-retry-returned.zip")
            command(
                "download-retry-" + name,
                [
                    "download",
                    "-s",
                    SESSION,
                    marker["path"],
                    str(archive),
                ],
            )
        assert sha(archive) == marker["sha256"]
        destination = ROOT / (name + "-returned")
        destination.mkdir(exist_ok=False)
        with zipfile.ZipFile(archive) as result:
            names = result.namelist()
            assert len(names) == len(set(names))
            assert all(not Path(n).is_absolute() and ".." not in Path(n).parts for n in names)
            result.extractall(destination)
        hashes = read(destination / "output-manifest.json")
        assert set(hashes) == {
            str(p.relative_to(destination))
            for p in destination.rglob("*")
            if p.is_file() and p.name != "output-manifest.json"
        }
        assert all(sha(destination / path) == h for path, h in hashes.items())
        if code:
            raise RuntimeError(f"{name} exited {code}. Saved returned diagnostics.")
        return destination, archive

    def interrupt(signum, frame):
        raise SystemExit(f"Controller interrupted ({signum})")

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    with (ROOT / "launch.json").open("x") as claim:
        json.dump(
            {
                "session": SESSION,
                "freeze_sha256": sha(ROOT / "freeze.json"),
                "preflight_sha256": sha(review),
            },
            claim,
        )
    try:
        assert SESSION not in command("sessions-before", ["sessions"])[1]
        usage = command("usage", ["usage"])[1]
        balance = re.search(r"Current balance:\s*([\d.]+)", usage)
        if not balance or float(balance[1]) != 0.0:
            raise RuntimeError("Could not verify zero paid compute balance")
        owned = True
        command("allocate", ["new", "-s", SESSION, "--gpu", "T4"], 240)
        command(
            "upload",
            [
                "upload",
                "-s",
                SESSION,
                str(DATA / "bundle.tar.gz"),
                "/content/sokoban-recovery-sft.tar.gz",
            ],
            240,
        )
        setup, _ = execute("setup", "setup")
        assert read(setup / "ready.json")["bundle_sha256"] == frozen["bundle_sha256"]
        for seed in plan["seeds"]:
            output, archive = execute("pair", f"seed-{seed}", seed)
            stats = read(output / "pair.json")
            assert stats["seed"] == seed and stats["status"] == "COMPLETE"
            assert stats["plan_sha256"] == frozen["plan_sha256"]
            assert stats["input_manifest_sha256"] == frozen["input_manifest_sha256"]
            assert stats["before_adapter_sha256"] == plan["references"][str(seed)]["adapter_sha256"]
            assert read(output / "controller.json")["exit_code"] == 0
            done.append({"seed": seed, "archive": str(archive), "sha256": sha(archive)})
            write(ROOT / "completed.json", done)
            print(f"Downloaded seed {seed}", flush=True)
    except BaseException as error:
        write(ROOT / "failure.json", {"error": repr(error), "completed": done})
        raise
    finally:
        if owned:
            prior.release_runtime(started)


if __name__ == "__main__":
    run()
