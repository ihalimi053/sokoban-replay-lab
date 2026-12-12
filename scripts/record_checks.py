"""Execute the exact CPU gates in existing ml; preserve raw outputs and hashed inputs."""

import argparse
import hashlib
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    baseline = importlib.import_module("sokoban.model_baseline")
    before = baseline.source_fingerprints()
    env = dict(os.environ, PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
    commands = []
    for name, command in [
        ("pytest", ["python", "-m", "pytest", "-q"]),
        ("ruff", ["python", "-m", "ruff", "check", "."]),
        ("mypy", ["python", "-m", "mypy", "src"]),
    ]:
        started = time.perf_counter()
        result = subprocess.run(command, env=env, text=True, capture_output=True)
        log = args.output / f"{name}.log"
        log.write_text(result.stdout + result.stderr)
        commands.append(
            {
                "command": command,
                "exit_code": result.returncode,
                "log": str(log),
                "sha256": hashlib.sha256(log.read_bytes()).hexdigest(),
                "seconds": time.perf_counter() - started,
            }
        )
        print(json.dumps(commands[-1]), flush=True)
        print(result.stdout + result.stderr, flush=True)
    after = baseline.source_fingerprints()
    receipt = {
        "status": "PARTIAL",
        "executable": sys.executable,
        "python": sys.version,
        "source_sha256": before,
        "commands": commands,
        "source_unchanged": before == after,
        "reviewer_evidence": None,
    }
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    if before != after or any(c["exit_code"] for c in commands):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
