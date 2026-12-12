"""Hard bounded collection subprocess; kill its entire session on interruption."""

import argparse
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

from run_repeatability import bounded_process


def interrupted(signum: int, frame: object) -> None:
    raise SystemExit(128 + signum)


signal.signal(signal.SIGTERM, interrupted)
parser = argparse.ArgumentParser()
parser.add_argument("--config", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
if args.output.exists():
    raise ValueError("Never overwrite study")
cfg = json.loads(args.config.read_text())
if cfg["max_seconds"] != 600:
    raise ValueError("Hard600second study required")
args.output.parent.mkdir(parents=True, exist_ok=True)
command = [
    sys.executable,
    str(Path(__file__).with_name("run_collection_study.py")),
    "--config",
    str(args.config),
    "--output",
    str(args.output),
]
started = time.perf_counter()
record = {"command": command, "hard_seconds": 600}
try:
    with args.output.with_suffix(".console.log").open("x") as log:
        code = bounded_process(command, log, 600)
    record.update(exit_code=code, hard_timeout=False)
except subprocess.TimeoutExpired:
    code = 124
    record.update(exit_code=code, hard_timeout=True)
except BaseException as error:
    code = 1
    record.update(exit_code=code, error=repr(error))
    raise
finally:
    record["seconds"] = time.perf_counter() - started
    args.output.with_suffix(".execution.json").write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps(record), flush=True)
raise SystemExit(code)
