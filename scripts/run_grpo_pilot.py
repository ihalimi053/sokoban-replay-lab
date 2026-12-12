"""Bounded subprocess supervisor: hard wall timeout, complete console and execution receipt."""

import argparse
import importlib
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    importlib.import_module("sokoban.grpo_pilot").validate_config(cfg)
    if args.output.exists() or args.checkpoint_root.exists():
        raise ValueError("Run already exists")
    command = [
        sys.executable,
        str(Path(__file__).with_name("run_grpo_worker.py")),
        "--config",
        str(args.config),
        "--output",
        str(args.output),
        "--checkpoint-root",
        str(args.checkpoint_root),
    ]
    log = args.output.with_suffix(".console.log")
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    timed_out = False
    with log.open("x") as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
        try:
            exit_code = process.wait(timeout=cfg["max_seconds"])
        except subprocess.TimeoutExpired:
            timed_out = True
            process.kill()
            exit_code = process.wait()
    record = {
        "command": command,
        "child_exit_code": exit_code,
        "hard_timeout": timed_out,
        "seconds": time.perf_counter() - started,
        "console": str(log),
    }
    if timed_out:
        summary_path = args.output / "summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text())
            summary.update(
                {
                    "status": "PARTIAL",
                    "stopping_reason": "hard_wall_budget",
                    "inflight_work_may_be_incomplete": True,
                }
            )
            summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    args.output.with_suffix(".execution.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(record), flush=True)
    if exit_code and not timed_out:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
