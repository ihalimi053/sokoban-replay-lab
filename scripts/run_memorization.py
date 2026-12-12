"""Bounded stages for Prompt1 only, using the existing torch environment."""

import argparse
import importlib
import json
import signal
import sys
import time
from pathlib import Path

from run_repeatability import bounded_process, require_torch_python

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def interrupt(signum: int, frame: object) -> None:
    raise SystemExit(128 + signum)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", choices=["prepare", "before", "train", "after", "run"], required=True
    )
    args = parser.parse_args()
    if args.stage != "run":
        sys.argv = [sys.argv[0], args.stage]
        importlib.import_module("sokoban.memorization_run").main()
        return
    from sokoban.model_baseline import digest, source_fingerprints

    root = Path("results/memorization-v1")
    plan = json.loads((root / "frozen-plan.json").read_text())
    if (root / "execution.json").exists():
        raise ValueError("Never repeat a started run")
    require_torch_python()
    executions = []
    for stage in ["before", "train", "after"]:
        if source_fingerprints() != plan["source_sha256"]:
            raise RuntimeError("Source drift")
        if any(digest(Path(p)) != h for p, h in plan["files_sha256"].items()):
            raise RuntimeError("Frozen input drift")
        cmd = [sys.executable, "scripts/run_memorization.py", "--stage", stage]
        e = {"stage": stage, "command": cmd, "status": "WIP", "hard_seconds": 600}
        executions.append(e)
        (root / "execution.json").write_text(json.dumps(executions, indent=2) + "\n")
        tick = time.perf_counter()
        print(json.dumps({"starting": stage}), flush=True)
        try:
            with (root / f"{stage}.console.log").open("x") as log:
                e["exit_code"] = bounded_process(cmd, log, 600)
            e["status"] = "completed"
        except BaseException as error:
            e.update(status="failed", error=repr(error))
            raise
        finally:
            e["seconds"] = time.perf_counter() - tick
            (root / "execution.json").write_text(json.dumps(executions, indent=2) + "\n")
        if e["exit_code"] != 0:
            raise RuntimeError("Stage failed; stop downstream work")
        print(json.dumps({"completed": stage, "seconds": e["seconds"]}), flush=True)
    # Prompt2 is deliberately not launched by this experiment.


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupt)
    main()
