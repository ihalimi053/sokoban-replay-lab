"""Run a frozen three-seed plan sequentially in the existing torch environment."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def require_torch_python() -> None:
    """Require the interpreter selected for the bounded training worker."""
    default = Path.home() / "miniforge3/envs/torch/bin/python"
    expected = os.environ.get("SOKOBAN_TORCH_PYTHON", str(default))
    if sys.executable != expected:
        raise ValueError("Set SOKOBAN_TORCH_PYTHON to the intended torch interpreter")


def bounded_process(command: list[str], log: object, timeout: int) -> int:
    """Own the whole child session, including a supervisor's GPU worker."""
    process = subprocess.Popen(
        command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
    )
    try:
        return process.wait(timeout=timeout)
    except BaseException:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        raise


def healthy_train(root: Path, seed: int) -> dict:
    from sokoban.grpo_pilot import validate_resume_state
    from sokoban.model_baseline import digest, source_fingerprints

    cfg_path = Path(f"configs/grpo-repeatability-{seed}.json")
    cfg = json.loads(cfg_path.read_text())
    summary = json.loads((root / f"seed-{seed}" / "run" / "summary.json").read_text())
    if summary["status"] != "PARTIAL" or not summary.get("last_checkpoint"):
        raise RuntimeError("No healthy pilot checkpoint; stop before next GPU job")
    checkpoint = Path(summary["last_checkpoint"])
    if checkpoint.parent != Path(f"checkpoints/sokoban-qwen05b-grpo-repeatability-{seed}"):
        raise RuntimeError("Unexpected checkpoint provenance")
    meta = json.loads((checkpoint / "manifest.json").read_text())
    if (
        summary["source_sha256"] != source_fingerprints()
        or meta["source_sha256"] != source_fingerprints()
        or meta["config_sha256"] != digest(cfg_path)
        or summary["config_sha256"] != digest(cfg_path)
        or meta["reference"] != summary["reference_initial"]
        or meta["reference"]["initial_adapter_sha256"] != cfg["initial_sft_sha256"]
    ):
        raise RuntimeError("Pilot provenance/reference changed")
    for filename, field in (
        ("adapter_model.safetensors", "adapter_sha256"),
        ("adapter_config.json", "adapter_config_sha256"),
        ("training_state.pt", "training_state_sha256"),
    ):
        if digest(checkpoint / filename) != meta[field]:
            raise RuntimeError("Incomplete/corrupt checkpoint")
    validate_resume_state(meta["state"], cfg)
    return {
        "checkpoint": str(checkpoint),
        "healthy_updates": meta["state"]["updates"],
        "stopping_reason": summary["stopping_reason"],
    }


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from sokoban.model_baseline import digest, source_fingerprints

    def interrupted(signum: int, frame: object) -> None:
        raise SystemExit(f"Interrupted: {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    plan_hash = digest(args.plan)
    plan = json.loads(args.plan.read_text())
    require_torch_python()
    if plan["seeds"] != [20261202, 20261203, 20261204]:
        raise ValueError("Frozen three-seed experiment required")
    if digest(Path(plan["review_receipt"])) != plan["review_receipt_sha256"]:
        raise ValueError("Independent pre-execution review missing/changed")
    root = Path(plan["output_root"])
    if (root / "execution.json").exists():
        raise ValueError("Never repeat a started experiment")
    records = []

    def write() -> None:
        (root / "execution.json").write_text(json.dumps(records, indent=2) + "\n")

    def run(label: str, command: list[str], timeout: int) -> None:
        if source_fingerprints() != plan["source_sha256"] or digest(args.plan) != plan_hash:
            raise RuntimeError("Frozen source/plan drift")
        for name, expected in plan["files_sha256"].items():
            if digest(Path(name)) != expected:
                raise RuntimeError(f"Frozen input changed: {name}")
        entry = {"label": label, "command": command, "status": "WIP"}
        records.append(entry)
        write()
        print(json.dumps({"starting": label}), flush=True)
        started = time.perf_counter()
        with (root / f"{label}.console.log").open("x") as log:
            try:
                exit_code = bounded_process(command, log, timeout)
                entry.update(exit_code=exit_code, status="completed")
            except BaseException as error:
                entry.update(exit_code=None, status="interrupted", error=repr(error))
                raise
            finally:
                entry["seconds"] = time.perf_counter() - started
                write()
        if entry["exit_code"] != 0:
            raise RuntimeError(f"{label} failed; stop downstream work")
        print(json.dumps({"completed": label, "seconds": entry["seconds"]}), flush=True)

    for seed in plan["seeds"]:
        run(
            f"train-{seed}",
            [
                sys.executable,
                "scripts/run_grpo_pilot.py",
                "--config",
                f"configs/grpo-repeatability-{seed}.json",
                "--output",
                str(root / f"seed-{seed}" / "run"),
                "--checkpoint-root",
                f"checkpoints/sokoban-qwen05b-grpo-repeatability-{seed}",
            ],
            630,
        )
        records[-1]["health"] = healthy_train(root, seed)
        write()
    run(
        "validation-sft",
        [
            sys.executable,
            "scripts/run_sft.py",
            "sft_eval",
            "--config",
            "configs/sft-v1.json",
            "--policy",
            "sft",
            "--output",
            str(root / "validation-sft"),
        ],
        950,
    )
    for seed in plan["seeds"]:
        run(
            f"validation-{seed}",
            [
                sys.executable,
                "scripts/run_grpo_validation.py",
                "--config",
                f"configs/grpo-repeatability-validation-{seed}.json",
                "--pilot",
                str(root / f"seed-{seed}" / "run"),
                "--output",
                str(root / f"seed-{seed}" / "validation"),
            ],
            950,
        )


if __name__ == "__main__":
    main()
