"""Freeze-guarded paired experiment: six serial token-matched runs, then six validations."""

from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

from run_repeatability import bounded_process, require_torch_python


def validate_cases(plan: dict) -> None:
    from sokoban.collector_grpo import validate_config

    root = Path(plan["output_root"])
    expected = {
        (seed, arm)
        for seed in (50501, 50502, 50503)
        for arm in ("initial_group2", "intermediate_group2")
    }
    seen, paths = set(), set()
    if len(plan["cases"]) != 6:
        raise ValueError("Exactly six unique cases required")
    for case in plan["cases"]:
        cfg_path = Path(case["config"])
        cfg = json.loads(cfg_path.read_text())
        validate_config(cfg)
        key = (cfg["seed"], cfg["arm"])
        seed, arm = key
        name = f"{seed}-{arm}"
        expected_paths = {
            "config": Path(f"configs/collector-{name}.json"),
            "output": root / f"seed-{seed}" / arm / "run",
            "validation": root / f"seed-{seed}" / arm / "validation",
            "checkpoint_root": Path(f"checkpoints/sokoban-qwen05b-collector-{name}"),
        }
        if key not in expected or key in seen or case["name"] != name:
            raise ValueError("Case identities must be the exact paired seed/arm cross-product")
        for field, expected_path in expected_paths.items():
            if Path(case[field]).resolve() != expected_path.resolve():
                raise ValueError("Case path/config identity changed")
            if field != "config":
                resolved = expected_path.resolve()
                if resolved in paths or expected_path.exists():
                    raise ValueError("Case paths overlap or already exist")
                paths.add(resolved)
        seen.add(key)
    if seen != expected:
        raise ValueError("Incomplete paired cross-product")


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from sokoban.collector_grpo import validate_config, validate_state
    from sokoban.model_baseline import digest, source_fingerprints

    def interrupted(signum: int, frame: object) -> None:
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted)
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    plan_hash = digest(args.plan)
    plan = json.loads(args.plan.read_text())
    require_torch_python()
    if plan["seeds"] != [50501, 50502, 50503] or len(plan["cases"]) != 6:
        raise ValueError("Predeclared three paired seeds required")
    if digest(Path(plan["review_receipt"])) != plan["review_receipt_sha256"]:
        raise ValueError("Pre-execution independent review changed")
    validate_cases(plan)
    root = Path(plan["output_root"])
    execution = []
    if (root / "execution.json").exists():
        raise ValueError("Never repeat an executed plan")

    def write() -> None:
        (root / "execution.json").write_text(json.dumps(execution, indent=2) + "\n")

    def run(label: str, command: list[str], seconds: int) -> None:
        if source_fingerprints() != plan["source_sha256"] or digest(args.plan) != plan_hash:
            raise RuntimeError("Frozen source/plan drift")
        for name, expected in plan["files_sha256"].items():
            if digest(Path(name)) != expected:
                raise RuntimeError(f"Input drift: {name}")
        entry = {"label": label, "command": command, "hard_seconds": seconds, "status": "WIP"}
        execution.append(entry)
        write()
        print(json.dumps({"starting": label}), flush=True)
        tick = time.perf_counter()
        try:
            with (root / f"{label}.console.log").open("x") as log:
                code = bounded_process(command, log, seconds)
            entry.update(exit_code=code, status="completed")
        except subprocess.TimeoutExpired:
            entry.update(exit_code=124, status="hard_timeout")
            raise
        except BaseException as error:
            entry.update(exit_code=None, status="interrupted", error=repr(error))
            raise
        finally:
            entry["seconds"] = time.perf_counter() - tick
            write()
        if entry["exit_code"] != 0:
            raise RuntimeError("Stage failed; stop downstream work")
        print(json.dumps({"completed": label, "seconds": entry["seconds"]}), flush=True)

    def health(case: dict) -> None:
        cfg_path = Path(case["config"])
        cfg = json.loads(cfg_path.read_text())
        validate_config(cfg)
        run_path = Path(case["output"])
        s = json.loads((run_path / "summary.json").read_text())
        if (
            s["status"] != "PARTIAL"
            or not s["exact_generated_budget_met"]
            or s["generated_tokens"] != 512
            or s["totals"]["generated_tokens"] != 512
            or s["reference_initial"] != s["reference_final"]
        ):
            raise RuntimeError("Equal budget/reference gate failed; no extension or retry")
        path = Path(s["last_checkpoint"])
        m = json.loads((path / "manifest.json").read_text())
        if (
            path.parent != Path(case["checkpoint_root"])
            or m["source_sha256"] != source_fingerprints()
            or s["source_sha256"] != source_fingerprints()
            or m["config_sha256"] != digest(cfg_path)
            or s["config_sha256"] != digest(cfg_path)
            or m["reference"] != s["reference_initial"]
            or m["state"] != s["state"]
        ):
            raise RuntimeError("Checkpoint provenance/state mismatch")
        validate_state(m["state"], cfg)
        for filename, field in [
            ("adapter_model.safetensors", "adapter_sha256"),
            ("adapter_config.json", "adapter_config_sha256"),
            ("training_state.pt", "training_state_sha256"),
        ]:
            if digest(path / filename) != m[field]:
                raise RuntimeError("Incomplete checkpoint")
        execution[-1]["health"] = {
            "checkpoint": str(path),
            "generated_tokens": 512,
            "updates": s["optimizer_updates"],
        }
        write()

    for case in plan["cases"]:
        run(
            f"train-{case['name']}",
            [
                sys.executable,
                "scripts/run_collector_stage.py",
                "collector_grpo",
                "--config",
                case["config"],
                "--output",
                case["output"],
                "--checkpoint-root",
                case["checkpoint_root"],
            ],
            600,
        )
        health(case)
    # All six checkpoints fixed before any reused development validation outcomes.
    for case in plan["cases"]:
        run(
            f"validation-{case['name']}",
            [
                sys.executable,
                "scripts/run_collector_stage.py",
                "collector_eval",
                "--train-config",
                case["config"],
                "--run",
                case["output"],
                "--output",
                case["validation"],
            ],
            950,
        )


if __name__ == "__main__":
    main()
