"""Explicit horizon-only profile scope and boundary regression tests."""

import json
from pathlib import Path

import pytest

from sokoban.grpo_pilot import validate_config
from sokoban.policies import ScriptedPolicy
from sokoban.rollout import RolloutConfig, rollout, verify_trajectory


def test_repeatability_profile_is_explicit_and_bounded() -> None:
    cfg = json.loads(Path("configs/grpo-repeatability-20261202.json").read_text())
    validate_config(cfg)
    for key, value in [("max_updates", 21), ("max_seconds", 601), ("max_rollouts", 81)]:
        with pytest.raises(ValueError):
            validate_config({**cfg, key: value})
    for profile in ["unknown", "pilot-h8-v1"]:
        with pytest.raises(ValueError):
            validate_config({**cfg, "profile": profile})
    with pytest.raises(ValueError):
        validate_config({**cfg, "rollout": {**cfg["rollout"], "max_prompt_tokens": 1024}})
    validate_config(json.loads(Path("configs/grpo-pilot-v1.json").read_text()))


def test_horizon_twelve_solves_at_boundary_after_detours() -> None:
    board = "######\n#@ $.#\n######"
    # Ten blocked U attempts followed by two right actions solve at the new boundary.
    t = rollout(board, ScriptedPolicy("U" * 10 + "RR"), RolloutConfig(action_budget=12))
    assert t.solved and t.terminated and not t.truncated
    assert len(t.turns) == 12
    verify_trajectory(t.to_json())


def test_repeatability_timeout_kills_descendant_process(tmp_path: Path) -> None:
    import runpy
    import subprocess
    import sys

    runner = runpy.run_path("scripts/run_repeatability.py")
    pid_path = tmp_path / "child.pid"
    code = (
        "import subprocess,sys,time;from pathlib import Path;"
        'p=subprocess.Popen([sys.executable,"-c","import time;time.sleep(60)"]);'
        f"Path({str(pid_path)!r}).write_text(str(p.pid));time.sleep(60)"
    )
    with (tmp_path / "log").open("w") as log:
        with pytest.raises(subprocess.TimeoutExpired):
            runner["bounded_process"]([sys.executable, "-c", code], log, 1)
    pid = int(pid_path.read_text())
    stat = Path(f"/proc/{pid}/stat")
    # A killed orphan can briefly remain a zombie pending init reaping, but cannot run.
    assert not stat.exists() or stat.read_text().split()[2] == "Z"
