import json
from pathlib import Path

import pytest

from sokoban.grpo_pilot import validate_config
from sokoban.grpo_validation import paired_outcomes


def test_explicit_update_group_rollout_and_time_bounds():
    cfg = json.loads(Path("configs/grpo-pilot-v1.json").read_text())
    validate_config(cfg)
    for key, value in [
        ("max_updates", 21),
        ("max_seconds", 601),
        ("max_groups", 41),
        ("max_rollouts", 81),
        ("max_updates", True),
        ("max_groups", 0),
        ("group_size", 3),
    ]:
        with pytest.raises(ValueError):
            validate_config(cfg | {key: value})


def test_paired_counts_and_mismatched_levels():
    m = paired_outcomes(
        {"a": True, "b": True, "c": False, "d": False},
        {"a": True, "b": False, "c": True, "d": False},
    )
    assert m["both_solved"] == m["sft_only"] == m["grpo_only"] == m["neither"] == 1
    assert m["count"] == 4
    with pytest.raises(ValueError):
        paired_outcomes({"a": True}, {"b": True})


def test_resume_counters_cannot_reset_or_exceed_budgets():
    from sokoban.grpo_pilot import validate_resume_state

    cfg = json.loads(Path("configs/grpo-pilot-v1.json").read_text())
    state = {
        "updates": 2,
        "groups": 3,
        "rollouts": 6,
        "cursor": 3,
        "zero_variance": 1,
        "consecutive_zero": 0,
        "resumed": False,
    }
    validate_resume_state(state, cfg)
    for field, value in [
        ("updates", 21),
        ("groups", 41),
        ("rollouts", 81),
        ("cursor", 0),
        ("zero_variance", 0),
        ("updates", True),
        ("resumed", 1),
    ]:
        with pytest.raises(ValueError):
            validate_resume_state(state | {field: value}, cfg)


def test_all_declared_rollout_and_resume_scope_limits():
    cfg = json.loads(Path("configs/grpo-pilot-v1.json").read_text())
    for key in cfg["rollout"]:
        changed = cfg | {"rollout": cfg["rollout"] | {key: cfg["rollout"][key] + 1}}
        with pytest.raises(ValueError):
            validate_config(changed)
    for key, value in [
        ("max_consecutive_zero_variance", 6),
        ("train_max_solution_length", 9),
        ("resume_after_update", 3),
        ("checkpoint_every", 2),
        ("learning_rate", float("nan")),
        ("kl_beta", 0),
        ("clip_epsilon", 0.3),
    ]:
        with pytest.raises(ValueError):
            validate_config(cfg | {key: value})


def test_expired_rollout_deadline_does_not_call_policy(monkeypatch):
    from sokoban.grpo_pilot import BudgetPolicy
    from sokoban.policies import GenerationLimits

    class Policy:
        def generate(self, messages, limits):
            raise AssertionError("Called model after deadline")

    monkeypatch.setattr("sokoban.grpo_pilot.time.perf_counter", lambda: 10)
    with pytest.raises(TimeoutError, match="wall_budget"):
        BudgetPolicy(Policy(), 10).generate([], GenerationLimits(4, 1024, 10000))


def test_model_download_file_and_receipt_provenance(tmp_path):
    from sokoban.grpo_pilot import verified_download
    from sokoban.model_baseline import digest

    model = tmp_path / "weights.bin"
    model.write_bytes(b"tiny fake file; no model load")
    receipt = tmp_path / "manifest.json"
    info = {"sha256": digest(model), "bytes": model.stat().st_size}
    receipt.write_text(json.dumps({
        "snapshot": str(tmp_path), "revision": "pinned", "files": {model.name: info},
    }))
    baseline = {"model_download_receipt": str(receipt),
                "model_download_sha256": digest(receipt), "model_revision": "pinned"}
    assert verified_download(baseline)["revision"] == "pinned"
    model.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="Base model file changed"):
        verified_download(baseline)
    with pytest.raises(RuntimeError, match="revision"):
        verified_download(baseline | {"model_revision": "other"})
    receipt.write_text(receipt.read_text() + " ")
    with pytest.raises(RuntimeError, match="receipt"):
        verified_download(baseline)


def test_reference_rejects_offset_views_sharing_underlying_storage():
    from types import SimpleNamespace

    from sokoban.grpo_reference import FrozenReference

    class Param:
        requires_grad = False
        grad = None

        def __init__(self, offset):
            self.offset = offset

        def data_ptr(self):
            return 100 + self.offset

        def untyped_storage(self):
            return SimpleNamespace(data_ptr=lambda: 100)

    reference = object.__new__(FrozenReference)
    reference.torch = None
    reference.model = SimpleNamespace(training=False, parameters=lambda: [Param(0)])
    actor = SimpleNamespace(parameters=lambda: [Param(8)])
    with pytest.raises(RuntimeError, match="storage aliases"):
        reference.check(actor, SimpleNamespace(param_groups=[]))


def test_supervisor_hard_timeout_preserves_last_complete_checkpoint(tmp_path, monkeypatch):
    import runpy
    import subprocess
    import sys

    module = runpy.run_path("scripts/run_grpo_pilot.py")
    output, checkpoints = tmp_path / "run", tmp_path / "checkpoints"
    config = tmp_path / "config.json"
    config.write_bytes(Path("configs/grpo-pilot-v1.json").read_bytes())
    monkeypatch.setattr(sys, "argv", ["run_grpo_pilot.py", "--config", str(config),
                                    "--output", str(output),
                                    "--checkpoint-root", str(checkpoints)])

    class Process:
        killed = False

        def __init__(self, command, **kwargs):
            assert command[1].endswith("run_grpo_worker.py")
            output.mkdir()
            checkpoints.mkdir()
            (output / "summary.json").write_text(json.dumps({
                "last_checkpoint": "healthy-group-2", "optimizer_updates": 2,
                "rollouts_attempted": 5, "status": "WIP",
            }))

        def wait(self, timeout=None):
            if not self.killed:
                assert timeout == 600
                raise subprocess.TimeoutExpired("worker", timeout)
            return -9

        def kill(self):
            self.killed = True

    monkeypatch.setattr(subprocess, "Popen", Process)
    module["main"]()
    summary = json.loads((output / "summary.json").read_text())
    assert summary["last_checkpoint"] == "healthy-group-2"
    assert summary["optimizer_updates"] == 2
    assert summary["rollouts_attempted"] == 5
    assert summary["stopping_reason"] == "hard_wall_budget"
    assert summary["inflight_work_may_be_incomplete"] is True
    execution = json.loads(output.with_suffix(".execution.json").read_text())
    assert execution["hard_timeout"] is True and execution["child_exit_code"] == -9
    with pytest.raises(ValueError, match="Run already exists"):
        module["main"]()


def test_reference_identity_survives_json_and_checkpoint_serialization():
    from types import SimpleNamespace

    from sokoban.grpo_reference import FrozenReference
    from sokoban.policies import Generation

    ref = object.__new__(FrozenReference)
    ref.anchor = Generation("R", "context", (1, 2), (3, 4))
    ref.initial_adapter_sha = "initial"
    ref.weights_sha = "weights"
    ref.anchor_logps = SimpleNamespace(tolist=lambda: [-1.0, -2.0])
    saved = json.loads(json.dumps(ref.identity()))
    assert saved == ref.identity()
    ref.compare_identity(saved)
    with pytest.raises(RuntimeError, match="Reference changed"):
        ref.compare_identity(saved | {"weights_sha256": "different"})
