from dataclasses import asdict, replace

import pytest

from sokoban.fresh_reset import batches, reset_example, reset_messages
from sokoban.rollout import SYSTEM_PROMPT, RolloutConfig
from sokoban.sft_data import SFTExample


class Tokenizer:
    eos_token_id = 999

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        text = "".join(m["role"] + ":" + m["content"] + "\n" for m in messages[:-1])
        last = messages[-1]
        if add_generation_prompt:
            text += last["role"] + ":" + last["content"] + "\nassistant:"
            return self.encode(text) if tokenize else text
        text += "assistant:"
        return self.encode(text + last["content"]) + [999] + self.encode("\n")


def baseline():
    return {
        "system_prompt": SYSTEM_PROMPT,
        "rollout": asdict(RolloutConfig()),
        "rewards": {
            "version": "sparse-v1",
            "solve": 1.0,
            "attempt": -0.01,
            "invalid": -0.05,
            "deadlock": -1.0,
        },
    }


def original():
    return SFTExample(
        "parent", "family", "train", 3, "R", "history", (1, 2, 82, 999), (-100, -100, 82, 999), 2
    )


def test_reset_uses_production_budget_and_same_board_without_history_or_solver_fields():
    board = "#####\n#@$.#\n#####"
    messages = reset_messages(board, baseline())
    assert len(messages) == 2 and messages[0].content == SYSTEM_PROMPT
    assert messages[1].content == (
        "Board:\n" + board + "\nRemaining actions: 40\nRemaining output tokens: 160\n"
        "Remaining total tokens: 100000\nReply with one U/D/L/R."
    )
    e = reset_example(original(), board, Tokenizer(), baseline())
    assert (e.origin, e.family, e.turn, e.action) == ("parent", "family", 3, "R")
    assert e.input_ids[e.prompt_length :] == (82, 999)
    assert e.labels[: e.prompt_length] == (-100,) * e.prompt_length
    assert e.labels[e.prompt_length :] == (82, 999)
    assert "history" not in e.prompt and "solution" not in e.prompt


def test_reset_rejects_solved_or_nonintermediate_or_heldout_examples():
    with pytest.raises(ValueError, match="solved"):
        reset_messages("#####\n#@ *#\n#####", baseline())
    with pytest.raises(ValueError, match="intermediate"):
        reset_example(replace(original(), turn=0), "#####\n#@$.#\n#####", Tokenizer(), baseline())
    with pytest.raises(ValueError, match="split"):
        reset_example(
            replace(original(), split="validation"), "#####\n#@$.#\n#####", Tokenizer(), baseline()
        )


def test_reset_cannot_silently_change_action_or_termination_labels():
    tokenizer = Tokenizer()
    tokenizer.eos_token_id = 998
    with pytest.raises(ValueError):
        reset_example(original(), "#####\n#@$.#\n#####", tokenizer, baseline())


def test_batches_preserve_every_step_and_final_short_batch_exactly_once():
    first = batches(list(range(1153)), 4)
    second = batches(list(range(993)), 4)
    assert len(first) == 289 and len(first[-1]) == 1
    assert len(second) == 249 and len(second[-1]) == 1
    assert [i for b in first for i in b] == list(range(1153))
    assert [i for b in second for i in b] == list(range(993))
    with pytest.raises(ValueError):
        batches([1, 1], 4)
    with pytest.raises(ValueError):
        batches([1], 0)


def test_cleanup_timeout_preserves_receipts_and_still_checks_server(tmp_path, monkeypatch):
    import importlib.util
    import subprocess
    import time
    from pathlib import Path
    from types import SimpleNamespace

    path = Path(__file__).parents[1] / "scripts/run_fresh_reset_colab.py"
    spec = importlib.util.spec_from_file_location("paired_cli_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if "stop" in command:
            raise subprocess.TimeoutExpired(command, 120)
        kwargs["stdout"].write("[colab] No active sessions found on server.\n")
        return SimpleNamespace(returncode=0)

    module.release_runtime(time.monotonic(), run)
    import json

    result = json.loads((tmp_path / "lifecycle.json").read_text())
    assert len(calls) == 2 and result["owned_session_absent"] is True
    assert result["observations"]["release"]["exit_code"] is None
    assert "TimeoutExpired" in result["observations"]["release"]["error"]


def test_failed_server_listing_cannot_claim_runtime_is_released(tmp_path, monkeypatch):
    import importlib.util
    import json
    import time
    from pathlib import Path
    from types import SimpleNamespace

    spec = importlib.util.spec_from_file_location(
        "paired_cli_failure_test", Path(__file__).parents[1] / "scripts/run_fresh_reset_colab.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    module.release_runtime(time.monotonic(), lambda *args, **kwargs: SimpleNamespace(returncode=1))
    result = json.loads((tmp_path / "lifecycle.json").read_text())
    assert result["status"] == "UNKNOWN" and result["owned_session_absent"] is None


def test_unaliased_allocated_endpoint_cannot_claim_release(tmp_path, monkeypatch):
    import importlib.util
    import json
    import time
    from pathlib import Path
    from types import SimpleNamespace

    spec = importlib.util.spec_from_file_location(
        "paired_cli_orphan_test", Path(__file__).parents[1] / "scripts/run_fresh_reset_colab.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", tmp_path)

    def run(command, **kwargs):
        if "stop" in command:
            kwargs["stdout"].write("[colab] Session alias not found.\n")
            return SimpleNamespace(returncode=1)
        kwargs["stdout"].write("[?] gpu-t4-unaliased | Hardware: T4\n")
        return SimpleNamespace(returncode=0)

    module.release_runtime(time.monotonic(), run)
    result = json.loads((tmp_path / "lifecycle.json").read_text())
    assert result["status"] == "UNKNOWN" and result["owned_session_absent"] is None
