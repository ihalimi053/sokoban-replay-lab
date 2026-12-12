import json
from dataclasses import asdict, replace

import pytest

from sokoban.sft_data import SFTExample, build_examples, causal_parts, load_examples, train_records


def example():
    return SFTExample(
        "origin", "family", "train", 0, "R", "prefix", (1, 2, 49, 99), (-100, -100, 49, 99), 2
    )


def test_causal_shift_predicts_action_then_eos_without_prompt_targets():
    e = example()
    context, targets = causal_parts(e)
    assert context == (1, 2, 49) and targets == (49, 99)
    positions = [i - 1 for i, label in enumerate(e.labels) if label != -100]
    assert positions == [len(context) - len(targets), len(context) - 1]
    assert e.labels[0:2] == (-100, -100)


@pytest.mark.parametrize(
    "change",
    [
        {"split": "validation"},
        {"split": "test"},
        {"labels": (1, -100, 49, 99)},
        {"labels": (-100, -100, -100, 99)},
        {"labels": (-100, -100, 49, 98)},
        {"prompt_length": 0},
        {"action": "RR"},
        {"input_ids": (1, 2, True, 99)},
    ],
)
def test_reject_wrong_split_prompt_targets_and_misalignment(change):
    with pytest.raises(ValueError):
        causal_parts(replace(example(), **change))


def test_heldout_record_cannot_create_training_descendants():
    for split in ["validation", "test"]:
        with pytest.raises(ValueError, match="descendants"):
            build_examples({"split": split}, object(), {}, 1024)


def test_train_selector_stops_before_any_heldout_records(tmp_path):
    import hashlib

    from sokoban.corpus import family_id

    board = "#####\n#@$.#\n#####"
    row = {
        "split": "train",
        "board": board,
        "board_sha256": hashlib.sha256(board.encode()).hexdigest(),
        "family": family_id(board),
        "solution": "R",
    }
    path = tmp_path / "corpus.jsonl"
    # Deliberately invalid JSON after train: selector must never inspect it.
    path.write_text(json.dumps(row) + "\nSEALED TEST CONTENT\n")
    path.with_suffix(".manifest.json").write_text(
        json.dumps(
            {
                "data_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "split_counts": {"train": 1},
            }
        )
    )
    assert train_records(path) == [row]


def test_sft_file_integrity_and_split_guard(tmp_path):
    import hashlib

    path = tmp_path / "train.jsonl"

    def save(e):
        path.write_text(json.dumps(asdict(e)) + "\n")
        path.with_suffix(".manifest.json").write_text(
            json.dumps(
                {"examples_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "examples": 1}
            )
        )

    save(example())
    assert load_examples(path) == [example()]
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="hash"):
        load_examples(path)
    save(replace(example(), split="validation"))
    with pytest.raises(ValueError, match="labels/split"):
        load_examples(path)


def test_probe_gate_binds_real_step_to_current_source_config_and_data():
    from sokoban.sft_train import validate_probe

    probe = {
        "status": "PARTIAL",
        "optimizer_steps": 1,
        "reload": {"reload_state_exact": True},
        "config_sha256": "config",
        "examples_sha256": "examples",
        "source_sha256": {"trainer.py": "source"},
    }
    validate_probe(probe, "config", "examples", {"trainer.py": "source"})
    for key, value in [
        ("status", "BLOCKED"),
        ("optimizer_steps", 0),
        ("reload", {"reload_state_exact": False}),
        ("config_sha256", "changed"),
        ("examples_sha256", "changed"),
        ("source_sha256", {"trainer.py": "changed"}),
    ]:
        with pytest.raises(ValueError, match="gate"):
            validate_probe(probe | {key: value}, "config", "examples", {"trainer.py": "source"})


@pytest.mark.parametrize("losses", [(float("nan"), 1.0), (1.0, float("nan"))])
def test_reload_gate_rejects_nonfinite_loss_even_with_equal_adapter_state(
    tmp_path, monkeypatch, losses
):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from sokoban import sft_train

    values = iter(losses)
    monkeypatch.setattr(
        sft_train, "action_loss", lambda *args: SimpleNamespace(item=lambda: next(values))
    )
    model = SimpleNamespace(eval=lambda: None, save_pretrained=lambda *a, **k: None)
    model.unload = lambda: model
    peft = SimpleNamespace(
        get_peft_model_state_dict=lambda m: {},
        PeftModel=SimpleNamespace(from_pretrained=lambda *a, **k: model),
    )
    torch = SimpleNamespace(inference_mode=nullcontext)
    with pytest.raises(RuntimeError, match="output mismatch"):
        sft_train.save_and_verify(model, torch, peft, tmp_path / "checkpoint", example(), {})


def test_validation_metrics_distinguish_validity_legality_and_solving():
    from sokoban.policies import ScriptedPolicy
    from sokoban.rollout import RolloutConfig, rollout
    from sokoban.sft_eval import measure

    board = "#####\n#@$.#\n#####"
    invalid = rollout(board, ScriptedPolicy(["RR"]), RolloutConfig(action_budget=1))
    blocked = rollout(board, ScriptedPolicy(["U"]), RolloutConfig(action_budget=1))
    solved = rollout(board, ScriptedPolicy(["R"]), RolloutConfig(action_budget=1))
    m = measure([invalid, blocked, solved])
    assert m["attempts"] == 3 and m["invalid_outputs"] == 1 and m["legal_moves"] == 1
    assert m["blocked_moves"] == 1 and m["solved"] == 1 and m["truncations"] == 2
    assert m["protocol_valid_rate"] == pytest.approx(2 / 3)
    assert m["legal_move_rate"] == pytest.approx(1 / 3)
