from dataclasses import replace

import pytest

from sokoban.sft_audit import complete_gate
from sokoban.sft_data import SFTExample


def example(turn=0):
    return SFTExample(
        "origin", "family", "train", turn, "R", "prompt", (1, 49, 99), (-100, 49, 99), 1
    )


def test_complete_gate_rejects_missing_terminal_and_duplicate_steps():
    with pytest.raises(ValueError, match="Missing or duplicated"):
        complete_gate([example()], 2, 2048, 99)
    with pytest.raises(ValueError, match="Missing or duplicated"):
        complete_gate([example(), example()], 2, 2048, 99)
    complete_gate([example(), example(1)], 2, 2048, 99)


def test_final_action_must_survive_context_and_be_supervised():
    with pytest.raises(ValueError, match="Context policy"):
        complete_gate([example()], 1, 2, 99)
    with pytest.raises(ValueError):
        complete_gate([replace(example(), labels=(-100, -100, 99))], 1, 2048, 99)
    with pytest.raises(ValueError, match="Context policy"):
        complete_gate([example()], 1, 2048, 98)


class CharacterTokenizer:
    eos_token_id = ord("~")

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = "".join(f"<{m['role']}>{m['content']}~\n" for m in messages)
        if add_generation_prompt:
            text += "<assistant>"
        return self.encode(text) if tokenize else text


def test_reconstructs_final_push_dropped_after_successful_tokenization():
    import hashlib

    from sokoban.sft_audit import audit_record

    width = 245
    board = "#" * width + "\n#@ $." + " " * (width - 6) + "#\n" + "#" * width
    record = {
        "board": board,
        "board_sha256": hashlib.sha256(board.encode()).hexdigest(),
        "family": "fixture",
        "split": "train",
        "solution": "RR",
        "solution_length": 2,
    }
    config = {"rollout": {"action_budget": 40}, "rewards": {}, "system_prompt": "S"}
    made, trace, ledger = audit_record(record, CharacterTokenizer(), config, 2048)
    assert trace["solved"] and len(made) == 2
    assert ledger[0]["historical_retained"]
    terminal = ledger[-1]
    assert terminal["terminal"] and terminal["type"] == "push"
    assert terminal["generated"] and terminal["tokenized"]
    assert not terminal["historical_retained"]
    assert terminal["first_historical_drop"] == "retention_sequence_cap"
    assert 1024 < terminal["sequence_tokens"] <= 2048
    assert terminal["corrected_supervised"]
    with pytest.raises(ValueError, match="still drops"):
        audit_record(record, CharacterTokenizer(), config, 1024)
