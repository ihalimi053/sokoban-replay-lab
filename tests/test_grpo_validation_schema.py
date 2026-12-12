import json

import pytest

from sokoban.grpo_validation import load_sft_outcomes, validate_source_amendment
from sokoban.policies import ScriptedPolicy
from sokoban.rollout import RolloutConfig, rollout


def test_saved_sft_family_split_schema_is_read_without_modifying_records(tmp_path):
    t = rollout("#####\n#@$.#\n#####", ScriptedPolicy(["R"]), RolloutConfig(action_budget=1))
    row = {"level": "board", "family_split": "validation", "trajectory": json.loads(t.to_json())}
    p = tmp_path / "old.jsonl"
    p.write_text(json.dumps(row) + "\n")
    original = p.read_bytes()
    assert load_sft_outcomes(p) == {"board": True}
    assert p.read_bytes() == original
    row["split"] = "train"
    p.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError):
        load_sft_outcomes(p)


def test_validation_repair_cannot_whitelist_training_or_reward_source_changes():
    old = {"src/sokoban/grpo_pilot.py": "training", "src/sokoban/grpo_validation.py": "old"}
    new = old | {
        "src/sokoban/grpo_validation.py": "fixed",
        "tests/test_grpo_validation_schema.py": "tests",
    }
    amendment = {"status": "accepted", "training_snapshot": old, "evaluation_snapshot": new}
    validate_source_amendment(old, new, amendment)
    bad = new | {"src/sokoban/grpo_pilot.py": "changed"}
    with pytest.raises(ValueError):
        validate_source_amendment(old, bad, amendment | {"evaluation_snapshot": bad})
    with pytest.raises(ValueError):
        validate_source_amendment(old, new, amendment | {"status": "pending"})
