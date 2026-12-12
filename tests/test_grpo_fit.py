import math

import pytest

from sokoban.grpo_fit import advantages, token_logps, validate_sft_gate
from sokoban.policies import Generation


def test_group_normalization_and_zero_variance_skip():
    assert advantages([-1, -1]) is None
    assert advantages([0, 2]) == [-1, 1]
    assert advantages([2, 0]) == [1, -1]
    for r in ([0], [0, 1, 2], [0, math.nan]):
        with pytest.raises(ValueError):
            advantages(r)


def test_grpo_gate_rejects_stale_checkpoint_data_or_nonfinite_protocol():
    validation = {
        "status": "PARTIAL", "completed": 40, "split": "validation", "test_access": False,
        "protocol_valid_rate": 1.0, "adapter_sha256": "adapter", "sft_config_sha256": "sft",
        "baseline_config_sha256": "base", "episodes_sha256": "episodes",
    }
    pilot = {
        "status": "PARTIAL", "optimizer_steps": 128, "config_sha256": "sft",
        "reload": {"adapter_sha256": "adapter", "reload_state_exact": True},
    }
    validate_sft_gate(validation, pilot, "adapter", "sft", "base", "episodes")
    for key, value in [
        ("protocol_valid_rate", math.nan), ("protocol_valid_rate", 0.949),
        ("protocol_valid_rate", 1.1), ("adapter_sha256", "stale"),
        ("sft_config_sha256", "stale"), ("episodes_sha256", "changed"),
        ("split", "train"), ("test_access", True), ("completed", 39),
    ]:
        with pytest.raises(ValueError, match="gate"):
            validate_sft_gate(
                validation | {key: value}, pilot, "adapter", "sft", "base", "episodes"
            )
    with pytest.raises(ValueError, match="gate"):
        validate_sft_gate(
            validation, pilot | {"optimizer_steps": 1}, "adapter", "sft", "base", "episodes"
        )


@pytest.mark.parametrize("prompt,completion", [((), (1,)), ((1,), ())])
def test_logps_reject_empty_prompt_or_completion_before_model_access(prompt, completion):
    with pytest.raises(ValueError, match="prompt and generated"):
        token_logps(object(), Generation("", "", prompt, completion), object())
