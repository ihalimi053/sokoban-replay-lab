import hashlib
import json
from dataclasses import asdict

import pytest

from sokoban.model_baseline import main, public_levels, validate_freeze
from sokoban.policies import GenerationLimits, Message
from sokoban.rollout import RolloutConfig


def test_development_loader_never_replays_or_exposes_heldout_reference(tmp_path):
    board = "#####\n#@$.#\n#####"
    path = tmp_path / "levels.jsonl"
    heldout = {"split": "test", "board": "INVALID BOARD", "solution": "DO NOT READ"}
    train = {
        "split": "train",
        "board": board,
        "board_sha256": hashlib.sha256(board.encode()).hexdigest(),
        "bucket": "moves_01_04",
        "solution": "SECRET",
    }
    raw = (json.dumps(heldout) + "\n" + json.dumps(train) + "\n").encode()
    path.write_bytes(raw)
    path.with_suffix(".manifest.json").write_text(
        json.dumps({"data_sha256": hashlib.sha256(raw).hexdigest(), "split_counts": {"train": 1}})
    )
    levels = public_levels(path, "train")
    assert len(levels) == 1 and levels[0].board == board
    assert "solution" not in asdict(levels[0])
    assert "SECRET" not in str(asdict(levels[0]))


def test_test_cli_requires_freeze_before_loading_any_boards(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    config.write_text("{}")
    monkeypatch.setattr(
        "sys.argv",
        [
            "baseline",
            "--config",
            str(config),
            "--corpus",
            "absent.jsonl",
            "--split",
            "test",
            "--output",
            str(tmp_path / "run"),
        ],
    )
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert not (tmp_path / "run").exists()


def test_freeze_rejects_source_config_and_review_changes(tmp_path, monkeypatch):
    source, config, review = (tmp_path / p for p in ("source.py", "config.json", "review.json"))
    source.write_text("source")
    config.write_text("config")
    review.write_text("review")

    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    monkeypatch.setattr(
        "sokoban.model_baseline.source_fingerprints", lambda: {str(source): digest(source)}
    )
    freeze = {
        "config_sha256": digest(config),
        "source_sha256": {str(source): digest(source)},
        "review_receipt": str(review),
        "review_receipt_sha256": digest(review),
        "review_status": "accepted",
    }
    validate_freeze(freeze, config)
    for path in (source, config, review):
        previous = path.read_bytes()
        path.write_text("changed")
        with pytest.raises(ValueError):
            validate_freeze(freeze, config)
        path.write_bytes(previous)
    freeze["review_status"] = "pending"
    with pytest.raises(ValueError):
        validate_freeze(freeze, config)


@pytest.mark.parametrize(
    "completion,visible,decoded",
    [
        ((82, 999), (82,), "R"),
        ((82, 998), (82, 998), "R<|im_start|>"),
        ((999, 82), (999, 82), "<|im_end|>R"),
        ((999,), (), ""),
    ],
)
def test_hf_generation_counts_eos_and_preserves_other_control_tokens(completion, visible, decoded):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from sokoban.hf_policy import HFPolicy

    class Tensor:
        def __init__(self, values):
            self.values = values

        def tolist(self):
            return self.values

        def to(self, _):
            return self

        def __getitem__(self, key):
            if isinstance(key, tuple):
                return Tensor(self.values[key[0]][key[1]])
            return Tensor(self.values[key])

    class Tokenizer:
        eos_token_id = 999

        def apply_chat_template(self, messages, **kwargs):
            return "template"

        def __call__(self, prompt, **kwargs):
            assert not kwargs["add_special_tokens"]
            return {"input_ids": Tensor([[10, 11, 12]])}

        def decode(self, ids, **kwargs):
            assert ids == visible  # Only trailing EOS removed; it still counts.
            assert not kwargs["skip_special_tokens"]
            return decoded

    class Model:
        def generate(self, **kwargs):
            assert kwargs["max_new_tokens"] == 2  # Total 5 minus 3 prompt tokens.
            return SimpleNamespace(sequences=Tensor([[10, 11, 12, *completion]]))

    policy = HFPolicy.__new__(HFPolicy)
    policy.torch = SimpleNamespace(
        cuda=SimpleNamespace(synchronize=lambda: None), inference_mode=nullcontext
    )
    policy.tokenizer, policy.model = Tokenizer(), Model()
    policy.decode_config, policy.logits_processors = object(), []
    generated = policy.generate([Message("user", "board")], GenerationLimits(4, 10, 5))
    assert generated.text == decoded and generated.completion_ids == completion
    assert generated.model_token_mask == (0, 0, 0) + (1,) * len(completion)
    assert RolloutConfig().output_token_budget == 160
