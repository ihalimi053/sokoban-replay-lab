"""Validate the offline export without loading a neural network or test levels."""

import hashlib
import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def builder(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    return importlib.import_module("build_replay")


def test_all_120_archived_attempts_are_preserved(builder):
    data = builder.archive()
    levels = data["levels"]
    assert len(levels) == len({level["board"] for level in levels}) == 40
    # Digest of the full frames and events exported from the original Colab records.
    payload = json.dumps(data, separators=(",", ":")).encode()
    assert hashlib.sha256(payload).hexdigest() == (
        "ec7fe1e4e2cf9f27c5edfd1867e95ab93270ebf577939589639ba786780a0222"
    )
    games = builder.recorded_games()
    moves = blocked = 0
    for i, seed in enumerate(data["seeds"]):
        episodes = games[seed]
        assert len(episodes) == 40
        assert sum(level["runs"][i]["solved"] for level in levels) == (32, 34, 32)[i]
        for level, row in zip(levels, episodes, strict=True):
            actual = level["runs"][i]
            assert row["initial"] == level["board"]
            assert list(actual["actions"]) == row["actions"]
            assert actual["solved"] is row["history"][-1]["solved"]
            for frame, event, h in zip(
                actual["frames"], actual["events"], row["history"], strict=True
            ):
                assert (frame, event) == (h["board"], h["result"])
                blocked += event == "blocked"
                moves += 1
    assert (moves, blocked) == (1494, 135)


def test_site_is_current_and_self_contained(builder):
    page = (builder.ROOT / "index.html").read_text()
    assert page == builder.render()
    assert "<script src=" not in page and "fetch(" not in page
    assert "/*ARCHIVE*/" not in page
    assert '"actions":"URRULULD"' in page


def test_reject_mismatched_or_unfinished_records(builder):
    example = builder.recorded_games()[builder.SEEDS[0]][0]
    rows = {seed: [example] for seed in builder.SEEDS}
    rows[builder.SEEDS[1]] = []
    with pytest.raises(ValueError, match="Missing"):
        builder.pack(rows)
    rows[builder.SEEDS[1]] = [example, example]
    with pytest.raises(ValueError, match="Duplicate"):
        builder.pack(rows)
    example["history"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        builder.pack(rows)


def test_optional_receipt_verification(builder, monkeypatch, tmp_path):
    from hashlib import sha256

    monkeypatch.setattr(builder, "RUN", tmp_path / "results")
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    folder = builder.RUN / "colab/out"
    folder.mkdir(parents=True)
    files = {}
    for seed, games in builder.recorded_games().items():
        path = folder / f"{seed}-tuned-ppo.jsonl"
        path.write_text("".join(json.dumps(game) + "\n" for game in games))
        files[str(path.relative_to(tmp_path))] = sha256(path.read_bytes()).hexdigest()
    receipt = builder.RUN / "receipt.json"
    receipt.write_text(json.dumps({"sha256": files}))
    (builder.RUN / "manifest.json").write_text(
        json.dumps({"receipt_sha256": sha256(receipt.read_bytes()).hexdigest()})
    )
    assert builder.render(verify_results=True) == builder.render()
    path.write_text("")
    with pytest.raises(ValueError, match="Replay source changed"):
        builder.render(verify_results=True)
    receipt.write_text("{}")
    with pytest.raises(ValueError, match="Receipt changed"):
        builder.render(verify_results=True)
