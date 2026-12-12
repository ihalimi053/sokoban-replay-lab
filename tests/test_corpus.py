from dataclasses import replace

import pytest

from sokoban.corpus import canonical, family_id, generate, validate
from sokoban.solver import SearchBudget


@pytest.fixture(scope="module")
def tiny():
    return generate(
        seed=7,
        train=3,
        validation=1,
        test=2,
        max_candidates=1000,
        budget=SearchBudget(400, 800, 40),
    )[0]


def rotate(board):
    rows = board.splitlines()
    return "\n".join("".join(row[x] for row in reversed(rows)) for x in range(len(rows[0])))


def test_all_dihedral_transformations_share_hash():
    board = "#######\n# @$ .#\n#     #\n#######"
    expected, family = canonical(board), family_id(board)
    for _ in range(4):
        assert canonical(board) == expected
        assert canonical("\n".join(row[::-1] for row in board.splitlines())) == expected
        assert family_id(board) == family
        board = rotate(board)


def test_family_ignores_goal_crate_and_player_positions():
    assert family_id("#####\n#@$.#\n#####") == family_id("#####\n#.$@#\n#####")


def test_generation_deterministic_verified_and_family_disjoint(tiny):
    second, _ = generate(
        seed=7,
        train=3,
        validation=1,
        test=2,
        max_candidates=1000,
        budget=SearchBudget(400, 800, 40),
    )
    assert second == tiny
    assert len({r.family for r in tiny}) == 6
    assert [r.split for r in tiny] == ["train"] * 3 + ["validation"] + ["test"] * 2
    validate(tiny)


def test_fail_closed_when_generation_budget_exhausted():
    with pytest.raises(RuntimeError, match="budget exhausted"):
        generate(
            seed=1, train=2, validation=0, test=0, max_candidates=1, budget=SearchBudget(0, 1, 0)
        )


def test_corruption_and_duplicate_detection(tiny):
    with pytest.raises(ValueError, match="hash"):
        validate([replace(tiny[0], board_sha256="bad")])
    with pytest.raises(ValueError, match="Duplicate"):
        validate([tiny[0], tiny[0]])
    with pytest.raises(ValueError, match="leakage"):
        validate([tiny[0], replace(tiny[0], split="test")])
    with pytest.raises(ValueError, match="metadata"):
        validate([replace(tiny[0], solution="U")])
    with pytest.raises(ValueError, match="provenance"):
        validate([replace(tiny[0], license="unknown")])


def test_frozen_file_hash_and_metadata_types(tiny, tmp_path):
    import json
    from dataclasses import asdict

    from sokoban.corpus import load, sha256

    path = tmp_path / "levels.jsonl"
    text = "".join(json.dumps(asdict(r)) + "\n" for r in tiny)
    path.write_text(text)
    path.with_suffix(".manifest.json").write_text(json.dumps({"data_sha256": sha256(text)}))
    assert load(path) == tiny
    path.write_bytes(text.replace("\n", "\r\n").encode())
    with pytest.raises(ValueError, match="hash"):
        load(path)
    path.write_text(text + "\n")
    with pytest.raises(ValueError, match="hash"):
        load(path)
    with pytest.raises(ValueError, match="integer"):
        validate([replace(tiny[0], solution_pushes=True)])
