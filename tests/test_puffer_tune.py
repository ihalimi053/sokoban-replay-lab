"""Selection and data isolation checks, including on dependency-free CPU CI."""

import importlib
from pathlib import Path

import pytest

from sokoban import replay
from sokoban.corpus import family_id

BOARD = "######\n#    #\n# @$.#\n#    #\n######"


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    return importlib.import_module("audit_puffer_tune"), importlib.import_module("puffer_tune_data")


def test_ranking_requires_confirmation_and_breaks_ties(modules):
    audit, _ = modules
    rows = [dict(trial=i, solved=23, cost=10 + i) for i in range(10)]
    rows[-1]["solved"] = 24
    assert [row["trial"] for row in audit.rank(rows)] == [9, 0, 1]
    with pytest.raises(ValueError, match="confirmation"):
        audit.select(rows)
    for row in audit.rank(rows):
        row["confirm"] = 50 - row["solved"]
    assert audit.select(rows)["trial"] == 0
    rows[1]["confirm"] += 1
    assert audit.select(rows)["trial"] == 1
    with pytest.raises(ValueError, match="Incomplete"):
        audit.select(rows[:-1] + [rows[0]])


def test_mixed_examples_stay_in_family_and_replay(modules):
    _, data = modules
    extra = data.augment(BOARD)
    assert 0 < len(extra) <= 8 and data.augment(BOARD) == extra
    assert len({board for board, _ in extra}) == len(extra)
    for board, path in extra:
        assert board != BOARD and family_id(board) == family_id(BOARD)
        assert replay(board, path, 40).observe().solved
    with pytest.raises(ValueError, match="distinct"):
        data.split([(BOARD, "R")] * 160)


def test_split_and_leakage_gate(modules, monkeypatch):
    audit, data = modules
    monkeypatch.setattr(data, "family_id", str)
    monkeypatch.setattr(audit, "family_id", str)
    train = [(i, "") for i in range(160)]
    fit, dev = data.split(train)
    assert (fit, dev) == data.split(train[::-1])
    search = dict(train=fit, extra=[], boards=dev)
    final = dict(train=train, extra=[], boards=list(range(160, 200)))
    audit.verify_data(search, final)
    search["extra"] = [(dev[0], "R")]
    with pytest.raises(ValueError, match="Extra"):
        audit.verify_data(search, final)
    final["boards"][0] = dev[2]
    with pytest.raises(ValueError, match="Family"):
        audit.verify_data(search, final)


def test_cloud_search_has_no_final_data_or_weights(modules, monkeypatch, tmp_path):
    import zipfile

    cloud = importlib.import_module("puffer_cloud")

    def fake_build(path):
        with zipfile.ZipFile(path, "x") as z:
            z.writestr("search.json", "{}")

    monkeypatch.setattr(cloud, "build", fake_build)
    dest = tmp_path / "trial.zip"
    cloud.package(dest, "search")
    with zipfile.ZipFile(dest) as z:
        assert "search.json" in z.namelist()
        assert not any(name.endswith(("final.json", ".pt", "levels.json")) for name in z.namelist())
        assert "remote_search" in z.read("job.py").decode()
        compile(z.read("job.py"), "job.py", "exec")


def test_crate_groups_track_shared_boards_separately(modules):
    audit, _ = modules
    groups = audit.by_crates([BOARD, "$*"], [[1, 0], [1, 1], [1, 0]])
    assert groups["1"] == dict(boards=1, attempts=3, solved=3)
    assert groups["2"] == dict(boards=1, attempts=3, solved=1)
