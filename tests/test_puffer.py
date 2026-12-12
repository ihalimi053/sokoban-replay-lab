"""Dependency-free comparison gates for the optional PufferLib experiment."""

import importlib.util
import json
from pathlib import Path

import pytest

from sokoban import Game

spec = importlib.util.spec_from_file_location(
    "analysis", Path(__file__).parents[1] / "scripts/analyze_puffer.py"
)
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)
BOARD = "#####\n#@$.#\n#####"


def test_paired_engine_records():
    g = Game(BOARD, 40)
    g.step("R")
    record = g.to_json()
    counts, outcomes = analysis.audit([record], [BOARD])
    assert outcomes == [1] and counts["solve_moves"] == 1
    with pytest.raises(ValueError):
        analysis.audit([record, record], [BOARD])
    with pytest.raises(ValueError):
        analysis.audit([record], ["different"])
    forged = json.loads(record)
    forged["history"][0]["solved"] = False
    with pytest.raises(ValueError):
        analysis.audit([json.dumps(forged)], [BOARD])


def test_timeout_and_incomplete():
    g = Game(BOARD, 40)
    with pytest.raises(ValueError):
        analysis.audit([g.to_json()], [BOARD])
    for _ in range(40):
        g.step("L")
    counts, outcomes = analysis.audit([g.to_json()], [BOARD])
    assert outcomes == [0] and counts["blocked"] == 40 and counts["truncated"] == 1
    short = Game(BOARD, 1)
    short.step("R")
    with pytest.raises(ValueError):
        analysis.audit([short.to_json()], [BOARD])
