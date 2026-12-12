import pytest

from sokoban import Game
from sokoban.__main__ import main


def test_terminal_play_reset_save_and_quit(monkeypatch, capsys, tmp_path):
    target = tmp_path / "game.json"
    commands = iter(["R", "reset", "R", "R", "save", "quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(commands))
    monkeypatch.setattr("sys.argv", ["sokoban", "--save", str(target)])
    main()
    assert "Solved!" in capsys.readouterr().out
    assert Game.from_json(target.read_text()).observe().solved


def test_terminal_eof(monkeypatch):
    def end(_):
        raise EOFError
    monkeypatch.setattr("builtins.input", end)
    monkeypatch.setattr("sys.argv", ["sokoban"])
    main()


def test_replay_save_failure_is_a_usage_error(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr("sys.argv", ["sokoban", "--replay", "RR", "--save", str(tmp_path)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "error:" in capsys.readouterr().err


def test_invalid_utf8_board_is_a_usage_error(monkeypatch, capsys, tmp_path):
    board = tmp_path / "invalid.txt"
    board.write_bytes(b"\xff")
    monkeypatch.setattr("sys.argv", ["sokoban", str(board)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "error:" in capsys.readouterr().err


def test_terminal_truncation_reset_and_failed_save(monkeypatch, capsys, tmp_path):
    target = tmp_path / "missing" / "game.json"
    commands = iter(["?", "R", "save", "reset", "R", "quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(commands))
    monkeypatch.setattr("sys.argv", ["sokoban", "--budget", "1", "--save", str(target)])
    main()
    output = capsys.readouterr().out
    assert "Budget exhausted." in output
    assert "Reset to play again." in output
    assert "Save failed:" in output
    assert "pushed" in output


def test_replay_cli_saves_verified_solution(monkeypatch, tmp_path):
    target = tmp_path / "solution.json"
    monkeypatch.setattr("sys.argv", ["sokoban", "--budget", "2", "--replay", "RR",
                                     "--save", str(target)])
    main()
    state = Game.from_json(target.read_text()).observe()
    assert state.solved and state.terminated and not state.truncated
    assert state.remaining == 0
